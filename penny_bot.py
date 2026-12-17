"""
Hisse Tarayici ($5-$30) + Backtest + Telefon Bildirimi (ntfy)

Kurulum:   pip install yfinance pandas numpy requests
Backtest:  python penny_bot.py backtest --limit 800
Tarama:    python penny_bot.py scan
Surekli:   python penny_bot.py loop

Telefona ntfy uygulamasini kur, bir gizli konu adi sec, asagidaki
NTFY_TOPIC'e yaz ve uygulamada ayni konuya abone ol.

UYARI: Bu bir egitim/arastirma araci. Kar garantisi vermez, yatirim tavsiyesi degildir.
"""
import argparse
import io
import json
import os
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests

# ---------------- AYARLAR ----------------
NTFY_TOPIC = os.environ.get("NTFY_TOPIC", "BURAYA-KENDI-GIZLI-KONUN")
PRICE_MIN, PRICE_MAX = 5.00, 30.00  # hisse fiyat araligi ($): kucuk/orta sirketler
MIN_DOLLAR_VOL = 2_000_000            # 20 gunluk ort. gunluk dolar hacmi (likidite filtresi)
ROCKET = 0.15                       # "roket" tanimi: 5 gun icinde %15+ zirve
HORIZON = 5                         # kac gun ileriye bakilacak
SCORE_THRESHOLD = 80                # alarm esigi (backtest ile ayarla)
TOP_N = 10
SEC_USER_AGENT = os.environ.get("SEC_USER_AGENT", "PennyBot ornek@eposta.com")  # SEC zorunlu: kendi e-postani yaz
INSIDER_DAYS = 14          # son kac gunun yonetici alimlarina bakilsin
INSIDER_MIN_USD = 10_000   # bu tutarin ustundeki alimlar sayilir
INSIDER_BONUS = 20
COST = 0.01               # gidis-donus tahmini spread/kayma maliyeti (%1)
STOP = 0.10               # canli alarmda onerilen stop-loss
TARGET = 0.20             # canli alarmda onerilen kar hedefi
# Backtest'te denenen stratejiler: stop=ilk stop, trail=zirveden takip stop, hold=maks gun,
# target=kar hedefi (None=yok, kazanani kos), pullback=sinyal kapanisindan bu kadar dusunce limit alis
STRATEGIES = [
    ("A sabit 7/15", dict(hold=5, stop=0.07, trail=None, target=0.15, pullback=None)),
    ("B takip%10 10gun", dict(hold=10, stop=0.10, trail=0.10, target=None, pullback=None)),
    ("C takip%12 15gun", dict(hold=15, stop=0.12, trail=0.12, target=None, pullback=None)),
    ("D takip%8 +30hedef", dict(hold=10, stop=0.10, trail=0.08, target=0.30, pullback=None)),
    ("E geri cekilme%3", dict(hold=10, stop=0.08, trail=0.10, target=None, pullback=0.03)),
    ("F geri cekilme%5", dict(hold=10, stop=0.10, trail=0.10, target=None, pullback=0.05)),
    ("G geri cekilme%3 7/15", dict(hold=5, stop=0.07, trail=None, target=0.15, pullback=0.03)),
]
LIVE = dict(hold=10, stop=0.10, trail=0.10, target=None, pullback=None)  # canli alarmda onerilen kurallar (backtest sonrasi guncellenir)
NAMES = {}
SCAN_EVERY_MIN = 30
# -----------------------------------------


def rsi(close, n=14):
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / down.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def add_features(df):
    """df: Open, High, Low, Close, Volume sutunlari olan gunluk veri."""
    d = df.copy()
    o, h, l, c, v = d["Open"], d["High"], d["Low"], d["Close"], d["Volume"]

    d["vol_ratio"] = v / v.rolling(20).mean().shift(1)
    d["breakout"] = c > h.rolling(20).max().shift(1)

    sma20, sma50 = c.rolling(20).mean(), c.rolling(50).mean()
    bandwidth = (4 * c.rolling(20).std()) / sma20
    bw_pct = bandwidth.rolling(60).rank(pct=True)
    d["was_squeezed"] = bw_pct.rolling(10).min() <= 0.20
    d["trend_ok"] = (c > sma20) & (c > sma50)
    r = rsi(c)
    d["rsi_ok"] = (r >= 50) & (r <= 70)
    rng = (h - l).replace(0, np.nan)
    d["strong_close"] = ((c - l) / rng) >= 0.75

    d["dollar_vol"] = (c * v).rolling(20).mean()
    d["eligible"] = (c.between(PRICE_MIN, PRICE_MAX)) & (d["dollar_vol"] >= MIN_DOLLAR_VOL)

    score = (
        np.where(d["vol_ratio"] >= 3, 30, np.where(d["vol_ratio"] >= 2, 15, 0))
        + d["breakout"] * 20
        + d["was_squeezed"] * 15
        + d["trend_ok"] * 15
        + d["rsi_ok"] * 10
        + d["strong_close"] * 10
    )
    # --- Birikim (balina izi) gostergeleri ---
    obv = (np.sign(c.diff()).fillna(0) * v).cumsum()
    flat = (c / c.shift(20) - 1).abs() <= 0.10  # fiyat yatay
    d["obv_accum"] = (obv > obv.shift(20)) & (obv > obv.rolling(20).mean()) & flat
    clv = ((c - l) - (h - c)) / rng
    ad = (clv.fillna(0) * v).cumsum()
    d["ad_up"] = ad > ad.shift(20)
    up = v.where(c > c.shift(1), 0).rolling(20).sum()
    dn = v.where(c < c.shift(1), 0).rolling(20).sum()
    d["updown"] = up / dn.replace(0, np.nan)
    d["acc_bonus"] = d["obv_accum"] * 8 + d["ad_up"] * 4 + (d["updown"] >= 1.5) * 8
    d["score_base"] = score
    d["score"] = score  # birikim gostergeleri backtest'te fayda saglamadi, skora dahil degil

    # Gelecek sonuclar (sadece backtest icin). Giris: sinyal gununun ertesi acilisi.
    entry = o.shift(-1)
    fwd_high = h[::-1].rolling(HORIZON).max()[::-1].shift(-1)  # max(h[i+1..i+HORIZON])
    d["fwd_max"] = fwd_high / entry - 1
    d["fwd_close"] = c.shift(-HORIZON) / entry - 1
    return d


def simulate_v2(d, hold, stop, trail, target, pullback, cost=COST):
    """Sinyal gunu kapanisindan sonra gir (ertesi acilis ya da geri cekilme limit emri, 3 gun gecerli).
    Cikis: ilk stop / zirveden takip stop / hedef / giristen 'hold' gun sonraki kapanis.
    Ayni gun hem stop hem hedef olursa temkinli davranip stop varsayilir."""
    o, h, l, c = [d[x].to_numpy(float) for x in ("Open", "High", "Low", "Close")]
    n = len(d)
    i = np.arange(n)
    entry = np.full(n, np.nan)
    fillday = np.ones(n, int)
    if pullback is None:
        ok = i + 1 < n
        entry[ok] = o[i[ok] + 1]
    else:
        limit = c * (1 - pullback)
        for k in (1, 2, 3):
            j = i + k
            ok = j < n
            lo = np.full(n, np.nan)
            op = np.full(n, np.nan)
            lo[ok], op[ok] = l[j[ok]], o[j[ok]]
            fill = np.isnan(entry) & (lo <= limit)
            entry[fill] = np.minimum(limit[fill], op[fill])
            fillday[fill] = k
    valid = ~np.isnan(entry) & (i + fillday + hold < n)
    res = np.full(n, np.nan)
    done = np.zeros(n, bool)
    peak = entry.copy()
    for m in range(hold + 1):
        j = np.minimum(i + fillday + m, n - 1)
        hi, lo, op = h[j], l[j], o[j]
        cur = entry * (1 - stop)
        if trail:
            cur = np.maximum(cur, peak * (1 - trail))
        hit = ~done & valid & (lo <= cur)
        px = np.where(op < cur, op, cur)
        res[hit] = px[hit] / entry[hit] - 1
        done |= hit
        if target:
            ht = ~done & valid & (hi >= entry * (1 + target))
            res[ht] = target
            done |= ht
        peak = np.where(done, peak, np.maximum(peak, hi))
    jx = np.minimum(i + fillday + hold, n - 1)
    tx = ~done & valid
    res[tx] = c[jx][tx] / entry[tx] - 1
    res[~valid] = np.nan
    return pd.Series(res - cost, index=d.index)


def backtest(data):
    frames = []
    for t, df in data.items():
        if len(df) < 120:
            continue
        f = add_features(df)
        for i, (_, cfg) in enumerate(STRATEGIES):
            f[f"s{i}"] = simulate_v2(f, **cfg)
        f["ticker"] = t
        frames.append(f)
    if not frames:
        print("Yeterli veri yok.")
        return
    all_ = pd.concat(frames)
    all_ = all_[all_["eligible"] & all_["fwd_max"].notna() & all_["fwd_close"].notna()]
    base = (all_["fwd_max"] >= ROCKET).mean()
    print(f"\nIncelenen gun-hisse sayisi: {len(all_):,}")
    print(f"Baz oran (rastgele gun, {HORIZON} gunde %{ROCKET*100:.0f}+ zirve): %{base*100:.2f}")
    out = dict(generated_at=datetime.utcnow().isoformat() + "Z", days=int(len(all_)), base_rate=round(base * 100, 2),
               rocket=ROCKET, horizon=HORIZON, cost=COST, score_quality=[], strategies=[])
    print("\n=== SKOR KALITESI ===")
    print(f"{'Esik':>5} {'Sinyal':>8} {'Isabet%':>8} {'Lift':>6}")
    for thr in (60, 70, 80, 90):
        sub = all_[all_["score"] >= thr]
        if len(sub) >= 20:
            hit = (sub["fwd_max"] >= ROCKET).mean()
            print(f"{thr:>5} {len(sub):>8} {hit*100:>8.2f} {hit/base:>6.2f}")
            out["score_quality"].append(dict(thr=thr, n=int(len(sub)), hit=round(hit * 100, 2), lift=round(hit / base, 2)))
    print(f"\n=== STRATEJI KARSILASTIRMA (maliyet %{COST*100:.0f} dahil, islem basina getiri) ===")
    print(f"{'Esik':>4} {'Strateji':<24} {'Islem':>6} {'Kaz%':>5} {'Ort%':>6} {'Med%':>6} {'PF':>5}")
    best = None
    for thr in (70, 80, 90):
        sub = all_[all_["score"] >= thr]
        if len(sub) < 20:
            continue
        for i, (name, _) in enumerate(STRATEGIES):
            r = sub[f"s{i}"].dropna()
            if len(r) < 20:
                continue
            gain, loss = r[r > 0].sum(), -r[r < 0].sum()
            pf = gain / loss if loss else float("nan")
            print(f"{thr:>4} {name:<24} {len(r):>6} {(r>0).mean()*100:>5.1f} {r.mean()*100:>6.2f} {r.median()*100:>6.2f} {pf:>5.2f}")
            out["strategies"].append(dict(thr=thr, name=name, n=int(len(r)), win=round((r > 0).mean() * 100, 1),
                                          avg=round(r.mean() * 100, 2), med=round(r.median() * 100, 2), pf=round(pf, 2)))
            if best is None or r.mean() > best[0]:
                best = (r.mean(), thr, i, name)
    if best:
        _, thr, i, name = best
        sub = all_[all_["score"] >= thr].dropna(subset=[f"s{i}"]).sort_index()
        mid = sub.index.sort_values()[len(sub) // 2]
        h1, h2 = sub[sub.index <= mid][f"s{i}"], sub[sub.index > mid][f"s{i}"]
        print(f"\nEn iyi satir: esik {thr}, {name}")
        print(f"  Ilk yarim donem ort%: {h1.mean()*100:.2f} | Ikinci yarim donem ort%: {h2.mean()*100:.2f}")
        print("  (Iki donemde de pozitifse daha guvenilir; biri negatifse sans eseri olabilir.)")
    write_json("backtest.json", out)
    print("\nOkuma: Ort% pozitif ve PF (kazanc/kayip orani) > 1.2 ise umut var; PF < 1 ise para kaybettiriyor.")
    print("Not: Yonetici alimi (Form 4) sadece canli taramada skora girer, backtest'te yoktur.")
    print("Not: Veri sadece su an listede kalan hisseleri icerir (survivorship bias), sonuclar iyimser olabilir.")


# ---------------- VERI ----------------
def load_universe(limit=None):
    urls = {
        "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt": "Symbol",
        "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt": "ACT Symbol",
    }
    syms = []
    for url, col in urls.items():
        txt = requests.get(url, timeout=30).text
        df = pd.read_csv(io.StringIO(txt), sep="|")
        df = df[df[col].astype(str).str.isalpha()]
        df = df[(df["ETF"] == "N") & (df["Test Issue"] == "N")]
        syms += df[col].tolist()
        for sym, nm in zip(df[col], df["Security Name"]):
            NAMES[sym] = str(nm).split(" - ")[0]
    syms = sorted(set(syms))
    return syms[:limit] if limit else syms


def download(tickers, period="2y", batch=150):
    import yfinance as yf

    out = {}
    for i in range(0, len(tickers), batch):
        chunk = tickers[i:i + batch]
        raw = yf.download(chunk, period=period, group_by="ticker", auto_adjust=False,
                          threads=True, progress=False)
        for t in chunk:
            try:
                df = raw[t].dropna(subset=["Close"]) if len(chunk) > 1 else raw.dropna(subset=["Close"])
                if len(df):
                    out[t] = df[["Open", "High", "Low", "Close", "Volume"]]
            except Exception:
                pass
        print(f"  indirildi: {min(i + batch, len(tickers))}/{len(tickers)}")
    return out


def prefilter(tickers):
    """Hizli on eleme: sadece fiyat araligindaki hisseleri tut."""
    quick = download(tickers, period="5d")
    return [t for t, df in quick.items() if PRICE_MIN <= df["Close"].iloc[-1] <= PRICE_MAX]


# ---------------- TARAMA + ALARM ----------------
def write_json(name, obj):
    os.makedirs("docs", exist_ok=True)

    def clean(x):
        if isinstance(x, float) and x != x:
            return None
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, list):
            return [clean(v) for v in x]
        return x

    with open(os.path.join("docs", name), "w", encoding="utf-8") as f:
        json.dump(clean(obj), f, ensure_ascii=False)


def page_url():
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    if "/" in repo:
        owner, name = repo.split("/", 1)
        return f"https://{owner.lower()}.github.io/{name}/"
    return None


def notify(title, message):
    if NTFY_TOPIC.startswith("BURAYA"):
        print("[ntfy ayarlanmamis] ", title, "\n", message)
        return
    headers = {"Title": title, "Priority": "high"}
    url = page_url()
    if url:
        headers["Click"] = url  # bildirime dokununca sayfa acilir
    requests.post(f"https://ntfy.sh/{NTFY_TOPIC}", data=message.encode("utf-8"),
                  headers=headers, timeout=15)


_CIK = {}


def _sec_get(url):
    time.sleep(0.15)  # SEC siniri: saniyede ~10 istek
    return requests.get(url, headers={"User-Agent": SEC_USER_AGENT}, timeout=30)


def cik_for(ticker):
    if not _CIK:
        js = _sec_get("https://www.sec.gov/files/company_tickers.json").json()
        for row in js.values():
            _CIK[row["ticker"].upper()] = str(row["cik_str"]).zfill(10)
    return _CIK.get(ticker.upper())


def parse_form4(xml_text):
    """Acik piyasa alimlarini (kod P) dondurur: [(kisi_rolu, hisse, fiyat)]"""
    root = ET.fromstring(xml_text)
    rel = root.find(".//reportingOwnerRelationship")
    role = "10%+ sahip"
    if rel is not None:
        if (rel.findtext("isOfficer") or "0") in ("1", "true"):
            role = rel.findtext("officerTitle") or "Yonetici"
        elif (rel.findtext("isDirector") or "0") in ("1", "true"):
            role = "Yonetim kurulu"
    out = []
    for tr in root.findall(".//nonDerivativeTransaction"):
        if tr.findtext(".//transactionCode") != "P":
            continue
        try:
            sh = float(tr.findtext(".//transactionShares/value"))
            pr = float(tr.findtext(".//transactionPricePerShare/value"))
        except (TypeError, ValueError):
            continue
        out.append((role, sh, pr))
    return out


def insider_buys(ticker, days=INSIDER_DAYS):
    """Son 'days' gundeki acik piyasa yonetici alimlari: (toplam_usd, kisi_sayisi, roller)"""
    try:
        cik = cik_for(ticker)
        if not cik:
            return 0.0, 0, []
        sub = _sec_get(f"https://data.sec.gov/submissions/CIK{cik}.json").json()["filings"]["recent"]
        cutoff = (datetime.utcnow() - timedelta(days=days)).strftime("%Y-%m-%d")
        total, roles, n = 0.0, set(), 0
        for form, date, acc, doc in zip(sub["form"], sub["filingDate"],
                                        sub["accessionNumber"], sub["primaryDocument"]):
            if date < cutoff:
                break  # liste yeniden eskiye siralidir
            if form != "4":
                continue
            raw = doc.split("/")[-1]  # xsl onekini at, ham XML'i al
            url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc.replace('-', '')}/{raw}"
            for role, sh, pr in parse_form4(_sec_get(url).text):
                total += sh * pr
                roles.add(role)
                n += 1
        return total, n, sorted(roles)
    except Exception as e:
        print(f"  Form 4 okunamadi ({ticker}): {e}")
        return 0.0, 0, []


def live_rules(p):
    L = LIVE
    entry = p * (1 - L["pullback"]) if L["pullback"] else p
    txt = ("Giris limiti" if L["pullback"] else "Giris ~") + f" ${entry:.2f} | Ilk stop ${entry*(1-L['stop']):.2f} (-%{L['stop']*100:.0f})"
    if L["trail"]:
        txt += f" | sonra zirveden %{L['trail']*100:.0f} takip stop"
    if L["target"]:
        txt += f" | hedef +%{L['target']*100:.0f}"
    return txt + f" | en gec {L['hold']} gun"


def scan(limit=None):
    tickers = prefilter(load_universe(limit))
    print(f"Fiyat araligina uyan hisse: {len(tickers)}")
    data = download(tickers, period="6mo")
    cands = []
    for t, df in data.items():
        if len(df) < 70:
            continue
        f = add_features(df).iloc[-1]
        if f["eligible"] and f["score"] >= SCORE_THRESHOLD - INSIDER_BONUS - 10:  # izleme listesi icin biraz genis
            cands.append(dict(ticker=t, name=NAMES.get(t, ""), price=round(float(f["Close"]), 2),
                              score=float(f["score"]), vol_ratio=round(float(f["vol_ratio"]), 1),
                              insider_usd=0, roles=[], spark=[round(float(x), 2) for x in df["Close"].tail(30)]))
    cands.sort(key=lambda x: -x["score"])
    cands = cands[:40]
    for c in cands:  # yonetici alimi sadece adaylar icin sorgulanir
        usd, n, roles = insider_buys(c["ticker"])
        if usd >= INSIDER_MIN_USD:
            c["score"] += INSIDER_BONUS
            c["insider_usd"], c["roles"] = round(usd), roles
    cands.sort(key=lambda x: -x["score"])
    for c in cands:
        c["alert"] = c["score"] >= SCORE_THRESHOLD
        c["rules"] = live_rules(c["price"])
    alerts = [c for c in cands if c["alert"]][:TOP_N]

    # Gecmis sinyaller (sayfada "simdi ne durumda" gostermek icin)
    try:
        with open(os.path.join("docs", "history.json"), encoding="utf-8") as fh:
            hist = json.load(fh)
    except Exception:
        hist = []
    today = datetime.utcnow().strftime("%Y-%m-%d")
    seen = {(h["date"], h["ticker"]) for h in hist}
    for c in alerts:
        if (today, c["ticker"]) not in seen:
            hist.append(dict(date=today, ticker=c["ticker"], name=c["name"], price=c["price"], score=round(c["score"])))
    cutoff = (datetime.utcnow() - timedelta(days=45)).strftime("%Y-%m-%d")
    hist = [h for h in hist if h["date"] >= cutoff][-300:]
    write_json("history.json", hist)
    hist_out = []
    for h in hist:
        now = None
        if h["ticker"] in data and len(data[h["ticker"]]):
            now = round(float(data[h["ticker"]]["Close"].iloc[-1]), 2)
        hist_out.append({**h, "now": now, "ret": round((now / h["price"] - 1) * 100, 1) if now else None})
    write_json("data.json", dict(generated_at=datetime.utcnow().isoformat() + "Z", universe=len(data),
                                 threshold=SCORE_THRESHOLD, items=cands[:25], history=hist_out))

    if not alerts:
        print("Esigi gecen hisse yok.")
        return
    lines = []
    for n, c in enumerate(alerts, 1):
        txt = (f"{n}) {c['ticker']} - {c['name'][:35]}\n"
               f"   Fiyat ${c['price']:.2f} | Skor {c['score']:.0f} | Hacim x{c['vol_ratio']:.1f}\n"
               f"   {c['rules']}")
        if c["insider_usd"]:
            txt += f"\n   Yonetici alimi: ${c['insider_usd']:,.0f} ({', '.join(c['roles'])})"
        lines.append(txt)
    msg = "\n\n".join(lines)
    print(msg)
    notify("Hisse Alarmi", msg + "\n\nYatirim tavsiyesi degildir. Stop-loss kullan.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["backtest", "scan", "loop"])
    ap.add_argument("--limit", type=int, default=None, help="Test icin hisse sayisini sinirla")
    a = ap.parse_args()
    if a.mode == "backtest":
        tickers = prefilter(load_universe(a.limit))
        print(f"Backtest evreni: {len(tickers)} hisse")
        backtest(download(tickers, period="2y"))
    elif a.mode == "scan":
        scan(a.limit)
    else:
        while True:
            try:
                scan(a.limit)
            except Exception as e:
                print("Hata:", e)
            time.sleep(SCAN_EVERY_MIN * 60)


if __name__ == "__main__":
    main()
