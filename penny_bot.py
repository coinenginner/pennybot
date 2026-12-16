"""
Penny Stock Tarayici + Backtest + Telefon Bildirimi (ntfy)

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
import os
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests 

# ---------------- AYARLAR ----------------
NTFY_TOPIC = os.environ.get("NTFY_TOPIC", "BURAYA-KENDI-GIZLI-KONUN")
PRICE_MIN, PRICE_MAX = 0.50, 5.00   # penny stock fiyat araligi ($)
MIN_DOLLAR_VOL = 300_000            # 20 gunluk ort. gunluk dolar hacmi (likidite filtresi)
ROCKET = 0.30                       # "roket" tanimi: 5 gun icinde %30+ zirve
HORIZON = 5                         # kac gun ileriye bakilacak
SCORE_THRESHOLD = 70                # alarm esigi (backtest ile ayarla)
TOP_N = 10
SEC_USER_AGENT = os.environ.get("SEC_USER_AGENT", "PennyBot ornek@eposta.com")  # SEC zorunlu: kendi e-postani yaz
INSIDER_DAYS = 14          # son kac gunun yonetici alimlarina bakilsin
INSIDER_MIN_USD = 10_000   # bu tutarin ustundeki alimlar sayilir
INSIDER_BONUS = 20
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
    d["score"] = score + d["acc_bonus"]

    # Gelecek sonuclar (sadece backtest icin). Giris: sinyal gununun ertesi acilisi.
    entry = o.shift(-1)
    fwd_high = h[::-1].rolling(HORIZON).max()[::-1].shift(-1)  # max(h[i+1..i+HORIZON])
    d["fwd_max"] = fwd_high / entry - 1
    d["fwd_close"] = c.shift(-HORIZON) / entry - 1
    return d


def backtest(data):
    frames = []
    for t, df in data.items():
        if len(df) < 120:
            continue
        f = add_features(df)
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
    for col, title in (("score_base", "SADECE HACIM/TREND SKORU"),
                       ("score", "HACIM/TREND + BIRIKIM GOSTERGELERI")):
        print(f"\n=== {title} ===")
        print(f"{'Esik':>5} {'Sinyal':>8} {'Isabet%':>8} {'Lift':>6} {'Ort.5g kapanis%':>16} {'Medyan%':>8} {'Ort.zirve%':>11}")
        for thr in (40, 50, 60, 70, 80, 90):
            sub = all_[all_[col] >= thr]
            if len(sub) < 20:
                print(f"{thr:>5} {len(sub):>8}  (yetersiz sinyal)")
                continue
            hit = (sub["fwd_max"] >= ROCKET).mean()
            print(
                f"{thr:>5} {len(sub):>8} {hit*100:>8.2f} {hit/base if base else float('nan'):>6.2f} "
                f"{sub['fwd_close'].mean()*100:>16.2f} {sub['fwd_close'].median()*100:>8.2f} {sub['fwd_max'].mean()*100:>11.2f}"
            )
    print(
        "\nOkuma: Ikinci tablonun lift'i birincisinden yuksekse birikim gostergeleri ise yariyor demektir. "
        "'Ort.5g kapanis' negatifse pozisyonu 5 gun tutmak zarar ettiriyor (cikis stratejisi sart)."
    )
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
def notify(title, message):
    if NTFY_TOPIC.startswith("BURAYA"):
        print("[ntfy ayarlanmamis] ", title, "\n", message)
        return
    requests.post(f"https://ntfy.sh/{NTFY_TOPIC}", data=message.encode("utf-8"),
                  headers={"Title": title, "Priority": "high"}, timeout=15)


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


def scan(limit=None):
    tickers = prefilter(load_universe(limit))
    print(f"Fiyat araligina uyan hisse: {len(tickers)}")
    data = download(tickers, period="6mo")
    cands = []
    for t, df in data.items():
        if len(df) < 70:
            continue
        f = add_features(df).iloc[-1]
        if f["eligible"] and f["score"] >= SCORE_THRESHOLD - INSIDER_BONUS:
            cands.append([t, float(f["score"]), float(f["Close"]), float(f["vol_ratio"]),
                          bool(f["obv_accum"]), 0.0, []])
    cands.sort(key=lambda x: -x[1])
    cands = cands[:40]
    for row in cands:  # yonetici alimi sadece adaylar icin sorgulanir
        usd, n, roles = insider_buys(row[0])
        if usd >= INSIDER_MIN_USD:
            row[1] += INSIDER_BONUS
            row[5], row[6] = usd, roles
    rows = [r for r in cands if r[1] >= SCORE_THRESHOLD]
    rows.sort(key=lambda x: -x[1])
    rows = rows[:TOP_N]
    if not rows:
        print("Esigi gecen hisse yok.")
        return
    lines = []
    for t, s_, p, v, acc, usd, roles in rows:
        extra = []
        if acc:
            extra.append("sessiz birikim")
        if usd:
            extra.append(f"yonetici alimi ${usd:,.0f} ({', '.join(roles)})")
        lines.append(f"{t}  skor {s_:.0f}  ${p:.2f}  hacim x{v:.1f}" + (f"  [{'; '.join(extra)}]" if extra else ""))
    msg = "\n".join(lines)
    print(msg)
    notify("Penny Stock Alarmi", msg + "\n\nStop-loss koymayi unutma. Yatirim tavsiyesi degildir.")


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
