"""Stock Picker platform - long-term picks for 1 year, 2 years and 10-15 years.

Run:  .venv\\Scripts\\python picker.py
Pulls free Yahoo Finance data (price history, fundamentals, analyst target, news)
for every stock in universe.csv, scores each one per horizon and writes
site/index.html (open it in any browser) + site/data.json.
Research tool only - not financial advice.
"""
import csv
import datetime as dt
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

HERE = Path(__file__).parent
TOP_N = 2

POS = ("beat", "beats", "surge", "soar", "jump", "rally", "record", "upgrade", "growth", "profit rise",
       "wins", "order win", "bags", "strong", "expands", "outperform", "buy rating", "raises", "approval")
NEG = ("miss", "falls", "fall", "plunge", "slump", "downgrade", "loss", "probe", "fraud", "penalty",
       "weak", "cut", "lawsuit", "raid", "resign", "sell rating", "decline", "drops", "default")


def clip(x, lo, hi):
    return max(lo, min(hi, x))


def num(v):
    try:
        v = float(v)
        return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None


def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return float(100 - 100 / (1 + up.iloc[-1] / dn.iloc[-1]))


def news_of(t):
    out = []
    try:
        items = t.news or []
    except Exception:
        items = []
    for it in items[:8]:
        c = it.get("content", it)
        title = c.get("title") or ""
        if not title:
            continue
        url = (c.get("canonicalUrl") or {}).get("url") or c.get("link") or ""
        src = (c.get("provider") or {}).get("displayName") or c.get("publisher") or ""
        date = (c.get("pubDate") or "")[:10]
        if not date and it.get("providerPublishTime"):
            date = dt.datetime.fromtimestamp(it["providerPublishTime"]).strftime("%Y-%m-%d")
        low = title.lower()
        s = sum(w in low for w in POS) - sum(w in low for w in NEG)
        out.append({"title": title, "url": url, "source": src, "date": date, "tone": int(np.sign(s))})
    return out


def backtest(c, gain, risk, hold):
    """Past test of today's plan on this stock.
    Every month in history when the stock was in the same kind of uptrend
    (price > 50 DMA > 200 DMA), pretend we bought with the same SL % and
    target %. Success = target hit before SL, or still in profit after `hold` days."""
    v = c.values
    d50 = c.rolling(50).mean().values
    d200 = c.rolling(200).mean().values
    wins = hits = n = 0
    for i in range(200, len(v) - hold, 21):
        if not (v[i] > d50[i] > d200[i]):
            continue
        path = v[i + 1:i + hold + 1] / v[i]
        up = np.argmax(path >= 1 + gain) if (path >= 1 + gain).any() else hold + 1
        dn = np.argmax(path <= 1 - risk) if (path <= 1 - risk).any() else hold + 1
        n += 1
        if up < dn:
            wins += 1; hits += 1
        elif dn > hold and path[-1] > 1:
            wins += 1
    if n < 8:
        return None
    return {"success": round(100 * wins / n), "target_hit": round(100 * hits / n), "trades": n}


def history(symbol, t):
    cache = HERE / "cache" / f"{symbol}_{dt.date.today():%Y%m%d}.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    h = t.history(period="15y", auto_adjust=True)
    cache.parent.mkdir(exist_ok=True)
    for old in cache.parent.glob(f"{symbol}_*.pkl"):
        old.unlink()
    h.to_pickle(cache)
    return h


def hints(x):
    """Plain-language why / do / don't for one stock."""
    f, h, t = x["f"], x["h"], x["t"]
    why = []
    if f["roe"] and f["roe"] > 15: why.append(f"Earns well on its money (ROE {f['roe']:.0f}%).")
    if f["eg"] and f["eg"] > 10: why.append(f"Profits growing fast ({f['eg']:+.0f}% last year).")
    if f["rg"] and f["rg"] > 10: why.append(f"Sales growing ({f['rg']:+.0f}%).")
    if h["c10"] and h["c10"] > 12: why.append(f"Grew {h['c10']:.0f}% a year over 10 years.")
    if h["win1"] and h["win1"] > 65: why.append(f"Up after 1 year in {h['win1']:.0f}% of past buys.")
    if t["d50"] and x["price"] > t["d50"] > t["d200"]: why.append("Price is in a steady uptrend.")
    if f["upside"] and f["upside"] > 8: why.append(f"Analysts see {f['upside']:.0f}% upside.")
    do = ["Buy in 2-3 parts, not all at once.",
          f"Add more only if price stays above the stop loss and business numbers stay strong.",
          "Check results every quarter (profit, sales, debt)."]
    if t["rsi"] and t["rsi"] > 65: do.insert(0, f"RSI is high ({t['rsi']:.0f}) - wait for a small dip before the first buy.")
    dont = ["Don't put more than 10-15% of your money in one stock.",
            "Don't move the stop loss lower once set.",
            "Don't buy more just because the price fell - check why first."]
    if f["pe"] and f["pe"] > 50: dont.insert(0, f"Valuation is high (PE {f['pe']:.0f}) - don't chase sharp jumps.")
    if f["de"] and f["de"] > 1 and x["sector"] != "Financial Services":
        dont.insert(0, f"Debt is high (D/E {f['de']}) - watch it closely.")
    return {"why": why[:5] or ["Passes the screen on balance of all checks."], "do": do[:4], "dont": dont[:4]}


def analyse(symbol, name, group="Other"):
    """Always NSE (.NS) data."""
    t = yf.Ticker(symbol + ".NS")
    h = history(symbol, t)
    if len(h) < 250:
        raise ValueError("less than 1 year of price history")
    c = h["Close"].dropna()
    p = float(c.iloc[-1])
    d50, d200 = float(c.rolling(50).mean().iloc[-1]), float(c.rolling(200).mean().iloc[-1])
    hi52 = float(c.iloc[-252:].max())
    ret = lambda n: float(c.iloc[-1] / c.iloc[-n] - 1) if len(c) > n else None
    r6, r12 = ret(126), ret(252)
    cagr = lambda yrs: (float((c.iloc[-1] / c.iloc[-252 * yrs]) ** (1 / yrs) - 1)
                        if len(c) > 252 * yrs else None)
    c3, c5, c10 = cagr(3), cagr(5), cagr(10)
    roll1 = (c.shift(-252) / c - 1).dropna()          # every past 1-year holding
    roll2 = (c.shift(-504) / c - 1).dropna()          # every past 2-year holding
    win1 = float((roll1 > 0).mean()) if len(roll1) else None
    win2 = float((roll2 > 0).mean()) if len(roll2) else None
    med1 = float(roll1.median()) if len(roll1) else None
    dd = float((c / c.cummax() - 1).min())
    vol = float(c.pct_change().std() * math.sqrt(252))
    years = round(len(c) / 252, 1)

    info = {}
    try:
        info = t.info or {}
    except Exception:
        pass
    g = lambda k: num(info.get(k))
    roe, de, eg, rg = g("returnOnEquity"), g("debtToEquity"), g("earningsGrowth"), g("revenueGrowth")
    pm, pe, pb, dy = g("profitMargins"), g("trailingPE"), g("priceToBook"), g("dividendYield")
    mcap, tgt, nan_ = g("marketCap"), g("targetMeanPrice"), g("numberOfAnalystOpinions")
    sector = info.get("sector") or "-"
    news = news_of(t)
    tone = sum(n["tone"] for n in news) / len(news) if news else 0.0

    # ---- component scores, each 0-100 ----
    tchk = [p > d50, d50 > d200, p >= 0.85 * hi52, (r6 or 0) > 0, (r12 or 0) > 0, 40 <= rsi(c) <= 70]
    T = 100 * sum(tchk) / len(tchk)

    def pts(v, good, ok):            # 1 / 0.5 / 0 ; unknown = 0.5
        if v is None:
            return 0.5
        return 1.0 if good(v) else 0.5 if ok(v) else 0.0
    fchk = [pts(roe, lambda v: v > .18, lambda v: v > .12),
            pts(None if sector == "Financial Services" else de, lambda v: v < 50, lambda v: v < 120),
            pts(eg, lambda v: v > .10, lambda v: v > 0),
            pts(rg, lambda v: v > .10, lambda v: v > .03),
            pts(pm, lambda v: v > .12, lambda v: v > .06),
            pts(pe, lambda v: 0 < v < 30, lambda v: 0 < v < 55)]
    F = 100 * sum(fchk) / len(fchk)
    hchk = [pts(win1, lambda v: v > .70, lambda v: v > .55),
            pts(c5, lambda v: v > .15, lambda v: v > .08),
            pts(c10, lambda v: v > .15, lambda v: v > .10),
            pts(dd, lambda v: v > -.40, lambda v: v > -.60),
            pts(vol, lambda v: v < .28, lambda v: v < .40)]
    H = 100 * sum(hchk) / len(hchk)
    N = 50 + 50 * clip(tone, -1, 1)
    up = (tgt / p - 1) if tgt else None
    A = 50 if up is None else clip(50 + up * 200, 0, 100)    # +25% upside = 100

    def rr(target, sl):
        return round((target - p) / (p - sl), 2) if p > sl else None

    # ---- 1 year ----
    hist_t = p * (1 + clip(med1 if med1 is not None else .12, .10, .35))
    t1 = (hist_t + tgt) / 2 if tgt else hist_t
    t1 = clip(t1, p * 1.12, p * 1.45)
    sl1 = clip(d200 * 0.95, p * 0.80, p * 0.90)
    s1 = .35 * T + .25 * F + .15 * H + .10 * N + .15 * A
    # ---- 2 years ----
    g2 = clip(c5 if c5 is not None else (c3 if c3 is not None else .10), .10, .25)
    t2 = p * (1 + g2) ** 2
    sl2 = clip(d200 * 0.90, p * 0.75, p * 0.85)
    s2 = .20 * T + .35 * F + .25 * H + .05 * N + .15 * A
    # ---- 10-15 years ----
    base = [x for x in (c10, c5) if x is not None]
    g15 = clip(min(base) * 0.8 if base else .08, .06, .14)       # conservative growth guess
    s3 = .05 * T + .45 * F + .45 * H + .05 * N
    if c10 is None:
        s3 -= 10                                                   # short track record penalty

    # ---- multibagger idea (3 yrs): fast growth, high ROE, low debt, not a giant ----
    g3 = clip(min(x for x in (c3, c5, .30) if x is not None) * 0.8, .12, .30)
    tmb = p * (1 + g3) ** 3
    slmb = clip(d200 * 0.85, p * 0.70, p * 0.80)
    mcr = mcap / 1e7 if mcap else None                          # market cap in Rs crore
    mchk = [pts(rg, lambda v: v > .20, lambda v: v > .12),
            pts(eg, lambda v: v > .25, lambda v: v > .12),
            pts(roe, lambda v: v > .20, lambda v: v > .15),
            pts(None if sector == "Financial Services" else de, lambda v: v < 30, lambda v: v < 80),
            pts(c3, lambda v: v > .25, lambda v: v > .15),
            pts(mcr, lambda v: v < 60000, lambda v: v < 150000),
            1.0 if p > d200 else 0.0]
    smb = 100 * sum(mchk) / len(mchk)
    btmb = backtest(c, tmb / p - 1, 1 - slmb / p, 756)

    bt1 = backtest(c, t1 / p - 1, 1 - sl1 / p, 252)
    bt2 = backtest(c, t2 / p - 1, 1 - sl2 / p, 504)
    roll5 = ((c.shift(-1260) / c) ** 0.2 - 1).dropna()     # every past 5-year hold
    bt15 = ({"success": round(100 * float((roll5 > 0.08).mean())), "trades": int(len(roll5) // 21),
             "worst5y": round(100 * float(roll5.min()), 1)} if len(roll5) > 250 else None)

    reasons = []
    if roe is not None: reasons.append(f"ROE {roe*100:.0f}%")
    if eg is not None: reasons.append(f"Profit growth {eg*100:+.0f}%")
    if c5 is not None: reasons.append(f"5y CAGR {c5*100:.0f}%")
    if c10 is not None: reasons.append(f"10y CAGR {c10*100:.0f}%")
    if win1 is not None: reasons.append(f"Up in {win1*100:.0f}% of past 1y holds")
    reasons.append("Uptrend" if tchk[0] and tchk[1] else "Below trend")

    r = lambda v, k=1: None if v is None else round(v, k)
    pc = lambda v: None if v is None else round(v * 100, 1)
    return {
        "name": name, "symbol": symbol, "exchange": "NSE", "group": group, "sector": sector,
        "mb": {"score": r(smb, 0), "buy": r(p), "sl": r(slmb), "target": r(tmb), "rr": rr(tmb, slmb),
               "gain": pc(tmb / p - 1), "risk": pc(1 - slmb / p), "growth": pc(g3), "bt": btmb}, "price": r(p), "mcap_cr": r(mcap / 1e7 if mcap else None, 0),
        "scores": {"tech": r(T, 0), "fund": r(F, 0), "hist": r(H, 0), "news": r(N, 0), "analyst": r(A, 0)},
        "y1": {"score": r(s1, 0), "buy": r(p), "sl": r(sl1), "target": r(t1), "rr": rr(t1, sl1),
               "gain": pc(t1 / p - 1), "risk": pc(1 - sl1 / p), "bt": bt1},
        "y2": {"score": r(s2, 0), "buy": r(p), "sl": r(sl2), "target": r(t2), "rr": rr(t2, sl2),
               "gain": pc(t2 / p - 1), "risk": pc(1 - sl2 / p), "bt": bt2},
        "y15": {"score": r(s3, 0), "buy": r(p), "growth": pc(g15), "t10": r(p * (1 + g15) ** 10, 0),
                "t15": r(p * (1 + g15) ** 15, 0), "bt": bt15},
        "f": {"roe": pc(roe), "de": r(de / 100 if de is not None else None, 2), "eg": pc(eg), "rg": pc(rg),
              "pm": pc(pm), "pe": r(pe), "pb": r(pb), "dy": r(dy, 2), "analyst_target": r(tgt),
              "analysts": nan_, "upside": pc(up)},
        "t": {"d50": r(d50), "d200": r(d200), "hi52": r(hi52), "rsi": r(rsi(c)), "r6": pc(r6), "r12": pc(r12)},
        "h": {"years": years, "c3": pc(c3), "c5": pc(c5), "c10": pc(c10), "win1": pc(win1), "win2": pc(win2),
              "med1": pc(med1), "maxdd": pc(dd), "vol": pc(vol)},
        "reasons": reasons[:5], "news": news[:4],
    }


CYCLICAL = ("Basic Materials", "Energy")
SIZE_RISK = {"Nifty 50": 0, "Next 50": 5, "Midcap": 12, "Smallcap": 20}


def extras(x):
    """Adds risk factor (0-100, higher = riskier) and the Small Cap plan (same 3-year plan as multibagger)."""
    h, f = x["h"], x["f"]
    vol, dd = h.get("vol") or 30, h.get("maxdd") or -50
    why, pts_ = [], 0
    v = clip((vol - 15) / 35, 0, 1) * 35; pts_ += v
    why.append(f"Yearly swing {vol:.0f}%")
    d = clip((-dd - 30) / 50, 0, 1) * 25; pts_ += d
    why.append(f"Worst fall {dd:.0f}%")
    sz = SIZE_RISK.get(x["group"], 15 if (x.get("mcap_cr") or 0) < 50000 else 5); pts_ += sz
    why.append({0: "Top 50 company", 5: "Top 100 company", 12: "Mid-size company", 20: "Small company"}.get(sz, "Size unknown"))
    de = f.get("de")
    if de is not None and x["sector"] != "Financial Services" and de > 0.5:
        pts_ += 10 if de > 1 else 5; why.append(f"Debt {de:.1f}x equity")
    if x["sector"] in CYCLICAL:
        pts_ += 10; why.append("Commodity cycle sector")
    sc = round(clip(pts_, 0, 100))
    x["risk"] = {"score": sc, "level": "Low" if sc < 35 else "Medium" if sc < 60 else "High", "why": why}
    m = x["mb"]
    x["sc"] = dict(m, score=round((x["scores"]["fund"] + x["scores"]["tech"] + (m["score"] or 0)) / 3))
    return x


def rank(x, key):
    v = x[key]["score"] + x[key]["bt"]["success"] - 0.3 * x["risk"]["score"]
    if key == "y15":   # long term: prefer steady businesses, punish big swings and commodity cycles
        v -= max(0, (x["h"]["vol"] or 0) - 30) * 2 + (15 if x["sector"] in CYCLICAL else 0)
    return v


def pick(rows, key, rule, used=None):
    """Top 2 for one group. Needs >= 20 past test cases; a stock is shown in one group only."""
    used = used if used is not None else set()
    ok = [x for x in rows if rule(x) and x["symbol"] not in used]
    ok = [x for x in ok if x[key]["bt"] and x[key]["bt"]["success"] >= 55 and x[key]["bt"].get("trades", 0) >= 20]
    best = sorted(ok, key=lambda x: -rank(x, key))[:TOP_N]
    used.update(x["symbol"] for x in best)
    return sorted((x["symbol"] for x in best), key=lambda s: next(r["name"].lower() for r in rows if r["symbol"] == s))


INDEX_LISTS = (("Nifty 50", "nifty50"), ("Next 50", "niftynext50"),
               ("Midcap", "niftymidcap150"), ("Smallcap", "niftysmallcap250"))


def refresh_universe():
    """Rebuild universe.csv from the official NSE index lists (niftyindices.com).
    If a list cannot be downloaded, that group keeps its stocks from the old file."""
    import urllib.request
    old = load_universe()
    rows, seen, note = [], set(), []
    for grp, key in INDEX_LISTS:
        got = []
        try:
            req = urllib.request.Request(f"https://www.niftyindices.com/IndexConstituent/ind_{key}list.csv",
                                         headers={"User-Agent": "Mozilla/5.0"})
            text = urllib.request.urlopen(req, timeout=20).read().decode("utf-8-sig")
            for r in csv.DictReader(text.splitlines()):
                sym = (r.get("Symbol") or "").strip()
                name = (r.get("Company Name") or "").strip()
                for tail in (" Ltd.", " Ltd", " Limited"):
                    if name.endswith(tail):
                        name = name[: -len(tail)]
                if sym:
                    got.append({"symbol": sym, "name": name or sym, "group": grp})
        except Exception as e:
            note.append(f"{grp}: {e}")
        if len(got) < 40:                       # download failed or looks wrong: keep the old stocks of this group
            got = [r for r in old if r["group"] == grp]
            note.append(f"{grp}: kept old list")
        for r in got:
            if r["symbol"] not in seen:
                seen.add(r["symbol"]); rows.append(r)
    rows.sort(key=lambda r: r["name"].lower())
    with open(HERE / "universe.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["symbol", "name", "group"]); w.writeheader(); w.writerows(rows)
    added = sorted({r["symbol"] for r in rows} - {r["symbol"] for r in old})
    removed = sorted({r["symbol"] for r in old} - {r["symbol"] for r in rows})
    print(f"Stock list: {len(rows)} stocks, +{len(added)} added, -{len(removed)} removed. {'; '.join(note)}")
    return {"added": added, "removed": removed}


def load_universe():
    with open(HERE / "universe.csv", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    if "--rebuild" in sys.argv:     # re-rank + rebuild page from saved data, no download
        data = json.loads((HERE / "site" / "data.json").read_text(encoding="utf-8"))
        return publish(data["stocks"], data["skipped"], data["asof"])
    changes = refresh_universe() if "--no-list-update" not in sys.argv else None
    uni = load_universe()
    rows, skipped = [], []
    for i, u in enumerate(uni, 1):
        try:
            x = analyse(u["symbol"], u["name"], u.get("group") or "Other")
            x["hints"] = hints(x)
            rows.append(x)
        except Exception as e:
            skipped.append(f"{u['symbol']}: {e}")
        print(f"\r[{'#' * (30 * i // len(uni)):<30}] {100 * i // len(uni)}%  {u['symbol']:<12}", end="", flush=True)
        (HERE / "progress.json").write_text(json.dumps({"pct": 100 * i // len(uni), "msg": u["symbol"]}))
        time.sleep(0.3)
    print()
    rows.sort(key=lambda x: x["name"].lower())
    publish(rows, skipped, dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).strftime("%d %b %Y, %H:%M"), changes)


def _old_ts():
    try:
        return json.loads((HERE / "site" / "data.json").read_text(encoding="utf-8")).get("ts", 0)
    except Exception:
        return 0


def publish(rows, skipped, asof, changes=None):
    for x in rows:
        extras(x)
    used = set()
    picks = {
        "y1": pick(rows, "y1", used=used, rule=lambda x: (x["y1"]["rr"] or 0) >= 1.5 and x["scores"]["tech"] >= 66),
        "y2": pick(rows, "y2", used=used, rule=lambda x: (x["y2"]["rr"] or 0) >= 1.5 and x["scores"]["fund"] >= 50),
        "y15": pick(rows, "y15", used=used, rule=lambda x: x["scores"]["fund"] >= 58 and (x["h"]["c10"] is not None)),
        "mb": pick(rows, "mb", used=used, rule=lambda x: x["mb"]["score"] >= 70 and x["group"] in ("Midcap", "Other") and (x["mb"]["rr"] or 0) >= 1.5),
        "sc": pick(rows, "sc", used=used, rule=lambda x: x["group"] == "Smallcap" and x["scores"]["fund"] >= 50 and (x["sc"]["rr"] or 0) >= 1.5),
    }
    if changes is None:
        try:
            changes = json.loads((HERE / "site" / "data.json").read_text(encoding="utf-8")).get("changes")
        except Exception:
            changes = None
    data = {"changes": changes, "asof": asof, "ts": int(time.time()) if "--rebuild" not in sys.argv else _old_ts(), "count": len(rows),
            "skipped": skipped, "picks": picks, "stocks": rows}
    site = HERE / "site"
    site.mkdir(exist_ok=True)
    js = json.dumps(data, ensure_ascii=False)
    (site / "data.json").write_text(js, encoding="utf-8")
    html = (HERE / "template.html").read_text(encoding="utf-8").replace("/*__DATA__*/null", js)
    (site / "index.html").write_text(html, encoding="utf-8")
    name = {x["symbol"]: x["name"] for x in rows}
    for k, lab in (("y1", "1 year"), ("y2", "2 years"), ("y15", "10-15 years"), ("mb", "multibagger"), ("sc", "small cap")):
        print(f"{lab:>12}: {', '.join(name[s] for s in picks[k]) or 'none'}")
    print(f"Checked {len(rows)}, skipped {len(skipped)}. Open: {site / 'index.html'}")


if __name__ == "__main__":
    main()
