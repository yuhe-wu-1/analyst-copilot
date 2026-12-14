"""A cross-asset market snapshot: what moved, rates and credit, volatility, crypto, correlations.

    python -m scripts.market_snapshot --fetch            # download prices (and FRED, if FRED_API_KEY), then report
    python -m scripts.market_snapshot                    # report from what's stored
    python -m scripts.market_snapshot --as-of 2026-11-06 # as it looked at the close that day

The watchlist is copilot/data/watchlist.json. Every number is calculated in code (copilot/analysis/
markets.py) and point in time with --as-of. There is no AI-written summary: a summary is only useful
if it selects what matters, and selecting is a judgment the tables leave to the reader. The week's
largest moves are listed, calculated exactly.
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from copilot.analysis import markets as M
from copilot.analysis.facts import FactSheet
from copilot.store import db

ET = ZoneInfo("America/New_York")
def fetch(watch: dict, start: date) -> None:
    from copilot.data import fred
    from copilot.data.prices import download_prices
    con = db.connect()
    syms = [p["symbol"] for p in watch.get("prices", [])]
    px = download_prices(syms, start)
    db.save_prices(con, px)
    print(f"  prices: {px['ticker'].nunique() if len(px) else 0} of {len(syms)} symbols, {len(px)} rows")
    if not fred.api_key():
        print("  FRED: skipped (set FRED_API_KEY in .env; it's free from fred.stlouisfed.org)")
        return
    n = 0
    for f in watch.get("fred", []):
        try:
            n += db.save_macro_series(con, fred.fetch(f["id"], start))
        except Exception as e:  # keep going: one series failing shouldn't stop the rest
            print(f"  FRED {f['id']}: FAILED - {e}")
    print(f"  FRED: {n} rows")


def _cell(st, w, kind):
    if w not in st["changes"]:
        return "-"
    v = st["changes"][w][1]
    return {"price": M.fmt_signed_pct, "rate": M.fmt_bp, "index": M.fmt_points}[kind](v)


def report(data: dict, watch: dict, when) -> tuple[str, FactSheet]:
    sheet = FactSheet("markets", (when or datetime.now(ET)).strftime("%Y-%m-%d"))
    st = M.add_facts(sheet, data, watch)
    end = M.common_end({k: v for k, v in data.items() if v["kind"] == "price"})
    asof = (f"as of {pd.Timestamp(when):%Y-%m-%d}" if when else "latest") + (f": closes on {end:%Y-%m-%d}" if end is not None else "")
    lines = [f"# Market snapshot, {asof}", "",
             "_Daily closes (yfinance) and FRED series, calculated in code. Prices are measured between the same "
             "weekday closes, crypto included; volatility uses weekday-to-weekday returns for every asset. FRED "
             "series use their latest published day._", ""]
    prices = [k for k, v in data.items() if v["kind"] == "price"]
    if prices:
        lines += ["## Prices", "", "| Asset | Class | Last | Date | 1W | 1M | YTD | 1Y | Vol (1M) | From 1Y high |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for k in prices:
            s, it = st[k], data[k]
            if s["last"] is None:
                continue
            cells = [f"{it['name']} ({k})", it["asset_class"], f"{s['last']:,.2f}", f"{s['last_date']:%Y-%m-%d}"]
            cells += [_cell(s, w, "price") for w in ("1W", "1M", "YTD", "1Y")]
            cells.append(f"{s['vol'] * 100:.0f}%" if "vol" in s else "-")
            cells.append(M.fmt_signed_pct(s["drawdown"]) if "drawdown" in s else "-")
            lines.append("| " + " | ".join(cells) + " |")
        movers = sorted((k for k in prices if "1W" in st[k]["changes"]), key=lambda k: -abs(st[k]["changes"]["1W"][1]))[:5]
        if movers:
            lines += ["", "**Largest moves this week:** " + "; ".join(
                f"{data[k]['name']} {M.fmt_signed_pct(st[k]['changes']['1W'][1])}" for k in movers)]
        lines.append("")
    others = [k for k, v in data.items() if v["kind"] != "price"]
    if others:
        lines += ["## Rates, credit and volatility", "", "| Series | Last | Date | 1W | 1M | YTD | 1Y |", "|---|---|---|---|---|---|---|"]
        for k in others:
            s, it = st[k], data[k]
            last = f"{s['last']:.2f}%" if it["kind"] == "rate" else f"{s['last']:.2f}"
            lines.append(f"| {it['name']} ({k}) | {last} | {s['last_date']:%Y-%m-%d} | "
                         + " | ".join(_cell(s, w, it["kind"]) for w in ("1W", "1M", "YTD", "1Y")) + " |")
        behind = sorted({st[k]["last_date"] for k in others if data[k]["kind"] == "rate"
                         and end is not None and st[k]["last_date"] < end})
        if behind:
            lines += ["", f"_Dated {', '.join(f'{d:%Y-%m-%d}' for d in behind)}, before the prices' {end:%Y-%m-%d}: "
                      "FRED publishes these series a business day or more later, so the latest day isn't out yet._"]
        curves = []
        for sp in watch.get("spreads", []):
            lo, sh = data.get(sp["long"]), data.get(sp["short"])
            if lo and sh:
                diff = (lo["s"] - sh["s"]).dropna() * 100
                if len(diff):
                    cs = M.stats({"kind": "index", "s": diff})
                    curves.append([sp["name"], f"{cs['last']:+.0f} bp", f"{cs['last_date']:%Y-%m-%d}"]
                                  + [M.fmt_bp(cs["changes"][w][1]) if w in cs["changes"] else "-"
                                     for w in ("1W", "1M", "YTD", "1Y")])
        if curves:
            lines += ["", "| Curve | Level | Date | 1W | 1M | YTD | 1Y |", "|---|---|---|---|---|---|---|"]
            lines += ["| " + " | ".join(c) + " |" for c in curves]
        lines.append("")
    corr = [f for f in sheet.facts if f.group == "Markets: correlation"]
    if corr:
        lines += ["## Correlations (daily returns, 3 months)", ""] + [f"- {f.label}: {f.display}" for f in corr] + [""]
    missing = [p["symbol"] for p in watch.get("prices", []) if p["symbol"] not in data] + \
              [f["id"] for f in watch.get("fred", []) if f["id"] not in data]
    if missing:
        lines += [f"_Not loaded: {', '.join(missing)}. Run with --fetch (FRED series need FRED_API_KEY)._", ""]
    return "\n".join(lines), sheet


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fetch", action="store_true", help="download prices and FRED series first")
    p.add_argument("--start", default=None, help="with --fetch: first date (default: 2 years ago)")
    p.add_argument("--as-of", help="YYYY-MM-DD: the snapshot as of that day's close")
    p.add_argument("--watchlist", default=str(M.WATCHLIST))
    p.add_argument("--out", default="reports")
    args = p.parse_args()
    watch = M.load_watchlist(Path(args.watchlist))
    if args.fetch:
        fetch(watch, date.fromisoformat(args.start) if args.start else date.today() - timedelta(days=730))
    when = datetime.combine(date.fromisoformat(args.as_of), time(23, 0), tzinfo=ET) if args.as_of else None
    data = M.load_series(db.connect(), watch, when)
    if not data:
        raise SystemExit("No market data stored. Run: python -m scripts.market_snapshot --fetch")
    text, sheet = report(data, watch, when)
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    stamp = (pd.Timestamp(when) if when else pd.Timestamp.now()).strftime("%Y%m%d")
    path = out / f"market_snapshot_{stamp}.md"
    path.write_text(text)
    print(f"Wrote {path} ({len(sheet.facts)} facts).")


if __name__ == "__main__":
    main()
