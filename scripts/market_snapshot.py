"""A cross-asset market snapshot: what moved, rates and credit, volatility, crypto, correlations.

    python -m scripts.market_snapshot --fetch            # download prices (and FRED, if FRED_API_KEY), then report
    python -m scripts.market_snapshot                    # report from what's stored
    python -m scripts.market_snapshot --as-of 2026-11-06 # as it looked at the close that day
    python -m scripts.market_snapshot --summarize        # plus a verified AI summary (one call)

The watchlist is copilot/data/watchlist.json. Every number is calculated in code (copilot/analysis/
markets.py) and point in time with --as-of. The summary may only quote those numbers, each with its
fact ID, and the verifier checks them; it describes what moved, not why, because prices alone
don't say why.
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
SUMMARY_SYSTEM = """You write a short cross-asset market note for a risk team, from the facts below only.
Structure, in this order, as short markdown sections: **Headline** (one sentence); **What moved** (the
largest moves across assets); **Rates and credit**; **Crypto**; **Cross-asset** (correlations,
volatility); **What to watch** (only levels and moves in the facts, e.g. assets far below their 1-year
high, a curve near zero). Rules: cite a fact ID like [F3] after every number; copy numbers as written;
never calculate; describe what moved, never why (the facts are prices, not news); no forecasts,
no recommendations."""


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
    asof = f"as of the close on {pd.Timestamp(when):%Y-%m-%d}" if when else "with the latest data stored"
    lines = [f"# Market snapshot, {asof}", "",
             "_Daily closes (yfinance) and FRED series, calculated in code. Windows are calendar windows; "
             "each value is the last close on or before the date._", ""]
    prices = [k for k, v in data.items() if v["kind"] == "price"]
    if prices:
        lines += ["## Prices", "", "| Asset | Class | Last | Date | 1W | 1M | YTD | 1Y | Vol (1M) | From 1Y high |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for k in prices:
            s, it = st[k], data[k]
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
        curve = [f for f in sheet.facts if "curve" in f.label.lower()]
        if curve:
            lines += ["", "**Curve:** " + "; ".join(f"{f.label}: {f.display}" for f in curve)]
        lines.append("")
    corr = [f for f in sheet.facts if f.group == "Markets: correlation"]
    if corr:
        lines += ["## Correlations (daily returns, 3 months)", ""] + [f"- {f.label}: {f.display}" for f in corr] + [""]
    missing = [p["symbol"] for p in watch.get("prices", []) if p["symbol"] not in data] + \
              [f["id"] for f in watch.get("fred", []) if f["id"] not in data]
    if missing:
        lines += [f"_Not loaded: {', '.join(missing)}. Run with --fetch (FRED series need FRED_API_KEY)._", ""]
    return "\n".join(lines), sheet


def summarize(sheet: FactSheet, llm) -> str:
    from copilot.analysis.verify import DEFAULT_EXTRA_CHECKS, appendix, verify
    prompt = "\n".join(f"[{f.id}] {f.label}: {f.display}" for f in sheet.facts)
    cleaned, rep = verify(llm.call_text(SUMMARY_SYSTEM, prompt), sheet, DEFAULT_EXTRA_CHECKS)
    return "## Summary (AI-written, every number checked against the facts)\n\n" + cleaned + appendix(sheet, rep)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fetch", action="store_true", help="download prices and FRED series first")
    p.add_argument("--start", default=None, help="with --fetch: first date (default: 2 years ago)")
    p.add_argument("--as-of", help="YYYY-MM-DD: the snapshot as of that day's close")
    p.add_argument("--summarize", action="store_true")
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
    if args.summarize:
        from copilot.analysis.llm import WRITER_MODEL, AnthropicLLM
        text = text.replace("## Prices", summarize(sheet, AnthropicLLM(model=WRITER_MODEL, max_tokens=3000)) + "\n## Prices", 1)
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    stamp = (pd.Timestamp(when) if when else pd.Timestamp.now()).strftime("%Y%m%d")
    path = out / f"market_snapshot_{stamp}.md"
    path.write_text(text)
    print(f"Wrote {path} ({len(sheet.facts)} facts).")


if __name__ == "__main__":
    main()
