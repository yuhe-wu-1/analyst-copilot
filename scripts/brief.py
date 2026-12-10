"""Generate an initiation brief.

    python -m scripts.brief MSFT                    # as of now
    python -m scripts.brief MSFT --as-of 2025-06-01 # as an investor would have seen it then
    python -m scripts.brief MSFT --facts-only       # just the fact sheet: free, no AI

Writes briefs/<TICKER>_<date>.md and, alongside it, the fact sheet the writer was given.
Peers come from peers.json; any peer not yet in the database is fetched automatically
(financials and prices only, no filing text).
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from copilot import config
from copilot.analysis import brief as B
from copilot.analysis.peers import load_peers
from copilot.store import db

ET = ZoneInfo("America/New_York")
OUT_DIR = config.ROOT / "briefs"


def ensure_data(con, ticker: str, peers: list[str]) -> None:
    missing_fin = [t for t in peers if not db.has_financials(con, t)]
    missing_px = [t for t in [ticker, *peers, "SPY"] if not db.has_prices(con, t)]
    if not db.has_financials(con, ticker):
        raise SystemExit(f"No data for {ticker}. Run first: python -m scripts.ingest {ticker}")
    if not (missing_fin or missing_px):
        return
    from copilot.data.edgar import Edgar
    from copilot.data.http import SecClient
    from scripts.ingest import ingest_financials, ingest_prices
    client = SecClient()
    ed = Edgar(client)
    for t in missing_fin:
        print(f"  fetching financials for peer {t} ...")
        try:
            ingest_financials(ed, client, con, t)
        except Exception as e:
            print(f"    skipped {t}: {e}")
    if missing_px:
        print(f"  fetching prices for {', '.join(missing_px)} ...")
        ingest_prices(con, [t for t in missing_px if t != "SPY"], date(2018, 1, 1))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("ticker")
    p.add_argument("--as-of", help="YYYY-MM-DD; default is now")
    p.add_argument("--facts-only", action="store_true", help="write the fact sheet only (no AI, free)")
    p.add_argument("--check-peers", action="store_true",
                   help="print market cap and P/E for the company and peers, to compare with a public source")
    args = p.parse_args()

    t = args.ticker.upper()
    when = (datetime.combine(date.fromisoformat(args.as_of), time(23, 0), tzinfo=ET)
            if args.as_of else datetime.now(ET))
    con = db.connect()
    peers = load_peers(t)
    ensure_data(con, t, peers)

    inputs = B.load_inputs(con, t, when, peers)
    if args.check_peers:
        from copilot.analysis.valuation import valuation_snapshot
        print(f"\n{'':6} {'price':>9} {'shares':>9} {'market cap':>11} {'P/E':>7}  share count from")
        for pt, panel in inputs.panels.items():
            v = valuation_snapshot(panel, inputs.prices, inputs.splits, pt, when)
            if not v:
                print(f"{pt:6} no valuation (missing prices or share count)")
                continue
            pe = f"{v['pe_ttm']:.1f}x" if v["pe_ttm"] else "n/a"
            print(f"{pt:6} {v['price']:>9.2f} {v['shares'] / 1e9:>8.2f}bn {v['market_cap'] / 1e12:>9.2f}tn "
                  f"{pe:>7}  {v['share_source']}")
        print("\nCompare market caps with Google Finance or Yahoo. A cap that is off by a clean multiple "
              "(e.g. 2x, 20x) points to a share-count or stock-split problem.")
        return
    sheet, notes = B.build_fact_sheet(inputs)
    OUT_DIR.mkdir(exist_ok=True)
    stem = OUT_DIR / f"{t}_{sheet.as_of}"
    facts_path = Path(f"{stem}_facts.md")
    facts_path.write_text(sheet.to_prompt() + "\n")
    print(f"\n{t}: {len(sheet.facts)} facts -> {facts_path}")
    for n in notes:
        print(f"  note: {n}")
    if args.facts_only:
        return

    from copilot.analysis.llm import WRITER_MODEL, AnthropicLLM
    llm = AnthropicLLM(model=WRITER_MODEL, max_tokens=16000)
    text, rep = B.write_brief(sheet, inputs.name, llm)
    out = Path(f"{stem}.md")
    out.write_text(text)
    print(f"  brief -> {out}")
    print(f"  verifier: {rep.sentences} sentences, {rep.with_numbers} with numbers, {len(rep.removed)} removed, "
          f"{len(rep.flagged)} flagged")
    for s, why in rep.removed:
        print(f"    removed: {s[:90]}...  ({why})")
    for s, why in rep.flagged:
        print(f"    flagged: {s[:90]}...  ({why[:120]})")
    print(f"  {llm.usage}")


if __name__ == "__main__":
    main()
