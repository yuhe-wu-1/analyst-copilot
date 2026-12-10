"""Run the Part 1 data layer end to end.

Examples:
    python -m scripts.ingest AAPL --max-filings 8
    python -m scripts.ingest AAPL MSFT NVDA --start 2018-01-01
    python -m scripts.ingest AAPL --check-tz          # verify acceptance-time handling once
"""
from __future__ import annotations

import argparse
from datetime import date

import pandas as pd

from copilot.data import edgar as edgar_mod
from copilot.data.edgar import Edgar
from copilot.data.http import SecClient
from copilot.data.prices import download_prices, download_splits
from copilot.data.sections import parse_press_release, merge_annual_report, parse_filing, sections_needing_annual_report
from copilot.data.xbrl import build_panel, facts_frame, fetch_companyfacts
from copilot.store import db


def check_timezone(ed: Edgar, ticker: str) -> None:
    """Compare parsed acceptance time with the SGML header (authoritative, Eastern)."""
    setting = edgar_mod.ACCEPTANCE_WALLCLOCK_IS_EASTERN
    for f in ed.filings(ticker)[-3:]:
        header = ed.header_acceptance(f)
        print(f"{f.accession_no}  header={header}  parsed={f.accepted_at}  ({f.accepted_at_et:%H:%M} ET)")
        if header is None:
            print("  could not read SGML header")
        elif header == f.accepted_at:
            print(f"  -> OK: ACCEPTANCE_WALLCLOCK_IS_EASTERN = {setting} is correct")
        else:
            print(f"  -> MISMATCH: change ACCEPTANCE_WALLCLOCK_IS_EASTERN to {not setting} in edgar.py")


def ingest_ticker(ed: Edgar, client: SecClient, con, ticker: str, start: date, max_filings: int | None,
                  press_releases: bool = True) -> None:
    cik = ed.ticker_to_cik(ticker)
    db.upsert_company(con, ticker, cik, ed.company_name(ticker))

    filings = ed.filings(ticker, forms=("10-K", "10-Q", "8-K"), start=start)
    periodic = [f for f in filings if f.form in ("10-K", "10-Q")]
    earnings = [f for f in filings if f.is_earnings_release]
    if max_filings:
        periodic = periodic[-max_filings:]
    db.upsert_filings(con, periodic + earnings)
    older = ed.predecessors.get(ticker, [])
    also = "".join(f", plus predecessor CIK {c} before {u}" for c, u in older)
    print(f"\n{ticker} (CIK {cik}{also}): {len(periodic)} periodic filings, {len(earnings)} earnings 8-Ks")

    for f in periodic:
        parsed = parse_filing(ed.document(f), f.form)
        if f.form.startswith("10-K") and sections_needing_annual_report(parsed):
            for doc_type, url in ed.documents(f):
                if doc_type.startswith("EX-13"):
                    parsed = merge_annual_report(parsed, client.get_bytes(url))
        db.save_sections(con, f.accession_no, parsed)
        sizes = ", ".join(f"{k}={len(v)}" for k, v in parsed.sections.items())
        flag = f"  !! {'; '.join(parsed.warnings)}" if parsed.warnings else ""
        print(f"  {f.form:5} {f.report_date}  accepted {f.accepted_at_et:%Y-%m-%d %H:%M} ET  [{sizes}]{flag}")

    if press_releases:
        # Earnings releases (8-K, Exhibit 99.1), for search: they're where a quarter, Q4
        # especially, is discussed on its own, often with its income statement as a table.
        n = 0
        for f in earnings:
            html = ed.press_release(f)
            if html:
                db.save_sections(con, f.accession_no, parse_press_release(html))
                n += 1
        print(f"  {n} earnings press releases saved for search")

    print_check(ingest_financials(ed, client, con, ticker))


def company_facts(ed: Edgar, client: SecClient, ticker: str) -> pd.DataFrame:
    """XBRL facts for a ticker, including those its predecessor CIK filed before the company
    re-registered (predecessors.json). Where both report the same period, the earliest filing
    wins later in build_panel (first_reported), which is the original predecessor report."""
    frames = []
    for cik, until in ed.sources(ticker):
        df = facts_frame(fetch_companyfacts(client, cik))
        if until is not None and not df.empty:
            df = df[df["filed"] < pd.Timestamp(until)]
        if not df.empty:
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def ingest_financials(ed: Edgar, client: SecClient, con, ticker: str) -> pd.DataFrame:
    """Financials only (no filing text): enough for peers and valuation."""
    cik = ed.ticker_to_cik(ticker)
    db.upsert_company(con, ticker, cik, ed.company_name(ticker))
    panel = build_panel(company_facts(ed, client, ticker))
    db.save_financials(con, ticker, panel)
    return panel


def ingest_prices(con, tickers: list[str], start: date) -> int:
    tickers = sorted({t.upper() for t in tickers} | {"SPY"})
    px = download_prices(tickers, start)
    db.save_prices(con, px)
    db.save_splits(con, download_splits([t for t in tickers if t != "SPY"]))
    return len(px)


def print_check(panel: pd.DataFrame) -> None:
    """Last 8 quarters of a few metrics, so you can eyeball them against the 10-Qs."""
    if panel.empty:
        print("  no XBRL financials found")
        return
    q = panel[(panel["period"] == "Q") & panel["metric"].isin(["revenue", "gross_profit", "net_income", "ocf"])]
    wide = q.pivot_table(index="end", columns="metric", values="value", aggfunc="first").tail(8)
    print("\n  Last 8 quarters ($m, derived quarters included):")
    print((wide / 1e6).round(1).to_string().replace("\n", "\n  "))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("tickers", nargs="+")
    p.add_argument("--start", default="2018-01-01")
    p.add_argument("--max-filings", type=int, default=None)
    p.add_argument("--no-press-releases", action="store_true", help="skip downloading earnings press releases")
    p.add_argument("--no-prices", action="store_true")
    p.add_argument("--check-tz", action="store_true")
    p.add_argument("--financials-only", action="store_true", help="skip filing text (e.g. for peers)")
    args = p.parse_args()

    client = SecClient()
    ed = Edgar(client)
    if args.check_tz:
        check_timezone(ed, args.tickers[0])
        return

    con = db.connect()
    start = date.fromisoformat(args.start)
    failed = []
    for t in args.tickers:
        try:
            if args.financials_only:
                ingest_financials(ed, client, con, t.upper())
                print(f"{t.upper()}: financials loaded")
            else:
                ingest_ticker(ed, client, con, t.upper(), start, args.max_filings,
                              press_releases=not args.no_press_releases)
        except Exception as e:  # keep going; one bad ticker shouldn't stop a batch
            print(f"\n{t}: FAILED - {e}")
            failed.append(t.upper())

    if not args.no_prices:
        n = ingest_prices(con, args.tickers, start)
        print(f"\nPrices: {n:,} rows (plus split history)")

    warnings = con.execute("SELECT count(*) FROM parse_warnings").fetchone()[0]
    print(f"\nDone. Parse warnings: {warnings} (see table parse_warnings)")
    if failed:
        # A non-zero exit code, so scripts that run ingest (coverage, rag_testbed) can tell it failed.
        raise SystemExit(f"Failed: {', '.join(failed)}. The other companies were loaded.")


if __name__ == "__main__":
    main()
