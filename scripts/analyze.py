"""Run Part 2 for tickers already ingested with scripts.ingest.

    python -m scripts.analyze AAPL                        # diffs + fundamentals (free, no LLM)
    python -m scripts.analyze AAPL --classify --limit 40  # also classify up to 40 changes with the LLM
    python -m scripts.analyze AAPL --show-changes          # print the latest filing's changes

Classification asks for confirmation after showing an estimated token count.
"""
from __future__ import annotations

import argparse
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from copilot.analysis import classify as clf
from copilot.analysis.diff import comparable_prior, diff_filing
from copilot.analysis.financials import snapshot
from copilot.store import db

ET = ZoneInfo("America/New_York")
PRIORITY_SECTIONS = ["risk_factors", "mdna", "legal", "business", "market_risk", "controls"]


def run_diffs(con, ticker: str) -> None:
    filings = db.filings_for(con, ticker)
    print(f"\n{ticker}: diffs vs same filing one year earlier")
    for f in filings:
        prior = comparable_prior(filings, f)
        if prior is None:
            continue
        new, old = db.load_sections(con, f["accession_no"]), db.load_sections(con, prior["accession_no"])
        if not new or not old:
            continue
        diffs = diff_filing(old, new)
        db.save_diff(con, f["accession_no"], prior["accession_no"], diffs)
        summary = "  ".join(
            f"{d.section}={d.cosine:.3f}" for d in diffs if d.section in ("risk_factors", "mdna"))
        n_llm = sum(c.llm_eligible for d in diffs for c in d.changes)
        print(f"  {f['form']:5} {f['report_date']} vs {prior['report_date']}  similarity: {summary}  "
              f"changes for review: {n_llm}")


def run_fundamentals(con, ticker: str) -> None:
    panel = db.load_panel(con, ticker)
    if panel.empty:
        print("  no financials; run scripts.ingest first")
        return
    for f in db.filings_for(con, ticker):
        # Values filed on day D are treated as known from D+1 (see xbrl.as_of).
        when = datetime.combine(f["filing_date"] + timedelta(days=1), time(0, 0), tzinfo=ET)
        snap = snapshot(panel, when)
        if snap:
            db.save_snapshot(con, ticker, f["accession_no"], when.replace(tzinfo=None), snap)


def print_fundamentals(con, ticker: str) -> None:
    latest = con.execute("""
        SELECT accession_no, quarter_end FROM fundamentals WHERE ticker = ?
        ORDER BY as_of DESC LIMIT 1""", [ticker]).fetchone()
    if not latest:
        return
    acc, qe = latest
    m = dict(con.execute("SELECT metric, value FROM fundamentals WHERE accession_no = ?", [acc]).fetchall())
    pct = lambda k: f"{m[k]:.1%}" if k in m else "n/a"
    num = lambda k, d=2, unit="": f"{m[k]:.{d}f}{unit}" if k in m else "n/a"
    bn = lambda k: f"${m[k] / 1e9:,.1f}bn" if k in m else "n/a"
    print(f"\n  Latest quarter {qe:%Y-%m-%d}:")
    print(f"    Revenue {bn('revenue')}  growth {pct('revenue_growth_yoy')} YoY  "
          f"(change vs last qtr {pct('revenue_growth_change')})")
    print(f"    Margins: gross {pct('gross_margin')}  operating {pct('operating_margin')}  net {pct('net_margin')}")
    print(f"    TTM: FCF {bn('fcf_ttm')} ({pct('fcf_margin_ttm')} of revenue)  "
          f"cash conversion {num('cash_conversion_ttm', unit='x')}  accrual ratio {num('accrual_ratio', 3)}")
    print(f"    DSO {num('dso', 0)} days ({pct('dso_change_yoy')} vs year ago)  "
          f"inventory days {num('dio', 0)} ({pct('dio_change_yoy')} vs year ago)")
    if "net_debt" in m and m["net_debt"] < 0:
        leverage = f"Net cash {bn('net_debt').replace('-', '')}"
    else:
        leverage = f"Net debt {bn('net_debt')}, {num('net_debt_to_ebitda', unit='x')} EBITDA"
    print(f"    {leverage}  ROE {pct('roe_ttm')}")
    flags = con.execute("SELECT message, value FROM fundamental_flags WHERE accession_no = ?", [acc]).fetchall()
    print("    Flags: " + ("; ".join(f[0] for f in flags) if flags else "none"))


def run_classify(con, ticker: str, limit: int, yes: bool, llm=None, match: str | None = None) -> None:
    df = db.unlabeled_changes(con, ticker, clf.PROMPT_VERSION, sections=PRIORITY_SECTIONS, limit=limit,
                              match=match)
    if df.empty:
        print("\n  Nothing new to classify.")
        return
    inputs = [clf.ChangeInput(r.change_id, r.section, r.change_type, r.text_before or "", r.text_after or "",
                              getattr(r, "counterpart", None) or "")
              for r in df.itertuples()]
    est = clf.estimate_tokens(inputs)
    print(f"\n  {len(inputs)} changes to classify, about {est:,} input tokens (plus a small amount of output).")
    if not yes and input("  Proceed? [y/N] ").strip().lower() != "y":
        return
    if llm is None:
        from copilot.analysis.llm import AnthropicLLM
        llm = AnthropicLLM()
    labels, failures = clf.classify(inputs, llm)
    db.save_labels(con, labels, getattr(llm, "model", "unknown"), clf.PROMPT_VERSION)
    print(f"  Labeled {len(labels)}, failed {len(failures)}. {llm.usage}")
    for cid, why in list(failures.items())[:5]:
        print(f"    failed {cid}: {why}")


def print_material(con, ticker: str, min_materiality: int = 2, n: int = 12) -> None:
    rows = con.execute("""
        SELECT f.form, f.report_date, c.section, c.change_type, l.category, l.direction,
               l.materiality, l.rationale
        FROM change_labels_latest l JOIN filing_changes c USING (change_id)
        JOIN filings f ON f.accession_no = c.accession_no
        WHERE f.ticker = ? AND l.materiality >= ?
        ORDER BY f.accepted_at_utc DESC, l.materiality DESC LIMIT ?""", [ticker, min_materiality, n]).fetchall()
    if not rows:
        return
    print(f"\n  Material changes (materiality >= {min_materiality}):")
    for form, rd, sec, ctype, cat, direction, mat, why in rows:
        print(f"    [{mat}] {form} {rd:%Y-%m-%d} {sec}/{ctype}  {cat}, {direction}: {why}")


def show_changes(con, ticker: str, n: int = 15) -> None:
    acc = con.execute("""SELECT c.accession_no FROM filing_changes c JOIN filings f USING (accession_no)
                         WHERE f.ticker = ? ORDER BY f.accepted_at_utc DESC LIMIT 1""", [ticker]).fetchone()
    if not acc:
        return
    df = con.execute("""SELECT section, change_type, similarity, text_before, text_after FROM filing_changes
                        WHERE accession_no = ? AND llm_eligible ORDER BY section, new_idx""", [acc[0]]).df()
    print(f"\n  Latest filing: {len(df)} changes for review. First {n}:")
    for r in df.head(n).itertuples():
        print(f"\n  [{r.section} / {r.change_type} / sim {r.similarity:.2f}]")
        if r.text_before:
            print(f"    BEFORE: {r.text_before[:220]}")
        if r.text_after:
            print(f"    AFTER:  {r.text_after[:220]}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("tickers", nargs="+")
    p.add_argument("--classify", action="store_true")
    p.add_argument("--limit", type=int, default=40, help="max changes to classify per ticker")
    p.add_argument("--yes", action="store_true", help="skip the cost confirmation")
    p.add_argument("--show-changes", action="store_true")
    p.add_argument("--match", help="only classify changes whose text contains this, e.g. OpenAI")
    args = p.parse_args()

    con = db.connect()
    for t in (x.upper() for x in args.tickers):
        run_diffs(con, t)
        run_fundamentals(con, t)
        print_fundamentals(con, t)
        if args.show_changes:
            show_changes(con, t)
        if args.classify:
            run_classify(con, t, args.limit, args.yes, match=args.match)
        print_material(con, t)


if __name__ == "__main__":
    main()
