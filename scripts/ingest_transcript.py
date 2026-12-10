"""Load an earnings call transcript (PDF, HTML or text) for search, next to the company's filings.

    python -m scripts.ingest_transcript MSFT call.pdf --dry-run    # read and check, save nothing
    python -m scripts.ingest_transcript MSFT call.pdf              # read, check, save
    python -m scripts.ingest_transcript MSFT call.html --date 2025-10-29
    python -m scripts.ingest_transcript --list MSFT
    python -m scripts.ingest_transcript --remove transcript:MSFT:20251029

Load the company's filings first (scripts.ingest): its fiscal calendar decides which quarter a call
covers. Every check below either passes or stops the load with the reason; --force overrides a
disagreement once you've looked at it. Nothing is guessed silently:

  * the call date comes from the transcript's header (or --date); several dates, none, a date in
    the future, or --date disagreeing with the header stop the load;
  * the quarter is the last fiscal quarter that ended before the call, and must agree with the
    quarter the transcript names ("Q1 2026", "fiscal year 2026 first quarter"); a call more than
    120 days after that quarter ended is stopped too (not an earnings call?);
  * the same call loaded again with different text, or a second call for the same quarter, stops;
  * every speaker found is printed with their side (company, analyst) so a misread can be seen,
    and signs of a missed speaker (a name-like line not taken as one) stop the load.

The transcript is public from the evening of the call (23:59 Eastern) unless --available says
otherwise; --as-of questions only see it from then.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import date, datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from copilot.analysis.periods import fiscal_label
from copilot.data.transcripts import QA, REMARKS, DocumentError, Transcript, read_transcript
from copilot.store import db

ET = ZoneInfo("America/New_York")
MAX_DAYS_AFTER_QUARTER = 120


@dataclass
class Plan:
    ticker: str
    path: Path
    transcript: Transcript | None = None
    call_date: date | None = None
    date_source: str = ""
    period_end: pd.Timestamp | None = None
    period_label: str = ""
    period_check: str = ""
    available_utc: datetime | None = None
    problems: list[str] = field(default_factory=list)     # stop the load (unless --force, where allowed)
    blockers: list[str] = field(default_factory=list)     # stop the load always
    notes: list[str] = field(default_factory=list)
    duplicate: bool = False                               # same call, same text: nothing to do

    @property
    def ok(self) -> bool:
        return not self.problems and not self.blockers


def _label(end, fy_month: int, ticker: str) -> tuple[int, int, str]:
    fy, q = fiscal_label(end, fy_month, ticker)
    return fy, q, f"Q{q} fiscal {fy}"


def prepare(con, ticker: str, path, call_date: date | None = None, period_end: date | None = None,
            available: datetime | None = None, replace: bool = False, today: date | None = None) -> Plan:
    """Read the file and run every check. Saves nothing."""
    ticker = ticker.upper()
    plan = Plan(ticker, Path(path))
    today = today or date.today()

    company = con.execute("SELECT cik, name FROM companies WHERE ticker = ?", [ticker]).fetchone()
    ends, fy_month = db.fiscal_calendar(con, ticker)
    if company is None or fy_month is None:
        plan.blockers.append(f"{ticker} has no 10-K loaded, so its fiscal calendar is unknown. "
                             f"Run: python -m scripts.ingest {ticker}")
        return plan
    try:
        t = read_transcript(plan.path, company=company[1] or ticker)
    except (DocumentError, OSError) as e:
        plan.blockers.append(str(e))
        return plan
    plan.transcript = t
    plan.problems += t.doubts          # a possibly missed speaker would put words in someone else's mouth

    # ---- the call date
    if call_date is not None:
        plan.call_date, plan.date_source = call_date, "--date"
        if t.date_candidates and call_date not in t.date_candidates:
            plan.problems.append(f"--date {call_date} is not the date in the transcript's header "
                                 f"({', '.join(map(str, t.date_candidates))})")
    elif t.call_date is not None:
        plan.call_date, plan.date_source = t.call_date, "transcript header"
    elif t.date_candidates:
        plan.blockers.append("the header has several dates (" + ", ".join(map(str, t.date_candidates))
                             + "): give the call date with --date")
        return plan
    else:
        plan.blockers.append("no call date found in the transcript: give it with --date YYYY-MM-DD")
        return plan
    if plan.call_date > today:
        plan.blockers.append(f"the call date {plan.call_date} is in the future")
        return plan

    # ---- the quarter
    derived = db.reported_quarter_end(plan.call_date, ends, fy_month)
    if period_end is not None:
        plan.period_end = pd.Timestamp(period_end)
        if abs((plan.period_end - derived).days) > 10:
            plan.notes.append(f"--period-end {period_end} overrides the quarter the call date implies "
                              f"({derived:%Y-%m-%d})")
    else:
        plan.period_end = derived
    fy, q, plan.period_label = _label(plan.period_end, fy_month, ticker)
    lag = (pd.Timestamp(plan.call_date) - plan.period_end).days
    if lag < 0:
        plan.problems.append(f"the call ({plan.call_date}) is before the quarter ends ({plan.period_end:%Y-%m-%d})")
    elif lag > MAX_DAYS_AFTER_QUARTER:
        plan.problems.append(f"the call is {lag} days after the quarter ended: is it an earnings call? "
                             "Give the quarter with --period-end if it is")
    if t.stated_period is None:
        plan.period_check = "the transcript doesn't name its quarter; taken from the call date"
        plan.notes.append(plan.period_check + ": check it")
    else:
        sq, sy, said_fiscal = t.stated_period
        cal_y, cal_q = fiscal_label(plan.period_end, 12)
        if (sq, sy) == (q, fy):
            plan.period_check = f"matches the transcript (\"{t.stated_period_text}\")"
        elif not said_fiscal and (sq, sy) == (cal_q, cal_y):
            plan.period_check = (f"matches the transcript (\"{t.stated_period_text}\", read as a calendar "
                                 f"quarter: Q{cal_q} {cal_y})")
        else:
            plan.problems.append(f"the transcript says \"{t.stated_period_text}\" but the call date points "
                                 f"to {plan.period_label} (quarter ending {plan.period_end:%Y-%m-%d})")

    # ---- when it became public
    if available is not None:
        plan.available_utc = (available if available.tzinfo else available.replace(tzinfo=ET)).astimezone(ZoneInfo("UTC"))
    else:
        plan.available_utc = datetime.combine(plan.call_date, time(23, 59), ET).astimezone(ZoneInfo("UTC"))
    if plan.available_utc.date() < plan.call_date - pd.Timedelta(days=1):
        plan.problems.append("--available is before the call")

    # ---- duplicates
    accn = db.transcript_id(ticker, plan.call_date)
    loaded = db.transcripts(con, ticker)
    same = loaded[loaded.accession_no == accn]
    if len(same):
        if same.iloc[0]["text_hash"] == t.text_hash:
            plan.duplicate = True
        elif not replace:
            plan.blockers.append(f"a different transcript of this call is already loaded ({accn}, from "
                                 f"{same.iloc[0]['source_file']}): add --replace to replace it")
    other = loaded[(loaded.accession_no != accn)
                   & (pd.to_datetime(loaded.period_end) == plan.period_end.normalize())]
    if len(other):
        plan.problems.append(f"another call for {plan.period_label} is loaded ({other.iloc[0]['accession_no']}): "
                             "two calls for one quarter usually means a wrong date")
    return plan


def report(plan: Plan) -> str:
    t = plan.transcript
    out = [f"File: {plan.path.name}" + (f" ({t.n_pages} pages)" if t and t.n_pages else "")]
    if t is not None:
        if plan.call_date:
            out.append(f"Call date: {plan.call_date} (from the {plan.date_source})")
        if plan.period_end is not None:
            out.append(f"Quarter: {plan.period_label}, ending {plan.period_end:%Y-%m-%d}"
                       + (f"; {plan.period_check}" if plan.period_check else ""))
        if plan.available_utc:
            out.append(f"Public from: {plan.available_utc.astimezone(ET):%Y-%m-%d %H:%M} ET")
        n_rem = sum(p.section == REMARKS for p in t.paragraphs)
        n_qa = sum(p.section == QA for p in t.paragraphs)
        out.append(f"Paragraphs: {n_rem} prepared remarks, {n_qa} Q&A" + ("" if t.qa_found else " (no Q&A found)"))
        out.append("Speakers:")
        for side in ("company", "analyst", "unknown"):
            names = [f"{n}" + (f" ({r})" if r else "") for n, (s, r) in t.speakers.items() if s == side]
            if names:
                out.append(f"  {side}: " + "; ".join(names))
        for w in t.warnings:
            out.append(f"Note: {w}")
    for n in plan.notes:
        out.append(f"Note: {n}")
    for p in plan.blockers:
        out.append(f"STOPPED: {p}")
    for p in plan.problems:
        out.append(f"PROBLEM: {p}")
    return "\n".join(out)


def save(con, plan: Plan, source_url: str = "") -> str:
    t = plan.transcript
    cik = con.execute("SELECT cik FROM companies WHERE ticker = ?", [plan.ticker]).fetchone()[0]
    speakers = "; ".join(f"{n} ({s}{', ' + r if r else ''})" for n, (s, r) in t.speakers.items())
    return db.save_transcript(
        con, ticker=plan.ticker, cik=cik, event_date=plan.call_date, period_end=plan.period_end,
        period_label=plan.period_label, stated_period=t.stated_period_text, available_at_utc=plan.available_utc,
        source_file=plan.path.name, source_url=source_url, text_hash=t.text_hash, n_pages=t.n_pages,
        speakers=speakers, warnings="; ".join(t.warnings + plan.notes + [f"loaded with --force despite: {x}"
                                                                         for x in plan.problems]),
        paragraphs=t.paragraphs)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ticker", nargs="?")
    p.add_argument("file", nargs="?")
    p.add_argument("--date", type=date.fromisoformat, help="call date, YYYY-MM-DD (if the header lacks it)")
    p.add_argument("--period-end", type=date.fromisoformat, help="end of the quarter the call covers")
    p.add_argument("--available", type=datetime.fromisoformat,
                   help="when the transcript became public, 'YYYY-MM-DD HH:MM' Eastern (default: 23:59 on the call date)")
    p.add_argument("--url", default="", help="where the transcript came from, kept with it")
    p.add_argument("--dry-run", action="store_true", help="read and check only; save nothing")
    p.add_argument("--force", action="store_true", help="load despite the PROBLEM lines (after checking them)")
    p.add_argument("--replace", action="store_true", help="replace a different transcript of the same call")
    p.add_argument("--list", action="store_true", help="list loaded transcripts (optionally for TICKER)")
    p.add_argument("--remove", metavar="ID", help="remove a loaded transcript, e.g. transcript:MSFT:20251029")
    args = p.parse_args()

    con = db.connect()
    if args.list:
        df = db.transcripts(con, args.ticker)
        if df.empty:
            print("No transcripts loaded.")
        for r in df.itertuples():
            print(f"{r.accession_no}  {r.period_label} (ending {pd.Timestamp(r.period_end):%Y-%m-%d})  "
                  f"{r.paragraphs} paragraphs  {r.source_file}")
        return
    if args.remove:
        print("Removed." if db.delete_document(con, args.remove) else f"No transcript {args.remove}.")
        return
    if not (args.ticker and args.file):
        p.error("give TICKER and FILE (or --list / --remove)")

    plan = prepare(con, args.ticker, args.file, call_date=args.date, period_end=args.period_end,
                   available=args.available, replace=args.replace)
    print(report(plan))
    if plan.blockers:
        raise SystemExit(1)
    if plan.duplicate:
        print("\nAlready loaded with identical text: nothing to do.")
        return
    if plan.problems and not args.force:
        print("\nNot saved. Check the PROBLEM lines; if the transcript is right, re-run with --force.")
        raise SystemExit(1)
    if args.dry_run:
        print("\nDry run: nothing saved.")
        return
    accn = save(con, plan, args.url)
    print(f"\nSaved as {accn}. Ask about it with: python -m scripts.ask {plan.ticker} \"...\"")


if __name__ == "__main__":
    main()
