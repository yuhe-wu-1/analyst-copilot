"""Extra evidence for questions about change, added to the passages before the model writes.

Text passages are a poor source for "how much did X change?": the figures may not be in them,
and the model mustn't calculate. So when a question names a metric, its values for every period
in the time window are fetched from the computed XBRL data, as of the as-of date, and the changes
between consecutive periods and across the whole span are calculated here, in code. The model
quotes them; the verifier checks them like any other number; the direction check uses their sign.

When the question asks how something changed, the detected filing changes on its topic are added
too (search_change_records): every paragraph added, deleted or reworded between a filing and the
same filing a year earlier, with the text before and after. These come straight from change
detection, which uses no AI, so they don't depend on the AI materiality labels, which miss about
half of material changes.
"""
from __future__ import annotations

import re
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from copilot.analysis.agent_tools import COMPUTED, RAW_QUARTERLY
from copilot.analysis.facts import FactSheet, fmt_money, fmt_pct, fmt_pp

ET = ZoneInfo("America/New_York")

# Words in a question -> metric names. More specific phrases first ("operating margin" before
# "operating income"), and at most MAX_METRICS per question.
METRIC_WORDS = [
    (r"gross margin", "gross_margin"), (r"operating margin", "operating_margin"),
    (r"net margin|profit margin", "net_margin"), (r"free cash flow|\bfcf\b", "fcf_ttm"),
    (r"\bcapex\b|capital expenditure|capital spending", "capex"), (r"gross profit", "gross_profit"),
    (r"operating income", "operating_income"), (r"net income|\bearnings\b", "net_income"),
    (r"\bsbc\b|stock-based comp|share-based comp", "sbc"), (r"net debt", "net_debt"),
    (r"operating cash flow", "ocf"), (r"\brevenue|\bsales\b|top line", "revenue"),
    (r"\bdso\b|days sales outstanding|receivable days", "dso"), (r"\bdio\b|inventory days", "dio"),
]
MAX_METRICS = 3


def metrics_in(question: str) -> list[str]:
    out, taken = [], ""
    for pattern, name in METRIC_WORDS:
        m = re.search(pattern, question, re.I)
        if m and name not in out and m.group(0).lower() not in taken:
            out.append(name)
            taken += " " + m.group(0).lower()
    return out[:MAX_METRICS]


def _when(anchor) -> datetime:
    if anchor is None:
        return datetime.now(ET)
    a = pd.Timestamp(anchor)
    return (a.tz_localize(ET) if a.tzinfo is None else a.tz_convert(ET)).to_pydatetime().replace(hour=23)


def _series(con, ticker: str, metric: str, ends: list[pd.Timestamp], when: datetime) -> list[tuple]:
    """(period end, value) for each period end in `ends` (within 10 days, for 52/53-week years),
    as known at `when`: computed metrics as of that date, reported figures filed by then."""
    if not ends:
        return []
    lo, hi = min(ends) - pd.Timedelta(days=10), max(ends) + pd.Timedelta(days=10)
    w_utc = pd.Timestamp(when).tz_convert("UTC").tz_localize(None)
    if metric in COMPUTED:
        rows = con.execute("""
            SELECT quarter_end, value FROM fundamentals
            WHERE ticker = ? AND metric = ? AND as_of <= ? AND quarter_end BETWEEN ? AND ?
            QUALIFY row_number() OVER (PARTITION BY quarter_end ORDER BY as_of DESC) = 1
            ORDER BY quarter_end""", [ticker, metric, w_utc, lo, hi]).fetchall()
    else:
        rows = con.execute("""
            SELECT "end", value FROM financials
            WHERE ticker = ? AND metric = ? AND period = 'Q' AND filed <= ? AND "end" BETWEEN ? AND ?
            QUALIFY row_number() OVER (PARTITION BY "end" ORDER BY filed DESC) = 1
            ORDER BY "end" """, [ticker, metric, pd.Timestamp(when).date(), lo, hi]).fetchall()
    keep = []
    for d, v in rows:
        d = pd.Timestamp(d)
        if v is not None and any(abs((d - e).days) <= 10 for e in ends):
            keep.append((d, float(v)))
    return keep


def _fmt_of(metric: str):
    return COMPUTED.get(metric, fmt_money) if metric not in RAW_QUARTERLY else fmt_money


def add_metric_changes(sheet: FactSheet, con, tickers: list[str], question: str, window_chunks, anchor,
                       changes: bool = True) -> int:
    """Add each named metric's value per period in the window, and, with `changes`, the calculated
    changes (consecutive periods, and first to last). Returns how many facts were added."""
    metrics = metrics_in(question)
    if not metrics or not window_chunks:
        return 0
    from copilot.analysis.periods import nominal_end
    when, added = _when(anchor), 0
    for t in tickers:
        ends = sorted({nominal_end(c.report_date) for c in window_chunks if c.ticker == t})
        for m in metrics:
            series = _series(con, t, m, ends, when)
            fmt = _fmt_of(m)
            for d, v in series:
                sheet.add(f"{t} {m} by period", f"{t} {m}, quarter ended {d:%Y-%m-%d}", v, fmt,
                          "computed from SEC XBRL" if m in COMPUTED else "SEC XBRL (quarterly, as reported)")
                added += 1
            pairs = list(zip(series, series[1:])) if changes else []
            if changes and len(series) > 2:
                pairs.append((series[0], series[-1]))
            for (d0, v0), (d1, v1) in pairs:
                span = f"from quarter ended {d0:%Y-%m-%d} to quarter ended {d1:%Y-%m-%d}"
                if fmt in (fmt_pct,):                      # a ratio: change in percentage points
                    sheet.add(f"{t} {m} changes", f"{t} {m} change {span} (calculated)", v1 - v0, fmt_pp,
                              "calculated from the values above")
                elif v0:                                    # an amount: percentage change
                    sheet.add(f"{t} {m} changes", f"{t} {m} change {span}, percent (calculated)",
                              v1 / v0 - 1, fmt_pct, "calculated from the values above")
                else:
                    continue
                added += 1
    return added


CHANGE_TYPES = ("added", "deleted", "modified")
CHANGE_CHARS = 700


def search_change_records(con, tickers: list[str], question: str, start, end, anchor,
                          limit: int = 5) -> list[dict]:
    """The detected changes most relevant to the question, from filings whose period ends between
    `start` and `end` and that were public by the as-of date. Ranked by the same BM25 search as
    passages, over each change's text before and after. Numbers-only and moved paragraphs are
    left out: they aren't changes in what the company discloses."""
    from copilot.analysis.rag import BM25Index, query_parts
    if not tickers:
        return []
    w_utc = pd.Timestamp(_when(anchor)).tz_convert("UTC").tz_localize(None)
    rows = con.execute(f"""
        SELECT c.change_id, f.ticker, f.form, f.report_date, p.report_date AS prior_date, c.section,
               c.change_type, coalesce(c.text_before, ''), coalesce(c.text_after, ''), coalesce(c.counterpart, '')
        FROM filing_changes c JOIN filings f ON f.accession_no = c.accession_no
        LEFT JOIN filings p ON p.accession_no = c.prior_accession_no
        WHERE f.ticker IN ({','.join('?' * len(tickers))})
          AND c.change_type IN ('added', 'deleted', 'modified')
          AND f.accepted_at_utc <= ? AND f.report_date BETWEEN ? AND ?""",
        [t.upper() for t in tickers] + [w_utc, pd.Timestamp(start) - pd.Timedelta(days=10),
                                         pd.Timestamp(end) + pd.Timedelta(days=10)]).fetchall()
    if not rows:
        return []
    index = BM25Index().fit([f"{r[7]} {r[8]}" for r in rows])
    hits = index.search_grouped(*query_parts(question), top_k=limit)
    keys = ("change_id", "ticker", "form", "report_date", "prior_date", "section", "change_type",
            "before", "after", "counterpart")
    return [dict(zip(keys, rows[i])) for i, _ in hits]


def describe_change(ch: dict) -> tuple[str, str]:
    """(label, text) of a change record, as a citable fact: what was added, deleted or reworded,
    with the similar paragraph from the other filing when an addition or deletion may be a rewrite."""
    label = (f"{ch['ticker']} {ch['form']} period ending {pd.Timestamp(ch['report_date']):%Y-%m-%d} vs "
             f"{pd.Timestamp(ch['prior_date']):%Y-%m-%d}, {ch['section']}, "
             f"{'REWORDED' if ch['change_type'] == 'modified' else ch['change_type'].upper()}")
    cut = lambda x: x if len(x) <= CHANGE_CHARS else x[:CHANGE_CHARS].rsplit(" ", 1)[0] + " …"  # noqa: E731
    if ch["change_type"] == "modified":
        text = f'before: "{cut(ch["before"])}" after: "{cut(ch["after"])}"'
    elif ch["change_type"] == "added":
        text = f'added: "{cut(ch["after"])}"'
    else:
        text = f'deleted: "{cut(ch["before"])}"'
    if ch["counterpart"]:
        text += f' (POSSIBLE REWRITE: a similar paragraph in the other filing: "{cut(ch["counterpart"])}")'
    return label, text


def add_change_records(sheet: FactSheet, con, tickers: list[str], question: str, window_chunks, anchor,
                       limit: int = 5) -> int:
    """Add the detected changes most relevant to the question, within the time window."""
    if not window_chunks:
        return 0
    dates = [pd.Timestamp(c.report_date) for c in window_chunks]
    found = search_change_records(con, tickers, question, min(dates), max(dates), anchor, limit)
    for ch in found:
        label, text = describe_change(ch)
        sheet.add_text("Filing changes", label, text, f"change {ch['change_id']} (detected by comparing filings)",
                       ch["change_type"], ch["counterpart"])
    return len(found)
