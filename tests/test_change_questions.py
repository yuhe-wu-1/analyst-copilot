"""Change questions: quarter ranges, span rule, scope tags, start-year fiscal naming."""
import pandas as pd
import pytest

from copilot.analysis import periods, rag
from copilot.analysis.rag import Chunk

ANCHOR = pd.Timestamp("2025-11-15")


@pytest.mark.parametrize("q, want", [
    ("from Q1 to Q3 fiscal 2025", "Q1-Q3 fiscal 2025"),
    ("Q1-Q3 FY25", "Q1-Q3 fiscal 2025"),
    ("between Q1 and Q3 2025", "Q1-Q3 fiscal 2025"),
    ("in Q1, Q2 and Q3 of fiscal 2025", "Q1-Q3 fiscal 2025"),
    ("in Q1 and Q3 2025", "Q1, Q3 fiscal 2025"),
    ("over the first three quarters of fiscal 2025", "Q1-Q3 fiscal 2025"),
    ("in the last two quarters of 2025", "H2 fiscal 2025"),
    ("in the second and third quarters of 2025", "Q2-Q3 fiscal 2025"),
    ("from Q4 FY24 to Q2 FY25", "Q4 fiscal 2024 to Q2 fiscal 2025"),
])
def test_quarter_ranges(q, want):
    assert " and ".join(r.describe() for r in periods.parse_time(q).refs) == want


def test_quarter_span_across_years_selects_each_quarter():
    chunks = [Chunk(d, "MSFT", "10-K" if d.endswith("06-30") else "10-Q", pd.Timestamp(d), "mdna", "Margin text.", d)
              for d in ["2024-03-31", "2024-06-30", "2024-09-30", "2024-12-31", "2025-03-31"]]
    pf = periods.resolve(chunks, "from Q4 FY24 to Q2 FY25", ANCHOR)
    assert sorted(c.accession_no for c in pf.kept) == ["2024-06-30", "2024-09-30", "2024-12-31"]


@pytest.mark.parametrize("q, ok", [
    ("How has gross margin changed?", False),
    ("How has the risk disclosure evolved over time?", False),
    ("How has gross margin changed since the pandemic?", False),
    ("How has gross margin changed over the last 4 quarters?", True),
    ("How did gross margin change from Q1 to Q3 fiscal 2025?", True),
    ("How has gross margin moved year-over-year?", True),
    ("What are their main risks?", True),           # not a change question: no span needed
])
def test_change_questions_must_name_a_period(q, ok):
    assert (rag.span_problem(q) == "") == ok


def test_span_message_gives_examples():
    msg = rag.span_problem("How has gross margin changed?")
    assert "over the last 4 quarters" in msg and "since fiscal 2023" in msg


def test_start_year_fiscal_naming():
    assert periods.fiscal_label("2025-02-01", 1, "TGT") == (2024, 4)        # Target's fiscal 2024
    assert periods.fiscal_label("2025-01-31", 1, "WMT") == (2025, 4)        # Walmart's fiscal 2025


@pytest.mark.parametrize("text, want", [
    ("Revenue for the three months ended March 31, 2025 increased 13%.", {"quarter"}),
    ("Revenue for the nine months ended March 31, 2025 increased 15%.", {"ytd"}),
    ("For fiscal year 2025, revenue increased 15%.", {"annual"}),
    ("We face intense competition.", set()),
])
def test_detect_scope(text, want):
    assert rag.detect_scope(text) == want


def test_scope_carries_forward_from_headings():
    paras = ["Three Months Ended March 31, 2025 Compared with Three Months Ended March 31, 2024",
             "Revenue increased 13%, driven by cloud growth.",
             "Nine Months Ended March 31, 2025 Compared with Nine Months Ended March 31, 2024",
             "Revenue increased 15%, driven by cloud growth."]
    got = rag.paragraph_scopes(paras)
    assert got[1] == (set(), {"quarter"}) and got[3] == (set(), {"ytd"})


def _qy():
    """A 10-Q with a quarter heading and a nine-month heading, each over an identical paragraph."""
    return pd.DataFrame([("q", "MSFT", "10-Q", pd.Timestamp("2025-03-31"), "mdna", i, t) for i, t in enumerate([
        "Nine Months Ended March 31, 2025 Compared with Nine Months Ended March 31, 2024",
        "Gross margin percentage decreased, driven by the impact of scaling AI infrastructure.",
        "Operating expenses rose on headcount.", "Other items were small.",
        "Three Months Ended March 31, 2025 Compared with Three Months Ended March 31, 2024",
        "Gross margin percentage decreased, driven by the impact of scaling AI infrastructure.",
        "Operating expenses rose on headcount.", "Other items were small."])],
        columns=["accession_no", "ticker", "form", "report_date", "section", "para_idx", "text"])


def test_quarter_question_prefers_quarter_passages():
    chunks = rag.build_chunks(_qy())
    hits = rag.Retriever(chunks, anchor=ANCHOR).search("What happened to gross margin in Q3 fiscal 2025?", top_k=1)
    assert dict(hits[0][0].scope) == {"quarter": "inherited"}       # carried from "Three Months Ended"
    hits = rag.Retriever(chunks, anchor=ANCHOR).search(
        "What happened to gross margin in the nine months ended March 31, 2025?", top_k=1)
    assert "ytd" in dict(hits[0][0].scope) and "quarter" not in dict(hits[0][0].scope)


def test_question_scope():
    assert rag.question_scope("margins in Q3 fiscal 2025") == {"quarter"}
    assert rag.question_scope("margins in the six months ended March 31, 2025") == {"ytd"}
    assert rag.question_scope("margins in fiscal 2025") == {"annual"}
    assert rag.question_scope("What are their main risks?") == set()
