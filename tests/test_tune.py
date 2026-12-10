"""Tunable retrieval settings and the tuning script's statistics."""
import pandas as pd

from copilot.analysis import rag
from copilot.analysis.rag import Chunk
from scripts.rag_tune import paired, sign_test

ENDS = ["2024-06-30", "2024-09-30", "2024-12-31", "2025-03-31", "2025-06-30", "2025-09-30"]
TEXTS = ["Gross margin decreased due to cloud infrastructure costs.",
         "Gross margin in the Productivity segment improved on pricing.",
         "Gross margin was affected by depreciation of new datacenters.",
         "Gross margin guidance assumes continued AI capacity investment."]


def _chunks():
    return [Chunk(f"{d}:{i}", "MSFT", "10-K" if d.endswith("06-30") else "10-Q", pd.Timestamp(d), "mdna", t, d)
            for d in ENDS for i, t in enumerate(TEXTS)]


def test_defaults_are_the_current_settings():
    r = rag.Retriever(_chunks())
    assert (r.bm25.k1, r.bm25.b, r.synonym_weight, r.spread_share, r.fill_short_windows) == (1.5, 0.75, 0.5, 4, False)
    assert (r.synonym_mode, r.spread_mode, r.reranker) == ("phrase", "points", None)


def test_time_points_fill_short_windows_and_keep_time_order():
    """The new default: 2 periods share the 8 slots equally, and passages come back in time order."""
    hits = rag.Retriever(_chunks(), anchor=pd.Timestamp("2025-11-15")).search(
        "How has gross margin changed over the past 6 months?")
    ends = [c.accession_no for c, _ in hits]
    assert len(hits) == 8 and ends == sorted(ends) and set(ends) == {"2025-06-30", "2025-09-30"}


def test_time_points_always_include_first_and_last_period():
    """12 periods, 8 slots: the start of the span isn't crowded out by later filings."""
    ends = pd.date_range("2022-09-30", periods=12, freq="QE")
    chunks = [Chunk(f"{d:%Y-%m}:0", "MSFT", "10-Q", d, "mdna", "Gross margin changed due to cloud mix.", f"{d:%Y-%m}")
              for d in ends]
    hits = rag.Retriever(chunks, anchor=pd.Timestamp("2025-11-15")).search("How has gross margin changed since 2022?")
    got = [c.accession_no for c, _ in hits]
    assert len(got) == 8 and got[0] == "2022-09" and got[-1] == "2025-06"


def test_short_change_window_leaves_slots_empty_unless_filled():
    """Bug found while explaining: 2 filings x 2 per filing = 4 passages, with 8 slots and more
    relevant paragraphs available. fill_short_windows lets each filing take an equal share."""
    q = "How has gross margin changed over the past 6 months?"
    anchor = pd.Timestamp("2025-11-15")
    old = dict(spread_mode="per_filing")                 # the older per-filing limit
    assert len(rag.Retriever(_chunks(), anchor=anchor, **old).search(q)) == 4
    hits = rag.Retriever(_chunks(), anchor=anchor, fill_short_windows=True, **old).search(q)
    assert len(hits) == 8 and {c.accession_no for c, _ in hits} == {"2025-06-30", "2025-09-30"}


def test_fill_does_not_change_long_windows():
    q = "How has gross margin changed?"           # all 6 filings: the limit of 2 already fills 8
    a = rag.Retriever(_chunks(), anchor=pd.Timestamp("2025-11-15")).search(q)
    b = rag.Retriever(_chunks(), anchor=pd.Timestamp("2025-11-15"), fill_short_windows=True).search(q)
    assert [c.id for c, _ in a] == [c.id for c, _ in b]


def test_spread_share_sets_the_per_filing_limit():
    q = "How has gross margin changed over the last few quarters?"
    hits = rag.Retriever(_chunks(), anchor=pd.Timestamp("2025-11-15"), spread_share=8, spread_mode="per_filing").search(q)
    assert max(pd.Series([c.accession_no for c, _ in hits]).value_counts()) == 1


def test_synonym_weight_is_used():
    assert rag.expand_query("capex", synonym_weight=0.25)["capital"] == 0.25
    assert rag.expand_query("capex")["capital"] == 0.5


def test_sign_test():
    assert sign_test(0, 0) == 1.0
    assert sign_test(5, 5) == 1.0
    assert round(sign_test(8, 2), 3) == 0.109      # 8 wins vs 2 losses is NOT clearly better
    assert sign_test(10, 0) < 0.01


def test_paired_counts_wins_losses_ties():
    a = pd.DataFrame({"rr": [1.0, 0.5, 0.0, 0.25]})
    b = pd.DataFrame({"rr": [0.5, 0.5, 1.0, 0.25]})
    assert paired(a, b) == (1, 1, 2)
