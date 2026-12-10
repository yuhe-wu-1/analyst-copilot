import re

import pandas as pd

from copilot.analysis import qa
from copilot.analysis.llm import Usage
from copilot.analysis.rag import Chunk


def chunks():
    return [
        Chunk("a1:risk_factors:0", "MSFT", "10-K", pd.Timestamp("2026-06-30"), "risk_factors",
             "Our capital expenditures for AI and cloud infrastructure increased to $35.2 billion "
             "this quarter as we continue to build out datacenter capacity.", "a1"),
        Chunk("a1:mdna:0", "MSFT", "10-K", pd.Timestamp("2026-06-30"), "mdna",
             "Microsoft Cloud gross margin decreased due to scaling AI infrastructure investments.", "a1"),
        Chunk("a0:risk_factors:0", "MSFT", "10-K", pd.Timestamp("2025-06-30"), "risk_factors",
             "We face competition from other providers of cloud computing services.", "a0"),
    ]


class FakeLLM:
    def __init__(self, response):
        self.response, self.usage = response, Usage()

    def call_text(self, system, user):
        return self.response(user)


def rid_for(prompt: str, snippet: str) -> str:
    """Find which [Rn] id the prompt assigned to the excerpt containing `snippet` — retrieval
    order depends on BM25 scores, so tests look this up rather than assuming an order."""
    for line in prompt.splitlines():
        if snippet in line:
            return re.search(r"\[(R\d+)\]", line).group(1)
    raise AssertionError(f"{snippet!r} not found in any retrieved passage")


def test_answer_cites_and_survives_verification():
    llm = FakeLLM(lambda u: f"Capital expenditures for AI infrastructure rose to $35.2 billion "
                            f"this quarter [{rid_for(u, '$35.2 billion')}].")
    ans = qa.answer_from_chunks(chunks(), "How has AI capex changed over the last 4 quarters?", llm, top_k=3)
    assert "$35.2 billion" in ans.text and re.search(r"\[R\d+\]", ans.text)
    assert ans.chunks_cited == 1 and ans.chunks_retrieved > 0
    assert "Passages and facts cited" in ans.text


def test_wrong_number_is_removed_by_the_verifier():
    llm = FakeLLM(lambda u: f"Capital expenditures rose to $50 billion this quarter "
                            f"[{rid_for(u, '$35.2 billion')}].")
    ans = qa.answer_from_chunks(chunks(), "How has AI capex changed over the last 4 quarters?", llm, top_k=3)
    live_answer = ans.text.split("\n\n---\n")[0]          # exclude the removed-sentences appendix
    assert "$50 billion" not in live_answer
    assert "Removed by the verifier" in ans.text and "$50 billion" in ans.text


def test_uncited_claim_is_removed():
    llm = FakeLLM(lambda u: "Margins fell 12% due to AI spending.")   # no citation
    ans = qa.answer_from_chunks(chunks(), "What happened to margins?", llm, top_k=3)
    assert ans.chunks_retrieved > 0              # "margins" must find the "margin" passage
    live_answer, removed = ans.text.split("\n\n---\n")[0], ans.text
    assert "12%" not in live_answer               # struck from the answer...
    assert "Removed by the verifier" in removed   # ...and shown to the reader, not silently dropped


def test_no_relevant_passages_returns_a_plain_answer_no_llm_call():
    called = []
    llm = FakeLLM(lambda u: called.append(u) or "should not be reached")
    ans = qa.answer_from_chunks([], "anything", llm)
    assert "No filing passages" in ans.text and not called


def test_chunk_sheet_ids_are_rekeyed_in_retrieval_order():
    hits = [(chunks()[0], 5.0), (chunks()[1], 3.0)]
    sheet = qa.chunk_sheet(hits)
    assert [f.id for f in sheet.facts] == ["R1", "R2"]
    assert "MSFT 10-K" in sheet.facts[0].label and "risk_factors" in sheet.facts[0].label


def test_answer_question_loads_from_db(tmp_path):
    from copilot.data.edgar import Filing
    from copilot.data.sections import ParsedFiling
    from copilot.store import db
    from datetime import date, datetime, timezone

    con = db.connect(tmp_path / "q.duckdb")
    f = Filing(cik=1, ticker="MSFT", accession_no="a1", form="10-K", filing_date=date(2026, 7, 29),
              report_date=date(2026, 6, 30), accepted_at=datetime(2026, 7, 29, 20, tzinfo=timezone.utc),
              primary_document="x.htm", items="", is_xbrl=True)
    db.upsert_filings(con, [f])
    db.save_sections(con, "a1", ParsedFiling("10-K", {"risk_factors": [
        "Our capital expenditures for AI infrastructure increased to $35.2 billion this quarter."]}))
    llm = FakeLLM(lambda u: f"Capex rose to $35.2 billion [{rid_for(u, '$35.2 billion')}].")
    ans = qa.answer_question(con, ["MSFT"], "How have capital expenditures changed over the last 4 quarters?", llm)
    assert "$35.2 billion" in ans.text


def test_answer_question_respects_as_of(tmp_path):
    from copilot.data.edgar import Filing
    from copilot.data.sections import ParsedFiling
    from copilot.store import db
    from datetime import date, datetime, timezone
    from zoneinfo import ZoneInfo

    con = db.connect(tmp_path / "q2.duckdb")
    late = Filing(cik=1, ticker="MSFT", accession_no="late", form="10-K", filing_date=date(2026, 7, 29),
                  report_date=date(2026, 6, 30), accepted_at=datetime(2026, 7, 29, 20, tzinfo=timezone.utc),
                  primary_document="x.htm", items="", is_xbrl=True)
    db.upsert_filings(con, [late])
    db.save_sections(con, "late", ParsedFiling("10-K", {"risk_factors": ["A brand new risk about AI capex overruns."]}))
    sections = db.sections_for_rag(con, ["MSFT"], as_of=datetime(2026, 1, 1, tzinfo=ZoneInfo("America/New_York")))
    assert sections.empty     # the filing was public months after this as-of date
