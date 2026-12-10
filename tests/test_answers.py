"""Understanding questions, change evidence, and the new answer checks."""
import json

import pandas as pd
import pytest

from copilot.analysis import change_evidence as CE, qa
from copilot.analysis.agent_tools import Context, search_changes
from copilot.analysis.facts import FactSheet, fmt_pct, fmt_pp
from copilot.analysis.query import understand
from copilot.analysis.rag import Chunk
from copilot.analysis.verify import check_claim_counts, check_direction, check_uncited, verify
from copilot.store import db

ANCHOR = pd.Timestamp("2025-11-15")


# ---- understanding --------------------------------------------------------------------------------

@pytest.mark.parametrize("q, kind, comparison", [
    ("What do they say about AI risk?", "lookup", "none"),
    ("What was gross margin in Q3 fiscal 2025?", "metric", "none"),
    ("How did gross margin move since fiscal 2023?", "metric_change", "trend"),
    ("How did gross margin change from Q1 to Q3 fiscal 2025?", "metric_change", "start_end"),
    ("How has revenue grown year-over-year?", "metric_change", "yoy"),
    ("How has the AI risk disclosure changed since fiscal 2023?", "disclosure_change", "trend"),
])
def test_understand(q, kind, comparison):
    u = understand(q, ["MSFT"])
    assert (u.kind, u.comparison) == (kind, comparison)


def test_understand_describes_itself():
    u = understand("How did gross margin change from Q1 to Q3 fiscal 2025?", ["msft"])
    assert u.describe() == ("I understood: MSFT · metric: gross margin · period: Q1-Q3 fiscal 2025 · "
                            "start versus end")
    assert understand("How has gross margin changed?").problem          # the span rule


def test_metrics_in_prefers_specific_phrases():
    assert CE.metrics_in("operating margin and operating income") == ["operating_margin", "operating_income"]
    assert CE.metrics_in("What is their capex?") == ["capex"]


# ---- change evidence, on a small database ---------------------------------------------------------

def _db(tmp_path):
    con = db.connect(tmp_path / "t.duckdb")
    for a, f, d in [("k24", "10-K", "2024-06-30"), ("k25", "10-K", "2025-06-30"),
                    ("q1", "10-Q", "2024-09-30"), ("q2", "10-Q", "2024-12-31"), ("q3", "10-Q", "2025-03-31")]:
        con.execute("INSERT INTO filings (accession_no, ticker, form, report_date, accepted_at_utc) VALUES (?,?,?,?,?)",
                    [a, "MSFT", f, d, pd.Timestamp(d) + pd.Timedelta(days=30)])
    for (a, qe), v in zip([("q1", "2024-09-30"), ("q2", "2024-12-31"), ("q3", "2025-03-31")], [0.694, 0.687, 0.689]):
        con.execute("INSERT INTO fundamentals VALUES (?,?,?,?,?,?)",
                    ["MSFT", a, pd.Timestamp(qe) + pd.Timedelta(days=30), qe, "gross_margin", v])
    con.executemany("INSERT INTO filing_changes (change_id, accession_no, prior_accession_no, section, change_type, "
                    "similarity, text_before, text_after, llm_eligible, counterpart) VALUES (?,?,?,?,?,?,?,?,?,?)", [
        ("c1", "k25", "k24", "risk_factors", "added", 0, "", "Our AI offerings face new regulatory scrutiny in the EU.", True, ""),
        ("c2", "k25", "k24", "risk_factors", "modified", 0.6, "We face cybersecurity threats.",
         "We face growing cybersecurity threats, including AI-enabled attacks.", True, ""),
        ("c3", "k25", "k24", "mdna", "numbers_only", 1, "Revenue was $245 billion.", "Revenue was $281 billion.", False, ""),
    ])
    return con


def _window():
    return [Chunk(d, "MSFT", "10-Q", pd.Timestamp(d), "mdna", "x", d) for d in ("2024-09-30", "2024-12-31", "2025-03-31")]


def test_metric_values_and_calculated_changes(tmp_path):
    sheet = FactSheet("t", "t")
    CE.add_metric_changes(sheet, _db(tmp_path), ["MSFT"], "How did gross margin change?", _window(), ANCHOR)
    shown = {f.label: f.display for f in sheet.facts}
    assert shown["MSFT gross_margin, quarter ended 2024-09-30"] == "69.4%"
    assert shown["MSFT gross_margin change from quarter ended 2024-09-30 to quarter ended 2024-12-31 (calculated)"] \
        == fmt_pp(0.687 - 0.694)
    assert any("to quarter ended 2025-03-31 (calculated)" in k and "2024-09-30" in k for k in shown)   # first to last


def test_metric_values_respect_as_of(tmp_path):
    sheet = FactSheet("t", "t")
    CE.add_metric_changes(sheet, _db(tmp_path), ["MSFT"], "gross margin", _window(), pd.Timestamp("2025-02-15"),
                          changes=False)
    assert [f.label[-10:] for f in sheet.facts] == ["2024-09-30", "2024-12-31"]     # Q3 not yet public


def test_change_records_found_without_labels(tmp_path):
    found = CE.search_change_records(_db(tmp_path), ["MSFT"], "How has the AI risk disclosure changed?",
                                     "2025-06-30", "2025-06-30", ANCHOR)
    assert [c["change_id"] for c in found][:2] == ["c1", "c2"] and "c3" not in [c["change_id"] for c in found]
    label, text = CE.describe_change(found[1])
    assert label == "MSFT 10-K period ending 2025-06-30 vs 2024-06-30, risk_factors, REWORDED"
    assert text.startswith('before: "We face cybersecurity threats." after: "We face growing')


def test_agent_search_changes_tool(tmp_path):
    con = _db(tmp_path)
    con.execute("INSERT INTO sections VALUES ('k25', 'risk_factors', 0, 'Risk text.')")
    con.execute("INSERT INTO financials VALUES ('MSFT', 'revenue', 'FY', '2024-07-01', '2025-06-30', 1.0, "
                "'2025-07-30', 'k25', 'Revenues', false)")
    out = search_changes(Context(con, ANCHOR.tz_localize("America/New_York")), "AI risk in fiscal 2025", ["MSFT"])
    assert "[C1] MSFT 10-K period ending 2025-06-30 vs 2024-06-30, risk_factors, ADDED" in out


# ---- the new checks ---------------------------------------------------------------------------------

def _sheet():
    s = FactSheet("t", "t")
    s.add_passage("MSFT 10-Q", "Gross margin percentage decreased to 68.7%, driven by AI infrastructure.", "f")
    s.add("changes", "MSFT gross_margin change from A to B (calculated)", -0.007, fmt_pp, "calc")
    s.add_passage("MSFT 10-K", "Revenue grew for three consecutive years.", "f")
    return s


def test_direction_check():
    s = _sheet()
    assert check_direction("Gross margin rose to 68.7% [R1].", ["R1"], s)
    assert check_direction("Gross margin fell to 68.7% [R1].", ["R1"], s) is None
    assert "F1 is a decrease" in check_direction("Margin improved by 0.7 percentage points [F1].", ["F1"], s)


def test_claimed_counts_and_years():
    s = _sheet()
    assert check_claim_counts("Revenue grew for 3 consecutive years [R2].", ["R2"], s) is None    # "three"
    assert check_claim_counts("Revenue grew for 5 consecutive years [R2].", ["R2"], s)
    assert check_claim_counts("Margins are the lowest since 2019 [R1].", ["R1"], s)


def test_uncited_sentences_are_flagged_unless_saying_sources_are_silent():
    assert check_uncited("Management sounded confident about demand for its cloud products overall.", [], None)
    assert check_uncited("The excerpts do not say what drove the decline in the quarter.", [], None) is None
    assert check_uncited("Key points:", [], None) is None


def test_extra_checks_flag_but_keep():
    text, rep = verify("Gross margin rose to 68.7% [R1].", _sheet(), (check_direction,))
    assert "⚠" in text and rep.flagged and not rep.removed


# ---- retry and faithfulness -------------------------------------------------------------------------

class Writer:
    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def call_text(self, system, prompt):
        self.prompts.append(prompt)
        return self.replies.pop(0)


def _chunks():
    return [Chunk("a", "MSFT", "10-K", pd.Timestamp("2025-06-30"), "mdna",
                  "Capital expenditures were $64.6 billion, driven by datacenter capacity for AI.", "a")]


def test_one_retry_fixes_removed_sentences():
    w = Writer("Capex was $99 billion [R1].", "Capex was $64.6 billion [R1].")
    ans = qa.answer_from_chunks(_chunks(), "How much was capex in fiscal 2025?", w, anchor=ANCHOR)
    assert len(w.prompts) == 2 and "REMOVED:" in w.prompts[1] and "$99 billion" in w.prompts[1]
    assert "Capex was $64.6 billion [R1]." in ans.text and "Removed by the verifier" not in ans.text


def test_no_retry_when_nothing_removed():
    w = Writer("Capex was $64.6 billion [R1].")
    qa.answer_from_chunks(_chunks(), "How much was capex in fiscal 2025?", w, anchor=ANCHOR)
    assert len(w.prompts) == 1


def test_faithfulness_flags_unsupported_sentences():
    checker = Writer(json.dumps([{"n": 1, "verdict": "unsupported", "reason": "says rose, source says capacity"}]))
    ans = qa.answer_from_chunks(_chunks(), "How much was capex in fiscal 2025?",
                                Writer("Capex was $64.6 billion, mostly for gaming [R1]."), anchor=ANCHOR,
                                faithfulness_llm=checker)
    assert "faithfulness check" in ans.text and "⚠" in ans.text


def test_span_rule_in_answers():
    ans = qa.answer_from_chunks(_chunks(), "How has capex changed?", Writer(), anchor=ANCHOR)
    assert ans.text.startswith("**This asks how something changed") and ans.chunks_retrieved == 0
