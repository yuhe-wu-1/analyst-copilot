"""Checks that generated test questions must pass."""
import re

import pandas as pd

from copilot.analysis.rag import Chunk
from scripts import gen_questions as G


def _ch(cid, d, text, form="10-K", section="mdna"):
    return Chunk(cid, "MSFT", form, pd.Timestamp(d), section, text, cid)


TEXT = ("Commercial paper borrowings were used to fund short-term working capital needs during the period, "
        "with amounts discussed below and compared with prior periods in detail.")
CHUNKS = [_ch("k24", "2024-06-30", TEXT), _ch("k25", "2025-06-30", TEXT)]


def _check(item, chunk=CHUNKS[1], label=""):
    return G.check(item, chunk, label, CHUNKS)


def test_good_question_passes_and_gets_a_pattern():
    q, why = _check({"question": "Do they use CP?", "evidence": "Commercial paper borrowings were used to"})
    assert why == "" and q["kind"].startswith("gen current")
    assert re.search(q["answer"], TEXT, re.I)


def test_invented_answer_phrase_is_dropped():
    assert _check({"question": "Do they use CP?", "evidence": "commercial paper was not used"})[1] == \
        "answer phrase not in the passage"


def test_short_answer_phrase_is_dropped():
    assert _check({"question": "Do they use CP?", "evidence": "commercial paper"})[1] == "answer phrase too short"


def test_skip_is_respected():
    assert _check({"question": "x", "evidence": "y", "skip": True})[1] == "skipped by the model"


def test_current_question_must_not_name_a_time():
    assert _check({"question": "Did they use CP in 2023?", "evidence": "Commercial paper borrowings were used to"})[1] == \
        "current question names a time"


def test_period_question_must_select_its_filing():
    ok, why = _check({"question": "Did they use CP in fiscal 2024?", "evidence": "Commercial paper borrowings were used to"},
                     CHUNKS[0], "fiscal 2024")
    assert why == "" and ok["kind"].startswith("gen period")
    assert _check({"question": "Did they use CP in fiscal 2023?", "evidence": "Commercial paper borrowings were used to"},
                  CHUNKS[0], "fiscal 2024")[1] == "period not read as intended"


def test_boilerplate_counts_distinct_paragraphs_not_quarterly_repeats():
    """The same paragraph every quarter, numbers changed, is NOT boilerplate."""
    repeats = [_ch(f"q{i}", f"202{i}-03-31", f"Revenue grew {i}% as Commercial paper borrowings were used to fund needs.")
               for i in range(1, 9)]
    paras = G.distinct_paragraphs(c.text for c in repeats)
    assert len(paras) == 1
    item = {"question": "Do they use CP?", "evidence": "Commercial paper borrowings were used to"}
    assert G.check(item, repeats[-1], "", repeats, paras)[1] == ""
    varied = [_ch(f"r{i}", "2025-03-31", f"{w} could materially adversely affect our business and results.")
              for i, w in enumerate(["Hackers", "Taxes", "Rivals", "Chips", "Rules", "Staff", "Weather"])]
    item = {"question": "What risks?", "evidence": "could materially adversely affect our business"}
    assert G.check(item, varied[0], "", varied)[1] == "answer phrase is boilerplate"


def test_overlap_tags_echo_vs_shorthand():
    assert G.overlap("What's driving capex?", "Additions to property and equipment rose.") == 0.0
    assert G.overlap("commercial paper borrowings", TEXT) == 1.0


def test_parse_reply_handles_code_fences_and_junk():
    assert G.parse_reply('```json\n[{"id": 1, "question": "q"}]\n```') == [{"id": 1, "question": "q"}]
    assert G.parse_reply("sorry, no") == []


def test_spread_takes_sections_in_turn():
    import random
    pool = [_ch(f"m{i}", "2025-06-30", "x", section="mdna") for i in range(10)] + \
           [_ch(f"r{i}", "2025-06-30", "x", section="risk_factors") for i in range(2)]
    got = G._spread(pool, 4, random.Random(0))
    assert sorted(c.section for c in got) == ["mdna", "mdna", "risk_factors", "risk_factors"]


def test_testbed_tiers_and_coverage_rule():
    from datetime import date
    from scripts import rag_testbed as T
    core = [t for v in T.load("core").values() for t in v]
    full = [t for v in T.load("full").values() for t in v]
    assert len(core) == 22 and len(full) == 47 and set(core) < set(full)
    assert {"AAPL", "MSFT", "JPM", "WMT", "NVDA", "JNJ", "INTC"} <= set(core)
    assert T.load("core", only=["bank"]) == {"Banks and payments": ["JPM", "BAC", "V"]}
    assert T.covers(date(2022, 3, 31), date(2022, 1, 1)) and not T.covers(date(2024, 3, 31), date(2022, 1, 1))
    assert not T.covers(None, date(2022, 1, 1))
