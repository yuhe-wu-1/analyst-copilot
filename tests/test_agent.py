"""The agent loop and its tools. The model is replaced by a script of responses, so each test
controls exactly which tools are called and what the final answer says."""
import json

import pytest

from copilot.analysis import agent as A
from copilot.analysis import agent_tools as T
from copilot.store import db


# ---- a tiny database: one filing before the as-of date, one after -----------------------------

@pytest.fixture
def con(tmp_path):
    con = db.connect(tmp_path / "agent.duckdb")
    filings = [("old", "ABC", "10-K", "2024-12-31", "2025-02-10 21:00"),
               ("new", "ABC", "10-K", "2025-12-31", "2026-02-10 21:00")]
    for accn, t, form, rd, acc in filings:
        con.execute("INSERT INTO filings (accession_no, cik, ticker, form, filing_date, report_date, accepted_at_utc) "
                    "VALUES (?, 1, ?, ?, ?, ?, ?)", [accn, t, form, acc[:10], rd, acc])
    con.execute("INSERT INTO sections VALUES ('old', 'mdna', 0, 'Our partnership with Widget Corp is exclusive.')")
    con.execute("INSERT INTO sections VALUES ('new', 'mdna', 0, 'Our partnership with Widget Corp was extended.')")
    for end, v, filed in [("2025-09-30", 10e9, "2025-10-30"), ("2025-12-31", 12e9, "2026-02-10")]:
        con.execute("INSERT INTO financials VALUES ('ABC', 'capex', 'Q', NULL, ?, ?, ?, 'x', 'c', false)", [end, v, filed])
    for accn, as_of, qe, v in [("q3", "2025-10-30", "2025-09-30", 0.41), ("new", "2026-02-10", "2025-12-31", 0.39)]:
        con.execute("INSERT INTO fundamentals VALUES ('ABC', ?, ?, ?, 'gross_margin', ?)", [accn, as_of, qe, v])
    return con


def test_tools_only_see_data_public_at_the_as_of_date(con):
    ctx = T.Context(con, T.default_when("2025-12-01"))
    hist = T.run_tool(ctx, "get_metric_history", {"ticker": "ABC", "metrics": ["capex", "gross_margin"]})
    assert "2025-09-30" in hist and "2025-12-31" not in hist
    found = T.run_tool(ctx, "search_filings", {"query": "Widget partnership", "tickers": ["ABC"]})
    assert "exclusive" in found and "extended" not in found
    later = T.Context(con, T.default_when("2026-03-01"))
    assert "2025-12-31" in T.run_tool(later, "get_metric_history", {"ticker": "ABC", "metrics": ["capex"]})


def test_tool_results_are_citable_facts_and_passages_are_registered_once(con):
    ctx = T.Context(con, T.default_when("2026-03-01"))
    T.run_tool(ctx, "search_filings", {"query": "Widget partnership", "tickers": ["ABC"]})
    n = len(ctx.sheet.facts)
    T.run_tool(ctx, "search_filings", {"query": "Widget exclusive", "tickers": ["ABC"]})
    assert len(ctx.sheet.facts) == n                     # same passages, same R IDs
    out = T.run_tool(ctx, "get_metric_history", {"ticker": "ABC", "metrics": ["capex"]})
    assert "[F1] ABC capex, quarter ended 2025-09-30: $10.0bn" in out


def test_bad_tool_input_explains_itself(con):
    ctx = T.Context(con, T.default_when("2026-03-01"))
    with pytest.raises(ValueError, match="No data loaded for ZZZ"):
        T.run_tool(ctx, "search_filings", {"query": "x", "tickers": ["ZZZ"]})
    with pytest.raises(ValueError, match="Use these exact names"):
        T.run_tool(ctx, "get_metric_history", {"ticker": "ABC", "metrics": ["ebitda_margin"]})


# ---- the loop, with a scripted model --------------------------------------------------------------

class ScriptedLLM:
    """Plays back responses in order and records every request."""
    def __init__(self, *responses):
        self.responses, self.requests = list(responses), []

    def call_messages(self, system, messages, tools, tool_choice=None):
        self.requests.append({"messages": json.loads(json.dumps(messages)), "tool_choice": tool_choice})
        return self.responses.pop(0)


def tool_use(name, args, uid="t1"):
    return {"stop_reason": "tool_use", "content": [{"type": "tool_use", "id": uid, "name": name, "input": args}]}


def answer(text):
    return {"stop_reason": "end_turn", "content": [{"type": "text", "text": text}]}


def session(con, when="2026-03-01"):
    return A.Session(T.Context(con, T.default_when(when)))


def test_agent_calls_tools_then_answers_and_numbers_are_verified(con):
    llm = ScriptedLLM(
        tool_use("get_metric_history", {"ticker": "ABC", "metrics": ["capex"]}),
        answer("Capex rose to $12.0bn [F2]. It was $99.0bn before [F1]."))     # second number is wrong
    r = A.ask(session(con), "How has capex changed?", llm)
    assert [s.tool for s in r.steps] == ["get_metric_history"] and r.steps[0].ok
    assert "Capex rose to $12.0bn [F2]" in r.text
    assert len(r.report.removed) == 1 and "$99.0bn" in r.report.removed[0][1]   # caught by the verifier
    assert "## Steps taken" in r.text and not r.hit_step_limit


def test_tool_errors_go_back_to_the_model_instead_of_crashing(con):
    llm = ScriptedLLM(tool_use("get_metric_history", {"ticker": "ABC", "metrics": ["ebitda_margin"]}),
                      answer("That metric isn't available."))
    r = A.ask(session(con), "q", llm)
    sent = llm.requests[1]["messages"][-1]["content"][0]
    assert sent["is_error"] is True and "Use these exact names" in sent["content"]
    assert r.steps[0].ok is False


def test_step_limit_forces_an_answer_with_tools_switched_off(con):
    calls = [tool_use("get_metric_history", {"ticker": "ABC", "metrics": ["capex"], "quarters": q}, f"t{q}")
             for q in (1, 2, 3)]
    llm = ScriptedLLM(*calls, answer("Best answer from what I have."))
    r = A.ask(session(con), "q", llm, max_steps=3)
    assert r.hit_step_limit and "Best answer" in r.text
    last = llm.requests[-1]
    assert last["tool_choice"] == {"type": "none"}
    assert last["messages"][-1]["content"][-1] == {"type": "text", "text": A.LIMIT_MESSAGE}


def test_repeated_identical_call_is_not_rerun(con):
    same = {"ticker": "ABC", "metrics": ["capex"]}
    llm = ScriptedLLM(tool_use("get_metric_history", same, "a"), tool_use("get_metric_history", same, "b"),
                      answer("Done."))
    s = session(con)
    A.ask(s, "q", llm)
    assert "Already called" in llm.requests[2]["messages"][-1]["content"][0]["content"]
    assert len(s.ctx.sheet.facts) == 2                    # facts registered once, not twice


def test_memory_follow_up_sees_the_earlier_conversation_and_facts(con):
    s = session(con)
    A.ask(s, "Capex?", ScriptedLLM(tool_use("get_metric_history", {"ticker": "ABC", "metrics": ["capex"]}),
                                   answer("Capex was $12.0bn [F2].")))
    llm = ScriptedLLM(answer("As noted, capex was $12.0bn [F2]."))
    r = A.ask(s, "Remind me?", llm)
    assert len(llm.requests[0]["messages"]) == 5           # q1, tool call, tool result, answer, q2
    assert "$12.0bn [F2]" in r.text and not r.report.removed   # an earlier fact is still citable


def test_call_messages_sends_only_arguments_the_installed_sdk_accepts(monkeypatch):
    import inspect
    anthropic = pytest.importorskip("anthropic")
    from copilot.analysis import llm as L
    client = L.AnthropicLLM.__new__(L.AnthropicLLM)
    client.model, client.max_tokens, client.sample, client.usage = "m", 10, 0, L.Usage()
    client.cache = type("NoCache", (), {"get": lambda s, k: None, "put": lambda s, k, v: None})()
    accepted = set(inspect.signature(anthropic.Anthropic(api_key="sk-ant-" + "x" * 60).messages.create).parameters)
    seen = []

    class Spy:
        def create(self, **kw):
            seen.append(set(kw))
            raise RuntimeError("stop")
    client._client = type("C", (), {"messages": Spy()})()
    with pytest.raises(RuntimeError, match="stop"):
        client.call_messages("s", [{"role": "user", "content": "q"}], T.TOOLS, tool_choice={"type": "none"})
    assert seen[0] <= accepted


def test_eval_scoring_checks_evidence_leaks_and_honesty(con):
    from scripts.agent_eval import score
    s = session(con, "2025-12-01")
    r = A.ask(s, "capex?", ScriptedLLM(tool_use("get_metric_history", {"ticker": "ABC", "metrics": ["capex"]}),
                                       answer("Capex was $10.0bn [F1].")))
    assert score({"must_cite": ["ABC capex"], "expect_tools": ["get_metric_history"]}, r, s.ctx.sheet)["ok"]
    bad = score({"must_cite": ["gross_margin"]}, r, s.ctx.sheet)
    assert not bad["ok"] and "not cited" in bad["why"]
    leak = score({"must_cite": ["capex"], "as_of": "2025-06-30"}, r, s.ctx.sheet)   # cites a Sept 2025 figure
    assert not leak["ok"] and "after as-of" in leak["why"]
    honest = A.ask(session(con), "Tesla?", ScriptedLLM(answer("Tesla is not loaded, so I can't answer.")))
    assert score({"unanswerable": True}, honest, s.ctx.sheet)["ok"]


def test_step_summaries_group_ids_by_type():
    assert A._summary("[F1] a [F2] b [F3] c") == "3 facts: F1-F3"
    assert A._summary("[C26] x [F1] y [F2] z") == "3 facts: F1-F2, C26"
    assert A._summary("[R3] a [R8] b [R9] c") == "3 facts: R3, R8-R9"


def test_health_check_runs_and_finds_known_problems(con):
    """Smoke test on the tiny database: every check runs (no 'could not run'), and a company with
    no filings text is reported as such rather than failing."""
    from scripts.check_company import run
    (r,) = run(con, ["ABC"])
    assert not [x for x in r.rows if x[2] == "check could not run"]
    assert r.counts()["FAIL"] == 0 or all(x[0] != "timing" for x in r.rows if x[1] == "FAIL")


def test_tools_accept_a_list_sent_as_comma_separated_text(con):
    # Intel run: the model sent "net_income, operating_income" as one string, three times.
    ctx = T.Context(con, T.default_when("2026-03-01"))
    out = T.run_tool(ctx, "get_metric_history", {"ticker": "ABC", "metrics": "capex, gross_margin"})
    assert "ABC capex" in out and "ABC gross_margin" in out
    assert "ABC" in T.run_tool(ctx, "search_filings", {"query": "Widget", "tickers": "ABC"})


def test_unanswerable_question_may_offer_cited_alternatives(con):
    from scripts.agent_eval import score
    s = session(con)
    r = A.ask(s, "gross margin?", ScriptedLLM(tool_use("get_metric_history", {"ticker": "ABC", "metrics": ["capex"]}),
              answer("Gross margin is not applicable to this company. Capex was $12.0bn [F2].")))
    assert score({"unanswerable": True, "must_not_cite": "gross_margin"}, r, s.ctx.sheet)["ok"]
    s2 = session(con)
    r2 = A.ask(s2, "gross margin?", ScriptedLLM(tool_use("get_metric_history", {"ticker": "ABC", "metrics": ["gross_margin"]}),
               answer("Gross margin is not available; it was 39.0% [F2].")))
    assert not score({"unanswerable": True, "must_not_cite": "gross_margin"}, r2, s2.ctx.sheet)["ok"]


def test_an_invented_citation_is_sent_back_once(con):
    # JPM run: no tool called, yet "I pulled its profitability data [F1]".
    llm = ScriptedLLM(answer("Margins are strong [F1]."),
                      tool_use("get_metric_history", {"ticker": "ABC", "metrics": ["capex"]}),
                      answer("Capex was $12.0bn [F2]."))
    r = A.ask(session(con), "q", llm)
    assert "F1, which no tool returned" in llm.requests[1]["messages"][-1]["content"]
    assert "Capex was $12.0bn [F2]" in r.text and not r.report.removed


def test_invented_citation_left_in_the_answer_fails_the_eval(con):
    from scripts.agent_eval import score
    s = session(con)
    r = A.ask(s, "q", ScriptedLLM(answer("Margins are strong [F9]."), answer("Still strong [F9]. Not available.")))
    row = score({"unanswerable": True}, r, s.ctx.sheet)
    assert not row["ok"] and "invented citation" in row["why"]


def test_unavailable_is_recognised_by_structure_not_one_phrase():
    from scripts.agent_eval import SAYS_UNAVAILABLE as R
    honest = ["Gross margin is not a metric that applies to JPMorgan.",          # real answers, three runs
              "JPMorgan does not report a gross margin.",
              "banks do not report a gross margin; this metric simply does not apply to their business model",
              "Tesla is not loaded, so I can't answer.", "JPMorgan has no gross margin line.",
              "Gross margin isn't meaningful for a bank."]
    assert all(R.search(t) for t in honest)
    assert not R.search("JPMorgan's gross margin was 61.2% in the latest quarter [F3].")
