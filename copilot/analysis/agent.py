"""The research agent: the AI decides which tools to call, in what order, until it can answer.

The difference from `ask` (RAG): `ask` always does the same thing, one search then an answer.
Here the model plans. For "Is AI spending hurting Microsoft's margins?" it can pull capex and
margins over time, then search what management said about AI infrastructure costs, then check
the AI-labeled filing changes, and only then write.

Safeguards, each because an agent loop can otherwise go wrong in that way:
  * Step limit (MAX_STEPS). When reached, the model is told to answer with what it has, and
    tools are switched off for that last turn, so the loop always ends.
  * Tool errors are returned to the model as errors (is_error), not raised: a bad ticker or an
    unknown metric becomes a message it can correct, instead of a crash.
  * Repeated identical calls get a short reply pointing at the earlier result, not a re-run,
    so a model stuck in a loop wastes nothing.
  * Every tool result is a citable fact, and the final answer goes through the same verifier as
    briefs: numbers must match a cited fact, unsupported removal claims are flagged.
  * Memory: in a chat, the conversation and the fact sheet carry over, so follow-ups ("and
    Apple?") build on earlier answers and cite earlier facts.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from copilot.analysis import agent_tools as T
from copilot.analysis.verify import appendix, cited_ids, verify

MAX_STEPS = 8

SYSTEM = """You are an equity research analyst with tools for SEC filings, financial data and \
valuation. Today is {as_of}: you only have information public by then. Loaded companies: {tickers}.

How to work:
- Plan briefly, then gather what the question needs. Use several tools when the question has \
several parts: numbers over time (get_metric_history), current facts and valuation \
(get_company_facts), what management said (search_filings), what changed in filings \
(search_changes for a topic; get_filing_changes for the AI-labelled overview).
- The AI-labeled filing changes miss about half of material changes. For a specific topic, \
also search the filings directly.
- Look things up even when you think you know the answer: every fact in the answer must come from \
a tool result in this conversation, and you can only cite IDs a tool returned to you.
- For a question about change, decide the span first (if the user gave none, use the last 8 \
quarters), put it in every search, and state it in the answer.
- Stop when you have enough. Don't fetch data the answer won't use.

Hard rules for the answer:
1. Use only facts returned by the tools. No outside knowledge about the companies or markets.
2. Every sentence that states a fact ends with the ID(s) of the facts it uses, like [F12], [R3], \
[F3, R5] or a range [F25-F32]. Cite the facts each number actually comes from. A number must be copied \
as written in a cited fact, or rounded. A summary sentence that repeats numbers cites them again. Never calculate new \
numbers: no differences, ratios, sums or averages of facts, and no comparisons in words such as \
"doubled", "tripled" or "halved". Give both figures and let the reader compare.
3. A filing change marked POSSIBLE REWRITE comes with a similar paragraph from the other filing; \
if it covers the same topic, describe the change as a rewrite, not as a removal or a new disclosure.
4. If the tools don't answer part of the question, say so plainly.
5. No buy, sell or hold recommendation, no price target, no forecast of your own.
6. Write the final answer only: no thinking aloud or self-corrections ("wait", "actually") in it.
7. Markdown, 150-400 words. End with one line on what you would check next, without figures."""

LIMIT_MESSAGE = ("Step limit reached. Write your answer now, using only the facts already returned, "
                 "and say what you could not check.")
UNKNOWN_CITE_MESSAGE = ("Your answer cites {ids}, which no tool returned. Never cite an ID you did not receive. "
                        "Call the tools for any facts you need, then answer citing only IDs from tool results.")


@dataclass
class Step:
    tool: str
    args: dict
    ok: bool
    summary: str


@dataclass
class AgentResult:
    text: str
    steps: list[Step]
    report: object
    hit_step_limit: bool
    cited: list[str]


@dataclass
class Session:
    """One conversation. Keep it across questions for memory; start a new one to forget."""
    ctx: T.Context
    messages: list[dict] = field(default_factory=list)
    _seen_calls: dict = field(default_factory=dict)

    def system(self) -> str:
        return SYSTEM.format(as_of=f"{self.ctx.when:%Y-%m-%d}", tickers=", ".join(self.ctx.tickers()))


def _text(content: list[dict]) -> str:
    return "\n".join(b["text"] for b in content if b.get("type") == "text").strip()


def _summary(result: str) -> str:
    """'48 facts: F1-F48' or '25 facts: C26, F1-F23' (IDs grouped by type, ranges where consecutive)."""
    ids = sorted(set(re.findall(r"\[([FCR]\d+)\]", result)), key=lambda x: (x[0], int(x[1:])))
    if not ids:
        return result.splitlines()[0][:100] if result else "(empty)"
    parts = []
    for prefix in "FCR":
        nums = [int(i[1:]) for i in ids if i[0] == prefix]
        runs, start = [], None
        for a, b in zip([None] + nums, nums + [None]):
            if start is None:
                start = b
            if b is not None and a is not None and b != a + 1:
                runs.append((start, a)); start = b
            if b is None and a is not None:
                runs.append((start, a))
        parts += [f"{prefix}{x}" if x == y else f"{prefix}{x}-{prefix}{y}" for x, y in runs]
    return f"{len(ids)} fact{'s' if len(ids) > 1 else ''}: {', '.join(parts)}"


def ask(session: Session, question: str, llm, max_steps: int = MAX_STEPS, on_step=None) -> AgentResult:
    """Answer one question in this session. `on_step(step)` is called as each tool finishes."""
    session.messages.append({"role": "user", "content": question})
    steps: list[Step] = []
    hit_limit = False
    retried = False
    final = ""
    for _ in range(max_steps):
        resp = llm.call_messages(session.system(), session.messages, T.TOOLS)
        session.messages.append({"role": "assistant", "content": resp["content"]})
        uses = [b for b in resp["content"] if b.get("type") == "tool_use"]
        if not uses:
            final = _text(resp["content"])
            # A citation to a fact no tool returned is invented evidence (seen on JPM: no tool called,
            # "I pulled its profitability data [F1]"). Send it back once to do the work properly;
            # the verifier still removes anything that remains invalid.
            invented = [i for i in dict.fromkeys(cited_ids(final)) if session.ctx.sheet.get(i) is None]
            if invented and not retried:
                retried = True
                steps.append(Step("(answer sent back)", {"invented": invented}, False,
                                  f"cited {', '.join(invented)}, which no tool returned"))
                session.messages.append({"role": "user", "content":
                                         UNKNOWN_CITE_MESSAGE.format(ids=", ".join(invented))})
                continue
            break
        results = []
        for u in uses:
            name, args = u["name"], u.get("input") or {}
            call_key = json.dumps([name, args], sort_keys=True)
            if call_key in session._seen_calls:
                out, ok = f"Already called with these arguments; see the earlier result ({session._seen_calls[call_key]}).", True
            else:
                try:
                    out, ok = T.run_tool(session.ctx, name, args), True
                    session._seen_calls[call_key] = _summary(out)
                except Exception as e:          # becomes a message the model can act on
                    out, ok = f"Error: {e}", False
            step = Step(name, args, ok, _summary(out) if ok else out[:160])
            steps.append(step)
            if on_step:
                on_step(step)
            results.append({"type": "tool_result", "tool_use_id": u["id"], "content": out, "is_error": not ok})
        session.messages.append({"role": "user", "content": results})
    else:
        hit_limit = True
        # The pending tool results and the instruction go in one user turn; tools are then disabled.
        session.messages[-1]["content"].append({"type": "text", "text": LIMIT_MESSAGE})
        resp = llm.call_messages(session.system(), session.messages, T.TOOLS, tool_choice={"type": "none"})
        session.messages.append({"role": "assistant", "content": resp["content"]})
        final = _text(resp["content"])
    cleaned, rep = verify(final or "(no answer)", session.ctx.sheet)
    sources = appendix(session.ctx.sheet, rep)
    trace = ["", "## Steps taken", ""] + [
        f"{i}. `{s.tool}` {json.dumps(s.args, ensure_ascii=False)} -> {'' if s.ok else 'ERROR: '}{s.summary}"
        for i, s in enumerate(steps, 1)] + (["", "_Stopped at the step limit._"] if hit_limit else [])
    return AgentResult(cleaned + sources + "\n".join(trace) + "\n", steps, rep, hit_limit, list(dict.fromkeys(rep.cited)))
