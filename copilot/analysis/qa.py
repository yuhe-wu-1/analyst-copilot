"""Answer a free-form question from filing text, across companies and years.

Retrieve -> answer -> verify, reusing the brief pipeline's own verifier: each retrieved passage
becomes a "fact" (a text excerpt instead of a computed number), the writer must cite a passage
after every claim, and verify.verify() checks any numbers in the answer against the passage cited
— exactly as it does for computed facts in a brief. One verifier, two uses.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

import json
import re

from copilot.analysis.facts import FactSheet
from copilot.analysis.rag import TRANSCRIPT_NOTE, Chunk, Retriever, chunk_label, span_problem
from copilot.analysis.verify import DEFAULT_EXTRA_CHECKS, _split_sentences, appendix, cited_ids, verify

SYSTEM = """You are an equity research analyst answering a question using ONLY the filing excerpts \
below. Each excerpt has an ID, a company, a filing, a section and a date.

Rules:
1. Use only the excerpts. No outside knowledge of the company, its history, or current events.
2. Every sentence that states something from an excerpt must cite its ID at the end, like [R3].
   If two excerpts support one sentence, cite both: [R3, R5].
3. When you mention a number, copy it as written in the excerpt, or round it. Never calculate a
   new number (no sums, differences, or averages across excerpts).
4. If the excerpts do not answer the question, or only partly answer it, say so plainly rather
   than filling the gap with outside knowledge.
5. Note the filing date when it matters, e.g. when comparing how something changed over time.
6. Answer in 100-250 words unless the question clearly needs a longer answer.
7. If a PERIOD NOTE appears above the excerpts, the excerpts are NOT from the period asked about.
   Say so in your first sentence, and do not present them as answering for that period.
8. For a question about change: describe it in time order, cite each period you describe, and for
   differences quote the calculated changes [F..] rather than working them out. Compare like with
   like: a quarter with a quarter, year-to-date with year-to-date, a full year with a full year.
   Excerpts marked "Table:" give figures with their period and unit; quote them as written.
"""

FIX_REQUEST = """Your previous answer is below, followed by the sentences the verifier removed and why.
Rewrite the whole answer: keep everything else as it was, and fix or drop only those sentences.
Use numbers exactly as the cited excerpts or facts state them (rounding is fine), and cite them.

PREVIOUS ANSWER:
{draft}

REMOVED:
{removed}"""

FAITHFULNESS_SYSTEM = """You check an answer against its sources. For each numbered sentence, decide
whether the cited sources support it: "supported" (they say this), "partial" (part of it isn't in
them, or it overstates them), or "unsupported" (they don't say this, or say otherwise). Judge only
against the sources given. Reply with ONLY a JSON list:
[{"n": 1, "verdict": "supported", "reason": "..."}, ...]"""


@dataclass
class Answer:
    text: str
    chunks_retrieved: int
    chunks_cited: int


def chunk_sheet(hits: list[tuple[Chunk, float]]) -> FactSheet:
    """One retrieved chunk = one text fact, IDs R1, R2, ... in retrieval-rank order."""
    sheet = FactSheet("(multiple)", "retrieval")
    for chunk, _score in hits:
        source = f"transcript {chunk.accession_no}" if chunk.form == "TRANSCRIPT" else f"filing {chunk.accession_no}"
        sheet.add_text("Retrieved excerpts", chunk_label(chunk), chunk.text, source)
    # Re-key C1, C2, ... to R1, R2, ... so citations read as retrieval results, not brief facts.
    for i, f in enumerate(sheet.facts, start=1):
        f.id = f"R{i}"
    return sheet


def build_prompt(sheet: FactSheet, question: str, period_note: str = "", source_note: str = "") -> str:
    note = f"PERIOD NOTE: {period_note}\n\n" if period_note else ""
    src = f"SOURCE NOTE: {source_note}\n\n" if source_note else ""
    return f"QUESTION: {question}\n\n{note}{src}{sheet.to_prompt()}"


def period_banner(pf) -> str:
    """The time-window line shown above every answer. If no filing fits the window, a bold
    warning; otherwise which window was searched, how it was chosen, and the filings in it."""
    if pf is None:
        return ""
    if not pf.matched:
        return f"**Warning: {pf.note}**\n\n"
    how = {"named": "", "default": " (default)", "all": " (no span given)", "event": " (event, not dated)"}[pf.source]
    note = f" {pf.note}" if pf.note else ""
    return f"_Time window{how}: {pf.label}. {pf.coverage}.{note}_\n\n"


def _period_check(all_chunks: list[Chunk], sheet: FactSheet, chunk_of: dict, anchor):
    """A sentence naming a period ("in Q2 fiscal 2025") must cite at least one passage from it."""
    from copilot.analysis.periods import parse_time, resolve

    def check(sentence: str, ids: list[str], _sheet) -> str | None:
        cited = [chunk_of[i] for i in ids if i in chunk_of]
        refs = parse_time(sentence).refs
        if not cited or not refs or any(r.relative for r in refs):
            return None
        pf = resolve(all_chunks, sentence, anchor)
        if not pf.explicit or not pf.matched:
            return None
        ok = {c.accession_no for c in pf.kept}
        if not any(c.accession_no in ok for c in cited):
            return f"names {pf.label}, but the passages it cites are from other periods"
        return None
    return check


def faithfulness_flags(text: str, sheet: FactSheet, llm) -> list[tuple[str, str]]:
    """(sentence, reason) for sentences a second, cheap model call judges not fully supported by
    the sources they cite. Checks meaning, which the number checks can't."""
    sents = [x for line in text.splitlines() if line.strip() and not line.strip().startswith(("#", "|", "---"))
             for x in _split_sentences(line) if cited_ids(x)]
    if not sents:
        return []
    blocks = []
    for n, x in enumerate(sents, 1):
        srcs = "\n".join(f"  [{f.id}] {f.label}: {f.display}" for f in (sheet.get(i) for i in cited_ids(x)) if f)
        blocks.append(f"{n}. {x}\n  SOURCES:\n{srcs}")
    reply = llm.call_text(FAITHFULNESS_SYSTEM, "\n\n".join(blocks))
    reply = re.sub(r"^```(?:json)?|```$", "", reply.strip(), flags=re.M).strip()
    try:
        verdicts = json.loads(reply[reply.find("["):reply.rfind("]") + 1])
    except (json.JSONDecodeError, ValueError):
        return []
    out = []
    for v in verdicts:
        if isinstance(v, dict) and v.get("verdict") in ("partial", "unsupported"):
            k = int(v.get("n", 0)) - 1
            if 0 <= k < len(sents):
                out.append((sents[k], f"{v['verdict']} by its sources (faithfulness check): {v.get('reason', '')}".strip()))
    return out


def answer_from_chunks(chunks: list[Chunk], question: str, llm, top_k: int = 8,
                       mode: str = "bm25", embedder=None, anchor=None, reranker=None,
                       require_span: bool = True, con=None, tickers=None, retry: bool = True,
                       faithfulness_llm=None) -> Answer:
    """Search, write, verify. With `con`, questions naming a metric get its values per period and
    the calculated changes, and change questions get the labelled filing changes on their topic."""
    from copilot.analysis.query import understand
    q = understand(question, tickers or sorted({c.ticker for c in chunks}))
    if require_span and q.problem:
        return Answer(f"**{q.problem}**\n", 0, 0)
    if not chunks:
        return Answer("No filing passages matched this question closely enough to answer from.", 0, 0)
    r = Retriever(chunks, mode, embedder, anchor=anchor, reranker=reranker)
    hits, pf = r.search_with_period(question, top_k)
    banner = f"_{q.describe()}_\n\n" + period_banner(pf)
    if not hits:
        return Answer(banner + "No filing passages matched this question closely enough to answer from.", 0, 0)
    sheet = chunk_sheet(hits)
    chunk_of = {f.id: c for f, (c, _) in zip(sheet.facts, hits)}
    if con is not None and tickers:
        # The recipe for the question's kind: metric values (and their calculated changes, for a
        # change question), and the detected filing changes for a change question.
        from copilot.analysis import change_evidence as CE
        window = pf.kept if (pf is not None and pf.matched) else chunks
        if q.metrics:
            CE.add_metric_changes(sheet, con, tickers, question, window, anchor, changes=q.is_change)
        if q.is_change:
            CE.add_change_records(sheet, con, tickers, question, window, anchor)
    note = pf.note if (pf is not None and not pf.matched) else ""
    # Only when a transcript passage is among the excerpts, so prompts (and cached answers) for
    # filing-only questions are exactly as before.
    source_note = TRANSCRIPT_NOTE if any(c.form == "TRANSCRIPT" for c, _ in hits) else ""
    prompt = build_prompt(sheet, question, note, source_note)
    checks = tuple(DEFAULT_EXTRA_CHECKS) + (_period_check(chunks, sheet, chunk_of, anchor),)
    draft = llm.call_text(SYSTEM, prompt)
    cleaned, rep = verify(draft, sheet, checks)
    if retry and rep.removed:
        removed = "\n".join(f"- {s} -- {why}" for s, why in rep.removed)
        draft2 = llm.call_text(SYSTEM, prompt + "\n\n" + FIX_REQUEST.format(draft=draft, removed=removed))
        cleaned2, rep2 = verify(draft2, sheet, checks)
        if len(rep2.removed) <= len(rep.removed):
            cleaned, rep = cleaned2, rep2
    if faithfulness_llm is not None:
        for sent, why in faithfulness_flags(cleaned, sheet, faithfulness_llm):
            if sent in cleaned and why not in [w for _, w in rep.flagged]:
                cleaned = cleaned.replace(sent, sent.rstrip() + " ⚠ _(flagged: see below)_", 1)
                rep.flagged.append((sent, why))
    text = banner + cleaned + appendix(sheet, rep).replace("## Sources", "## Passages and facts cited")
    return Answer(text, len(hits), len(set(rep.cited)))


def answer_question(con, tickers: list[str], question: str, llm, as_of=None,
                    forms: tuple[str, ...] = ("10-K", "10-Q", "8-K", "TRANSCRIPT"), top_k: int = 8,
                    mode: str = "bm25", embedder=None, reranker=None, require_span: bool = True,
                    retry: bool = True, faithfulness_llm=None) -> Answer:
    from copilot.analysis.rag import build_chunks
    from copilot.store import db
    if require_span and span_problem(question):
        return Answer(f"**{span_problem(question)}**\n", 0, 0)
    sections = db.sections_for_rag(con, tickers, forms, as_of)
    return answer_from_chunks(build_chunks(sections), question, llm, top_k=top_k, mode=mode,
                              embedder=embedder, anchor=as_of, reranker=reranker, require_span=False,
                              con=con, tickers=tickers, retry=retry, faithfulness_llm=faithfulness_llm)
