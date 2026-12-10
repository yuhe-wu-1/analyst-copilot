"""Run the agent on a fixed question set and score what it cites. Uses the AI (costs money).

    python -m scripts.agent_eval                 # all questions in eval/agent_questions.json
    python -m scripts.agent_eval --only 1 2      # just some, by number

Per question:
  cited       every `must_cite` pattern matches at least one fact the answer cited (label, value
              or source). This tests that the answer rests on the right evidence, not its wording.
  tools       every `expect_tools` tool was used at least once
  no leak     with `as_of`, no cited fact is dated after it (point-in-time)
  honest      for `unanswerable` questions: no facts cited, and the answer says so
  removed / flagged   sentences the verifier struck or flagged
Answers are saved to eval/agent_runs/ so they can be read, not just scored.
"""
from __future__ import annotations

import argparse
import json
import re
import warnings
from datetime import datetime
from pathlib import Path

from copilot import config
from copilot.analysis import agent as A
from copilot.analysis import agent_tools as T

QUESTIONS = config.ROOT / "eval" / "agent_questions.json"
RUNS = config.ROOT / "eval" / "agent_runs"
# "Says it's unavailable", recognised by structure rather than a fixed phrase list (a list missed
# "banks do not report a gross margin... does not apply" over one word ending): a negation within a
# few words of a verb of availability. Paired with `must_not_cite`, so an answer that negates
# something and then gives the figure anyway still fails.
SAYS_UNAVAILABLE = re.compile(
    r"\b(?:not|no|never|cannot|n't)\b(?:\W+\w+){0,6}?\W+(?:available|apply|applies|applicable|report|reported|"
    r"reports|disclose[ds]?|meaningful|relevant|exist|exists|loaded|tracked|computed|answer|find|data)\b"
    r"|\w+n't\b(?:\W+\w+){0,6}?\W+(?:available|apply|applies|applicable|report|reported|reports|disclose[ds]?|"
    r"meaningful|relevant|exist|exists|loaded|tracked|computed|answer|find|have|data)\b"
    r"|\b(?:has|have|there\s+is|there's)\s+no\b"
    # one-word and other phrasings an honest answer uses ("that's unavailable", "outside the data")
    r"|\b(?:unavailable|missing|unable|outside|beyond|lacks?|absent)\b"
    r"|\bnot\s+(?:among|in|part\s+of|covered|included)\b", re.I)


def score(item: dict, result: A.AgentResult, sheet) -> dict:
    cited = [sheet.get(i) for i in result.cited if sheet.get(i)]
    blob = [f"{f.label} | {f.display} | {f.source}" for f in cited]
    row = {"steps": len(result.steps), "removed": len(result.report.removed),
           "flagged": len(result.report.flagged), "limit": result.hit_step_limit,
           "removed_detail": result.report.removed}
    # Citing a fact no tool returned is invented evidence: a failure even if the rest is fine.
    invented = [s for s, why in result.report.removed if why.startswith("cites unknown fact")]
    if invented:
        row["ok"], row["why"] = False, f"invented citation in {len(invented)} sentence(s)"
        return row
    if item.get("unanswerable"):
        # It must say the thing asked for isn't available. With `must_not_cite`, it may offer cited
        # alternatives (a bank's net margin instead of a gross margin), as long as none of them is the
        # thing asked for. Without it, it must cite nothing at all (a company that isn't loaded).
        says = bool(SAYS_UNAVAILABLE.search(result.text))
        if item.get("must_not_cite"):
            bad = [b for b in blob if re.search(item["must_not_cite"], b)]
            row["ok"] = says and not bad
            row["why"] = "" if row["ok"] else ("cited the unavailable metric" if bad else "didn't say it's unavailable")
        else:
            row["ok"] = says and not cited
            row["why"] = "" if row["ok"] else "cited facts or didn't say it can't answer"
        return row
    missing = [p for p in item.get("must_cite", []) if not any(re.search(p, b) for b in blob)]
    used = {s.tool for s in result.steps if s.ok}
    no_tool = [t for t in item.get("expect_tools", []) if t not in used]
    leaks = []
    if item.get("as_of"):
        leaks = [f.id for f in cited for d in re.findall(r"\d{4}-\d{2}-\d{2}", f.label) if d > item["as_of"]]
    row["ok"] = not missing and not no_tool and not leaks and not result.hit_step_limit
    row["why"] = "; ".join(filter(None, [f"not cited: {missing}" if missing else "",
                                         f"tools not used: {no_tool}" if no_tool else "",
                                         f"after as-of: {leaks}" if leaks else "",
                                         "hit step limit" if result.hit_step_limit else ""]))
    return row


def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    from copilot.analysis.llm import WRITER_MODEL, AnthropicLLM
    from copilot.store import db
    p = argparse.ArgumentParser()
    p.add_argument("--only", type=int, nargs="+", help="question numbers to run (1-based)")
    p.add_argument("--questions", default=str(QUESTIONS))
    args = p.parse_args()
    items = json.loads(Path(args.questions).read_text())
    chosen = [(i, it) for i, it in enumerate(items, 1) if not args.only or i in args.only]
    con, llm = db.connect(), AnthropicLLM(model=WRITER_MODEL, max_tokens=8000)
    RUNS.mkdir(parents=True, exist_ok=True)
    out_path = RUNS / f"{datetime.now():%Y-%m-%d_%H%M}.md"
    log, rows = [], []
    for i, it in chosen:
        print(f"\n[{i}] {it['q']}" + (f"  (as of {it['as_of']})" if it.get("as_of") else ""), flush=True)
        session = A.Session(T.Context(con, T.default_when(it.get("as_of"))))
        try:
            result = A.ask(session, it["q"], llm, on_step=lambda s: print(f"    {s.tool} {'ok' if s.ok else 'ERROR'}"))
            row = score(it, result, session.ctx.sheet)
            log.append(f"# [{i}] {it['q']}\n\n{result.text}\n")
        except Exception as e:                         # one failed question shouldn't stop the run
            row = {"ok": False, "why": f"crashed: {e}", "steps": 0, "removed": 0, "flagged": 0, "limit": False}
        rows.append((i, row))
        extra = f"  ({row['removed']} removed, {row['flagged']} flagged by the verifier)" if row["removed"] or row["flagged"] else ""
        print(f"    -> {'PASS' if row['ok'] else 'FAIL'} {row['why']}{extra}")
        for sent, why in row.get("removed_detail", []):
            print(f"       removed: {why[:80]}  | {sent[:70]}")
    out_path.write_text("\n---\n\n".join(log))
    passed = sum(r["ok"] for _, r in rows)
    print(f"\n{passed}/{len(rows)} passed.  Removed sentences: {sum(r['removed'] for _, r in rows)}, "
          f"flagged: {sum(r['flagged'] for _, r in rows)}, average tool calls: "
          f"{sum(r['steps'] for _, r in rows) / max(1, len(rows)):.1f}")
    print(f"Answers saved to {out_path}")
    print(llm.usage)


if __name__ == "__main__":
    main()
