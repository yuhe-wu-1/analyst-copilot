"""Ask the research agent a question. It decides which tools to use.

    python -m scripts.agent "Is AI spending hurting Microsoft's margins?"
    python -m scripts.agent "How expensive is Apple vs its peers?" --as-of 2025-06-30
    python -m scripts.agent --chat                      # follow-up questions remember earlier ones

Every number in the answer is checked against the facts the tools returned. The answer ends
with the sources it cited and the steps the agent took.
"""
from __future__ import annotations

import argparse
import warnings

from copilot.analysis import agent as A
from copilot.analysis import agent_tools as T
from copilot.analysis.llm import WRITER_MODEL, AnthropicLLM
from copilot.store import db


def show_step(step: A.Step) -> None:
    mark = "  " if step.ok else "  ERROR "
    print(f"  -> {step.tool} {T.describe_args(step.args)}\n    {mark}{step.summary}", flush=True)


def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    p = argparse.ArgumentParser()
    p.add_argument("question", nargs="?")
    p.add_argument("--as-of", help="answer as of this date, YYYY-MM-DD (default: now)")
    p.add_argument("--max-steps", type=int, default=A.MAX_STEPS)
    p.add_argument("--chat", action="store_true", help="keep asking; follow-ups remember earlier answers")
    args = p.parse_args()
    if not args.question and not args.chat:
        p.error("give a question, or use --chat")

    con = db.connect()
    session = A.Session(T.Context(con, T.default_when(args.as_of)))
    llm = AnthropicLLM(model=WRITER_MODEL, max_tokens=8000)
    print(f"Agent as of {session.ctx.when:%Y-%m-%d}. Companies loaded: {', '.join(session.ctx.tickers())}")

    question = args.question
    while True:
        if not question:
            try:
                question = input("\nQuestion (blank to quit): ").strip()
            except EOFError:
                break
            if not question:
                break
        print("\nWorking:")
        result = A.ask(session, question, llm, max_steps=args.max_steps, on_step=show_step)
        print("\n" + result.text)
        print(f"({len(result.steps)} tool calls, {len(result.cited)} facts cited)  {llm.usage}")
        if not args.chat:
            break
        question = None


if __name__ == "__main__":
    main()
