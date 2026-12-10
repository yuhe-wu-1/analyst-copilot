"""Ask a question across one or more companies' filings.

    python -m scripts.ask MSFT "How has capex guidance changed over the last four quarters?"
    python -m scripts.ask MSFT,AAPL "How do they each describe AI-related risk?"
    python -m scripts.ask MSFT "What did they say about litigation?" --as-of 2025-01-01
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, time
from zoneinfo import ZoneInfo

from copilot.analysis import qa
from copilot.analysis.llm import WRITER_MODEL, AnthropicLLM
from copilot.store import db

ET = ZoneInfo("America/New_York")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("tickers", help="comma-separated, e.g. MSFT or MSFT,AAPL")
    p.add_argument("question")
    p.add_argument("--as-of", help="YYYY-MM-DD; only use filings public by then")
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--forms", default="10-K,10-Q,8-K,TRANSCRIPT",
                   help="8-K: earnings press releases; TRANSCRIPT: earnings calls (scripts.ingest_transcript)")
    p.add_argument("--retrieval", choices=("bm25", "dense", "hybrid"), default=None,
                   help="default: hybrid with the neural model if installed, else bm25 "
                        "(see scripts.rag_eval --compare; COPILOT_RETRIEVAL sets the default)")
    p.add_argument("--embedder", choices=("lsa", "st"), default=None, help="default: st (neural)")
    p.add_argument("--rerank", action="store_true", help="re-order the top 50 with a cross-encoder (downloads ~90 MB once)")
    p.add_argument("--faithfulness", action="store_true",
                   help="check each sentence against its cited passages with the cheap model (one extra call)")
    p.add_argument("--no-retry", action="store_true", help="don't ask the model once to fix removed sentences")
    args = p.parse_args()

    tickers = [t.strip().upper() for t in args.tickers.split(",")]
    when = (datetime.combine(date.fromisoformat(args.as_of), time(23, 0), tzinfo=ET)
            if args.as_of else None)
    con = db.connect()
    missing = [t for t in tickers if not db.has_financials(con, t)]
    if missing:
        raise SystemExit(f"No filings loaded for {', '.join(missing)}. Run scripts.ingest first.")

    from copilot.analysis.embed import CrossEncoderReranker, make_embedder, neural_available
    from copilot.analysis.rag import default_search
    mode, kind = default_search()
    mode = args.retrieval or mode
    kind = args.embedder or kind or "st"
    if mode != "bm25" and kind == "st" and not neural_available():
        print("  (sentence-transformers isn't installed, so using BM25 search: pip install sentence-transformers)")
        mode = "bm25"
    emb = make_embedder(kind) if mode != "bm25" else None
    llm = AnthropicLLM(model=WRITER_MODEL, max_tokens=16000)
    checker = AnthropicLLM(max_tokens=4096) if args.faithfulness else None
    ans = qa.answer_question(con, tickers, args.question, llm, as_of=when,
                             forms=tuple(args.forms.split(",")), top_k=args.top_k,
                             mode=mode, embedder=emb,
                             reranker=CrossEncoderReranker() if args.rerank else None,
                             retry=not args.no_retry, faithfulness_llm=checker)
    print(f"\n{ans.text}")
    print(f"\n({ans.chunks_retrieved} passages retrieved, {ans.chunks_cited} cited; search: {mode}"
          f"{' + ' + kind if mode != 'bm25' else ''}{' + rerank' if args.rerank else ''})  {llm.usage}")


if __name__ == "__main__":
    main()
