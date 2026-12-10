"""Measure retrieval quality on a fixed set of questions with known answer passages. No LLM, free.

    python -m scripts.rag_eval                          # all questions in eval/rag_questions.json
    python -m scripts.rag_eval --show-misses            # also print what came back for each miss
    python -m scripts.rag_eval --mode hybrid            # bm25 (default), dense or hybrid
    python -m scripts.rag_eval --compare                # all three modes side by side
    python -m scripts.rag_eval --compare --embedder st  # with the neural model instead of LSA

Each question names the passage a correct answer needs (a pattern the chunk must contain).
  hit@k        share of questions where a correct chunk is in the top k
  MRR          mean of 1/rank of the first correct chunk: 1.0 = always ranked first
  filings      for "over time" questions, how many DIFFERENT filings the correct chunks come
               from. One filing can't show how something changed.
  in period    for questions naming a period ("in fiscal 2024"), share where a correct chunk is
               also FROM that period, per company's fiscal year. A plain hit can be the right
               topic in the wrong year; this can't.
  warned       for "missing period" questions (a period with no loaded filings), share where the
               answer would carry the "other periods" warning instead of silently answering.

    python -m scripts.rag_eval --questions eval/rag_periods.json                     # period questions
    python -m scripts.rag_eval --questions eval/rag_periods.json --no-period-filter  # the old behavior
    python -m scripts.rag_eval --questions eval/rag_transcripts.json                 # earnings calls

Transcript questions may add "form" (the answer must come from a TRANSCRIPT passage) and "speaker"
(a regex the speaker of the answer's words must match: management's answer, not an analyst's
premise that states a different figure).
Run it before and after any change to retrieval: a change that lowers these is a regression.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from copilot import config
from copilot.analysis import periods, rag
from copilot.store import db

QUESTIONS = config.ROOT / "eval" / "rag_questions.json"


_NAME_TOKEN = r"(?:[A-Z]\.|[A-Z][A-Za-z'’\-]*(?![.\w]))"      # a word, or an initial ("H."); not "AI."
LABEL_RE = re.compile(rf"(?:^|(?<=\s))({_NAME_TOKEN}(?: (?:{_NAME_TOKEN}|de|van|von|la|le|da|di)){{0,4}})"
                      r"(?: \([^()]{0,200}\))?: ")


def speaker_at(text: str, pos: int) -> str | None:
    """In a transcript passage ("Name (role): words Name (role): words"), who is speaking at `pos`."""
    who = None
    for m in LABEL_RE.finditer(text):
        if m.start() > pos:
            break
        who = m.group(1)
    return who


def rag_speaker(c, item) -> str | None:
    m = re.search(item["answer"], c.text, re.I)
    return speaker_at(c.text, m.start()) if m and c.form == "TRANSCRIPT" else None


def score_question(r: "rag.Retriever", item: dict, top_k: int = 8, period_filter: bool = True):
    """(row, hits) for one eval question: hit, rr (1/rank of the first correct passage), filings,
    in_period and warned, as described at the top of this file."""
    hits, pf = r.search_with_period(item["q"], top_k=top_k, period_filter=period_filter)
    # Scored against what the window SHOULD be, even with the filter off, so before/after compare.
    ref = periods.resolve(r.chunks, item["q"], r.anchor, temporal=bool(rag.TEMPORAL_RE.search(item["q"])))
    pat = re.compile(item["answer"], re.I) if item["answer"] else None
    found = [i for i, (c, _s) in enumerate(hits) if pat and pat.search(c.text)]
    # Transcript questions can also name the form and the speaker the answer must come from: an
    # analyst's question that states a figure is not the company's answer.
    who = re.compile(item["speaker"]) if item.get("speaker") else None
    good = [i for i in found if (not item.get("form") or hits[i][0].form == item["form"])
            and (who is None or any(who.fullmatch(speaker_at(hits[i][0].text, m.start()) or "")
                                    for m in pat.finditer(hits[i][0].text)))]
    filings = {hits[i][0].accession_no for i in good}
    row = {"kind": item["kind"], "q": item["q"], "hit": bool(good), "found_text": bool(found),
           "rr": 1 / (good[0] + 1) if good else 0.0, "filings": len(filings),
           "in_period": float("nan"), "warned": float("nan")}
    if item["kind"] == "missing period":
        row["hit"] = row["warned"] = bool(pf is not None and not pf.matched)
        row["rr"] = float(row["hit"])
    elif ref.explicit and ref.matched:
        ok_ids = {c.id for c in ref.kept}
        row["in_period"] = any(hits[i][0].id in ok_ids for i in good)
    return row, hits


def evaluate(con, questions: list[dict], top_k: int = 8, show_misses: bool = False,
             mode: str = "bm25", embedder_kind: str = "lsa", period_filter: bool = True,
             anchor=None, rerank: bool = False, forms: tuple[str, ...] = db.RAG_FORMS) -> pd.DataFrame:
    from copilot.analysis.embed import make_embedder
    retrievers: dict[str, rag.Retriever] = {}
    rows = []
    for item in questions:
        t = item["ticker"]
        if t not in retrievers:          # one index per company, reused for all its questions
            emb = make_embedder(embedder_kind) if mode != "bm25" else None
            from copilot.analysis.embed import CrossEncoderReranker
            chunks = rag.build_chunks(db.sections_for_rag(con, [t], forms))
            if not chunks:
                n = sum(1 for q in questions if q["ticker"] == t)
                print(f"\n  WARNING: nothing loaded for {t}: its {n} question(s) all count as misses. "
                      f"Load it with: python -m scripts.ingest {t}")
            retrievers[t] = rag.Retriever(chunks, mode, emb, anchor=anchor,
                                          reranker=CrossEncoderReranker() if rerank else None)
        r = retrievers[t]
        row, hits = score_question(r, item, top_k, period_filter)
        rows.append(row)
        if show_misses and not row["hit"]:
            print(f"\n  MISS ({mode}): {item['q']}")
            if row["found_text"]:
                where = [(c.form, rag_speaker(c, item)) for c, _s in hits[:top_k]
                         if re.search(item["answer"], c.text, re.I)]
                print("    the answer's words were found, but not where required: "
                      + "; ".join(f"{f}" + (f" said by {w}" if w else "") for f, w in where[:3]))
            for c, sc in hits[:3]:
                print(f"    {sc:7.3f}  {c.form} {pd.Timestamp(c.report_date):%Y-%m}  {c.text[:100]}...")
    return pd.DataFrame(rows)


def compare(con, questions: list[dict], top_k: int, embedder_kind: str) -> pd.DataFrame:
    rows, by_kind = [], {}
    for mode in rag.MODES:
        df = evaluate(con, questions, top_k, mode=mode, embedder_kind=embedder_kind)
        by_kind[mode if mode == "bm25" else f"{mode} ({embedder_kind})"] = df.groupby("kind")["hit"].mean()
        t = df[df["kind"] == "over time"]
        rows.append({"mode": mode if mode == "bm25" else f"{mode} ({embedder_kind})",
                     f"hit@{top_k}": df["hit"].mean(), "MRR": df["rr"].mean(),
                     "analyst-words hit": df.loc[df["kind"] == "analyst words", "hit"].mean(),
                     "over-time filings": t["filings"].mean() if len(t) else float("nan")})
    table = pd.DataFrame(rows).set_index("mode")
    print(f"\n  {len(questions)} questions, top {top_k} chunks each")
    show = table.copy()
    for c in (f"hit@{top_k}", "analyst-words hit"):
        show[c] = show[c].map("{:.0%}".format)
    show["MRR"] = show["MRR"].map("{:.2f}".format)
    show["over-time filings"] = show["over-time filings"].map("{:.1f}".format)
    print("  " + show.to_string().replace("\n", "\n  "))
    kinds = pd.DataFrame(by_kind)
    if len(kinds) > 1:
        n = pd.Series([q["kind"] for q in questions]).value_counts()
        kinds.insert(0, "n", n.reindex(kinds.index))
        print(f"\n  hit@{top_k} by kind of question")
        print("  " + kinds.to_string(float_format=lambda x: f"{x:.0%}").replace("\n", "\n  "))
    return table


def report(df: pd.DataFrame, top_k: int) -> None:
    print(f"\n  {len(df)} questions, top {top_k} chunks each")
    by = df.groupby("kind", sort=False).agg(n=("hit", "size"), hit=("hit", "mean"), mrr=("rr", "mean"))
    by.loc["ALL"] = [len(df), df["hit"].mean(), df["rr"].mean()]
    print("  " + by.assign(hit=by["hit"].map("{:.0%}".format), mrr=by["mrr"].map("{:.2f}".format),
                           n=by["n"].astype(int)).rename(columns={"hit": f"hit@{top_k}", "mrr": "MRR"})
          .to_string().replace("\n", "\n  "))
    t = df[df["kind"] == "over time"]
    if len(t):
        print(f"\n  Over-time questions: correct passages came from {t['filings'].mean():.1f} different "
              f"filings on average (more is better)")
    if "found_text" in df and (df["found_text"] & ~df["hit"]).any():
        n = int((df["found_text"] & ~df["hit"]).sum())
        print(f"\n  {n} question(s) found the answer's words only from the wrong speaker or form "
              f"(an analyst's premise, a filing): counted as misses")
    p = df["in_period"].dropna()
    if len(p):
        print(f"\n  Period questions: {p.mean():.0%} found a correct passage FROM the asked period "
              f"({int(p.sum())} of {len(p)})")
    w = df["warned"].dropna()
    if len(w):
        print(f"  Missing-period questions: {w.mean():.0%} warned that no filing covers the period "
              f"({int(w.sum())} of {len(w)})")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--show-misses", action="store_true")
    p.add_argument("--questions", default=str(QUESTIONS))
    p.add_argument("--mode", choices=rag.MODES, default="bm25")
    p.add_argument("--embedder", choices=("lsa", "st"), default="lsa",
                   help="vectors for dense/hybrid: lsa (offline) or st (neural, needs sentence-transformers)")
    p.add_argument("--compare", action="store_true", help="run every mode and show them side by side")
    p.add_argument("--no-period-filter", "--no-time-window", dest="no_period_filter", action="store_true",
                   help="search every filing, ignoring time windows (the pre-v24 behavior)")
    p.add_argument("--as-of", help="YYYY-MM-DD anchor for relative phrases like 'last quarter' (default: now)")
    p.add_argument("--rerank", action="store_true", help="re-order the top 50 with a cross-encoder, to measure it")
    p.add_argument("--forms", default=",".join(db.RAG_FORMS),
                   help="what is searched; --forms 10-K,10-Q,8-K leaves transcripts out, to see whether "
                        "loading them changed the results for filing questions")
    args = p.parse_args()
    con = db.connect()
    questions = json.loads(Path(args.questions).read_text())
    if args.compare:
        compare(con, questions, args.top_k, args.embedder)
        return
    df = evaluate(con, questions, args.top_k, args.show_misses, args.mode, args.embedder,
                  period_filter=not args.no_period_filter, anchor=args.as_of, rerank=args.rerank,
                  forms=tuple(f.strip() for f in args.forms.split(",") if f.strip()))
    report(df, args.top_k)


if __name__ == "__main__":
    main()
