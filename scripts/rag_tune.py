"""Tune retrieval settings on your own filings, and check whether the winner really is better.

    python -m scripts.rag_tune                       # full run, a few minutes, no AI calls
    python -m scripts.rag_tune --quick               # smaller grid
    python -m scripts.rag_tune --as-of 2025-11-15    # fix the anchor for relative phrases

How it avoids fooling itself:
  1. Settings are chosen on the TUNING questions only (eval/rag_questions.json).
  2. The winner is then compared with the current settings on questions never used for tuning
     (eval/rag_holdout.json + eval/rag_newcos.json), question by question.
  3. A change is recommended only if it is better there too AND wins clearly outnumber losses
     (sign test p < 0.10). With ~30 questions, small differences are usually luck, and the honest
     result is often "keep the current settings".

Settings tried:
  k1              BM25: how fast repeated mentions stop counting          (now 1.5)
  b               BM25: how much long passages are scored down            (now 0.75)
  synonym_weight  weight of synonym-list words; your own words are 1.0    (now 0.5)
  spread_share    change questions: max top_k / spread_share per filing   (now 4)
  fill            change questions with few filings: fill all the slots   (now off)
  top_k           passages per answer                                     (now 8)
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import pandas as pd

from copilot.analysis import rag
from copilot.store import db
from scripts.rag_eval import score_question

CURRENT = dict(k1=1.5, b=0.75, synonym_weight=0.5, spread_share=4, fill=False, spread_mode="points")
EVAL = Path("eval")


def load(paths: list[str]) -> list[dict]:
    return [q for p in paths for q in json.loads(Path(p).read_text())]


class Bench:
    """One BM25 index per company, built once. Settings are switched by changing attributes:
    k1 and b only affect scoring, not the index, so nothing is rebuilt between runs."""

    def __init__(self, con, anchor=None):
        self.con, self.anchor, self._r = con, anchor, {}

    def retriever(self, ticker: str) -> rag.Retriever:
        if ticker not in self._r:
            self._r[ticker] = rag.Retriever(rag.build_chunks(db.sections_for_rag(self.con, [ticker])),
                                            anchor=self.anchor)
        return self._r[ticker]

    def run(self, questions: list[dict], top_k: int = 8, **s) -> pd.DataFrame:
        rows = []
        for item in questions:
            r = self.retriever(item["ticker"])
            r.bm25.k1, r.bm25.b = s["k1"], s["b"]
            r.synonym_weight, r.spread_share, r.fill_short_windows = s["synonym_weight"], s["spread_share"], s["fill"]
            r.spread_mode = s.get("spread_mode", "points")
            row, _ = score_question(r, item, top_k)
            rows.append(row)
        return pd.DataFrame(rows)


def summary(df: pd.DataFrame) -> dict:
    t = df[df["kind"] == "over time"]
    return {"hit": df["hit"].mean(), "MRR": df["rr"].mean(),
            "over-time filings": t["filings"].mean() if len(t) else float("nan")}


def sign_test(wins: int, losses: int) -> float:
    """Two-sided exact sign test: how likely a split at least this uneven is if neither setting is
    really better (each question a coin flip). Ties are ignored."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired(a: pd.DataFrame, b: pd.DataFrame) -> tuple[int, int, int]:
    """(wins, losses, ties) of `a` over `b`, comparing each question's reciprocal rank."""
    d = a["rr"].to_numpy() - b["rr"].to_numpy()
    return int((d > 1e-9).sum()), int((d < -1e-9).sum()), int((abs(d) <= 1e-9).sum())


def fmt(s: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in s.items())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tune", nargs="+", default=[str(EVAL / "rag_questions.json")])
    p.add_argument("--check", nargs="+", default=[str(EVAL / "rag_holdout.json"), str(EVAL / "rag_newcos.json")])
    p.add_argument("--as-of", help="YYYY-MM-DD anchor for relative time phrases (default: now)")
    p.add_argument("--quick", action="store_true", help="smaller grid")
    p.add_argument("--db", help="database path (default: the project database)")
    args = p.parse_args()

    con = db.connect(args.db) if args.db else db.connect()
    bench = Bench(con, args.as_of)
    tune, check = load(args.tune), load(args.check)
    print(f"Tuning on {len(tune)} questions; checking on {len(check)} never-tuned questions.\n")

    # ---- 1. BM25 settings and synonym weight, at top_k = 8 -----------------------------------
    grid = dict(k1=[1.2, 1.5, 2.0] if args.quick else [0.9, 1.2, 1.5, 2.0],
                b=[0.5, 0.75, 1.0] if args.quick else [0.3, 0.5, 0.75, 0.9],
                synonym_weight=[0.25, 0.5, 1.0] if args.quick else [0.25, 0.4, 0.5, 0.75, 1.0])
    rows = []
    for k1, b, w in itertools.product(*grid.values()):
        s = {**CURRENT, "k1": k1, "b": b, "synonym_weight": w}
        rows.append({**{k: s[k] for k in grid}, **summary(bench.run(tune, **s)),
                     "changes": sum(s[k] != CURRENT[k] for k in grid)})
    # Ties go to the combination closest to the current settings: a setting should only change if
    # changing it is an improvement, not merely as good.
    table = (pd.DataFrame(rows).assign(MRR=lambda d: d["MRR"].round(6), hit=lambda d: d["hit"].round(6))
             .sort_values(["MRR", "hit", "changes"], ascending=[False, False, True]).reset_index(drop=True))
    best_mrr = table["MRR"].iloc[0]
    print(f"1. BM25 and synonym weight: {len(table)} combinations on the tuning set (top 10 by MRR)")
    print(table.head(10).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    near = (table["MRR"] >= best_mrr - 0.01).sum()
    print(f"   {near} of {len(table)} combinations are within 0.01 MRR of the best. "
          + ("The scores are flat: these settings barely matter here." if near > len(table) / 4 else ""))
    cur = table.index[table["changes"] == 0][0]
    print(f"   Current settings ({fmt({k: CURRENT[k] for k in grid})}): MRR {table.loc[cur, 'MRR']:.3f}, "
          f"rank {cur + 1} of {len(table)}")
    best = {**CURRENT, **{k: float(table.iloc[0][k]) for k in grid}}

    # ---- 2. Spreading for change questions --------------------------------------------------
    print("\n2. Spreading for change questions (tuning set, with the best settings from step 1)")
    rows = []
    options = [("points", 4, False)] + [("per_filing", sh, fi) for sh, fi in itertools.product([2, 3, 4, 6, 8], [False, True])]
    for mode, share, fill in options:
        s = {**best, "spread_share": share, "fill": fill, "spread_mode": mode}
        df = bench.run(tune, **s)
        t = df[df["kind"] == "over time"]
        rows.append({"spread_mode": mode, "spread_share": share if mode == "per_filing" else "-",
                     "fill": fill if mode == "per_filing" else "-",
                     "changes": int(mode != CURRENT["spread_mode"]) + (share != CURRENT["spread_share"]) + (fill != CURRENT["fill"]),
                     "over-time hit": t["hit"].mean() if len(t) else float("nan"),
                     "over-time filings": t["filings"].mean() if len(t) else float("nan"),
                     "all hit": df["hit"].mean()})
    spread = pd.DataFrame(rows)
    print(spread.drop(columns="changes").to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    # Spreading exists to show more filings, so on equal hits more filings wins; then fewest changes.
    pick = spread.round(6).sort_values(["over-time hit", "all hit", "over-time filings", "changes"],
                                       ascending=[False, False, False, True]).iloc[0]
    best = {**best, "spread_mode": pick["spread_mode"],
            "spread_share": int(pick["spread_share"]) if pick["spread_mode"] == "per_filing" else CURRENT["spread_share"],
            "fill": bool(pick["fill"]) if pick["spread_mode"] == "per_filing" else CURRENT["fill"]}

    # ---- 3. Passages per answer --------------------------------------------------------------
    print("\n3. Passages per answer (tuning set). More slots always finds at least as much, so look")
    print("   for where the gain stops; whether answers get better also depends on the extra noise.")
    rows = []
    for k in [3, 5, 8, 12, 16]:
        rows.append({"top_k": k, **summary(bench.run(tune, top_k=k, **best))})
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # ---- 4. Does the winner hold up on never-tuned questions? ------------------------------
    print(f"\n4. Check on {len(check)} never-tuned questions, at top_k = 8")
    print(f"   current : {fmt(CURRENT)}")
    print(f"   tuned   : {fmt(best)}")
    a_t, c_t = bench.run(tune, **best), bench.run(tune, **CURRENT)
    a_c, c_c = bench.run(check, **best), bench.run(check, **CURRENT)
    out = pd.DataFrame([{"set": "tuning", "current hit": c_t.hit.mean(), "tuned hit": a_t.hit.mean(),
                         "current MRR": c_t.rr.mean(), "tuned MRR": a_t.rr.mean()},
                        {"set": "never-tuned", "current hit": c_c.hit.mean(), "tuned hit": a_c.hit.mean(),
                         "current MRR": c_c.rr.mean(), "tuned MRR": a_c.rr.mean()}])
    print(out.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    w, l, ties = paired(a_c, c_c)
    pval = sign_test(w, l)
    print(f"   Never-tuned questions, one by one: tuned ranks the answer higher on {w}, lower on {l}, "
          f"the same on {ties}. Sign test p = {pval:.2f}.")
    changed = pd.DataFrame({"q": a_c["q"].str.slice(0, 70), "current rank": (1 / c_c.rr).where(c_c.rr > 0),
                            "tuned rank": (1 / a_c.rr).where(a_c.rr > 0)})
    moved = changed[changed["current rank"].fillna(99) != changed["tuned rank"].fillna(99)]
    if len(moved):
        print("   Questions whose answer moved (rank of the first correct passage; blank = missed):")
        print("   " + moved.to_string(index=False, float_format=lambda x: f"{x:.0f}").replace("\n", "\n   "))

    better = a_c.rr.mean() > c_c.rr.mean() + 1e-9 and a_c.hit.mean() >= c_c.hit.mean()
    print("\nRecommendation:")
    if best == CURRENT:
        print("   Keep the current settings: they are already the best on the tuning set.")
    elif better and pval < 0.10:
        print(f"   Switch to the tuned settings ({fmt(best)}): better on never-tuned questions, and the")
        print("   wins are unlikely to be luck. Change the defaults in rag.Retriever.__init__, then re-run")
        print("   python -m scripts.rag_eval on every question set to confirm.")
    elif better:
        print(f"   Keep the current settings for now. The tuned ones are better on never-tuned questions, but")
        print(f"   {w} wins vs {l} losses could easily be luck (p = {pval:.2f}). Add more hold-out questions,")
        print("   then re-run before changing anything.")
    else:
        print("   Keep the current settings: the tuned ones don't do better on never-tuned questions, so")
        print("   their advantage on the tuning set was fitting those particular questions.")


if __name__ == "__main__":
    main()
