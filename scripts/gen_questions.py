"""Generate retrieval test questions from your own filings, so tests aren't limited to a few
hand-written ones.

    python -m scripts.gen_questions                        # every company in the database, 25 each
    python -m scripts.gen_questions MSFT AAPL --per-company 40
    python -m scripts.rag_eval --questions eval/rag_generated.json --compare --embedder st

How a question is made:
  1. Passages are sampled from the database, spread across sections, about 70% from each
     company's current filings (latest 10-K and later) and 30% from older ones.
  2. The model writes the question an equity analyst would type, in analyst shorthand, plus the
     exact phrase in the passage that answers it. Older passages must name their period
     ("in fiscal 2024"), so time windows are tested too. Uses the cheap model; calls are cached.
  3. Automatic checks drop a question when: the answer phrase isn't really in the passage; the
     phrase is boilerplate found in many passages; a current question names a period; or a period
     question's time window doesn't contain its passage.
  4. Each question is tagged by how many of its words appear in its passage ("shorthand" if few,
     "echo" if many), so rag_eval shows separately how each search mode copes with different
     wording, the weakness that synonyms were patching.

Spot-check eval/rag_generated_review.csv before trusting the results: generated questions can be
oddly specific or answerable from many places. Don't tune settings on this set and then quote its
score; make a second set with a different --seed for that.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

from copilot.analysis import periods, rag
from copilot.store import db

SECTIONS = ("mdna", "business", "risk_factors", "financial_statements", "market_risk", "legal")
MIN_CHARS, MAX_CHARS = 300, 2500
BATCH = 5
CURRENT_SHARE = 0.7
BOILERPLATE_PARAS = 5        # an answer phrase in more distinct paragraphs than this is boilerplate
ECHO_THRESHOLD = 0.6         # share of the question's own words found in its passage

SYSTEM = """You write test questions for a search engine over SEC filings. For each numbered passage,
write ONE question that an equity research analyst would type to find it.

Rules:
1. Write like an analyst, not like the filing: short (under 15 words), plain, and using analyst
   shorthand where natural (capex, SBC, GM, opex, FX, buyback, guide, comps, rev). Do not reuse
   the passage's distinctive phrases; an analyst who hasn't read it wouldn't know its wording.
2. The passage alone must answer the question. Ask about its specific content, not about something
   every company says.
3. If a PERIOD is given for the passage, the question must name that period naturally (for example
   "in fiscal 2024" or "in Q3 fiscal 2025"). If no period is given, the question must not mention any
   date, year or quarter.
4. "evidence" is an EXACT copy of 4 to 10 consecutive words from the passage that answer the question.
   Copy it character for character.
5. If a passage is boilerplate, a heading, or has no answerable fact, set "skip": true.

Reply with ONLY a JSON list, one object per passage, in order:
[{"id": 1, "question": "...", "evidence": "...", "skip": false}, ...]"""


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def candidates(chunks: list[rag.Chunk]) -> list[rag.Chunk]:
    return [c for c in chunks if c.section in SECTIONS and MIN_CHARS <= len(c.text) <= MAX_CHARS]


def sample(chunks: list[rag.Chunk], n: int, rng: random.Random) -> list[tuple[rag.Chunk, str]]:
    """(chunk, period label or "") pairs: ~70% current filings, ~30% older, spread over sections."""
    months = periods.fiscal_year_end_months(chunks)
    by_ticker = periods._filings_by_ticker(chunks, months)
    current_accns = {f.accn for fs in by_ticker.values() for f in periods.current_window(fs)}
    pool = candidates(chunks)
    cur = [c for c in pool if c.accession_no in current_accns]
    old = [c for c in pool if c.accession_no not in current_accns]
    n_cur = min(len(cur), round(n * CURRENT_SHARE)) if old else min(len(cur), n)
    picked = _spread(cur, n_cur, rng) + _spread(old, min(len(old), n - n_cur), rng)
    out = []
    for c in picked:
        label = ""
        if c.accession_no not in current_accns:
            fy, q = periods.fiscal_label(c.report_date, months.get(c.ticker) or 12)
            label = f"fiscal {fy}" if c.form in periods.ANNUAL_FORMS else f"Q{q} fiscal {fy}"
        out.append((c, label))
    return out


def _spread(pool: list, n: int, rng: random.Random) -> list:
    """n items taken round-robin across sections, so one big section can't dominate."""
    groups = defaultdict(list)
    for c in pool:
        groups[c.section].append(c)
    for g in groups.values():
        rng.shuffle(g)
    out, keys = [], sorted(groups)
    while len(out) < n and any(groups.values()):
        for k in keys:
            if groups[k] and len(out) < n:
                out.append(groups[k].pop())
    return out


def prompt(batch: list[tuple[rag.Chunk, str]]) -> str:
    parts = []
    for i, (c, label) in enumerate(batch, 1):
        period = f"PERIOD: {label}\n" if label else ""
        parts.append(f"--- Passage {i} ({c.ticker} {c.form}, {c.section})\n{period}{c.text}")
    return "\n\n".join(parts)


def parse_reply(text: str) -> list[dict]:
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    start, end = text.find("["), text.rfind("]")
    try:
        data = json.loads(text[start:end + 1]) if start >= 0 else []
    except json.JSONDecodeError:
        return []
    return [d for d in data if isinstance(d, dict)]


def overlap(question: str, passage: str) -> float:
    """Share of the question's own search words (not synonyms) that appear in the passage."""
    own = [t for t, w in rag.expand_query(question).items() if w == 1.0]
    if not own:
        return 0.0
    words = set(rag.terms(passage))
    return sum(t in words for t in own) / len(own)


def distinct_paragraphs(texts) -> set[str]:
    """A company's paragraphs with quarterly repeats collapsed: filings repeat the same paragraph
    every quarter with new numbers, so digits are ignored when comparing."""
    return {re.sub(r"[\d.,$%]+", "#", _norm(t)) for t in texts}


def check(item: dict, chunk: rag.Chunk, label: str, all_chunks: list[rag.Chunk],
          paragraphs: set[str] | None = None) -> tuple[dict | None, str]:
    """(eval question, "") if it passes every check, else (None, reason)."""
    q, ev = (item.get("question") or "").strip(), (item.get("evidence") or "").strip()
    if item.get("skip") or not q or not ev:
        return None, "skipped by the model"
    if _norm(ev) not in _norm(chunk.text):
        return None, "answer phrase not in the passage"
    if len(ev.split()) < 4:
        return None, "answer phrase too short"
    pattern = r"\s+".join(map(re.escape, ev.split()))
    rx = re.compile(pattern, re.I)
    same_co = [c for c in all_chunks if c.ticker == chunk.ticker]
    # Boilerplate = the phrase recurs in many DIFFERENT paragraphs. The same paragraph repeated
    # every quarter is not boilerplate, so repeats are collapsed first.
    paras = paragraphs if paragraphs is not None else distinct_paragraphs(c.text for c in same_co)
    flat = re.compile(r"\s+".join(re.escape(re.sub(r"[\d.,$%]+", "#", w.lower())) for w in ev.split()))
    if sum(bool(flat.search(p)) for p in paras) > BOILERPLATE_PARAS:
        return None, "answer phrase is boilerplate"
    parsed = periods.parse_time(q)
    if label:
        pf = periods.resolve(same_co, q, temporal=bool(rag.TEMPORAL_RE.search(q)))
        if not parsed.refs or not pf.matched or chunk.accession_no not in {c.accession_no for c in pf.kept}:
            return None, "period not read as intended"
    elif parsed.refs or parsed.event:
        return None, "current question names a time"
    ov = overlap(q, chunk.text)
    kind = ("gen period " if label else "gen current ") + ("echo" if ov >= ECHO_THRESHOLD else "shorthand")
    return {"ticker": chunk.ticker, "kind": kind, "q": q, "answer": pattern, "evidence": ev,
            "gold_chunk": chunk.id, "period": label, "overlap": round(ov, 2)}, ""


def generate(con, tickers: list[str], per_company: int, llm, seed: int = 7) -> tuple[list[dict], dict]:
    rng = random.Random(seed)
    out, dropped, seen = [], defaultdict(int), set()
    rejected = []           # every dropped question with its reason, for checking the checks
    for n, t in enumerate(tickers, 1):
        sections = db.sections_for_rag(con, [t])
        chunks = rag.build_chunks(sections)
        paragraphs = distinct_paragraphs(sections["text"])
        picked = sample(chunks, per_company, rng)
        before = len(out)
        print(f"  [{n}/{len(tickers)}] {t}: {len(picked)} passages", end="", flush=True)
        for i in range(0, len(picked), BATCH):
            print(".", end="", flush=True)        # one dot per model call
            batch = picked[i:i + BATCH]
            reply = parse_reply(llm.call_text(SYSTEM, prompt(batch)))
            by_id = {d.get("id"): d for d in reply}
            for j, (c, label) in enumerate(batch, 1):
                q, why = check(by_id.get(j, {}), c, label, chunks, paragraphs)
                # Overlapping chunks share paragraphs, so the same question can come up twice; a
                # duplicate would count one question twice in the scores.
                key = q and (q["ticker"], q["period"], _norm(q["q"]))
                key2 = q and (q["ticker"], q["period"], _norm(q["evidence"]))
                if q and (key in seen or key2 in seen):
                    q, why = None, "duplicate"
                if q:
                    out.append(q)
                    seen.update({key, key2})
                else:
                    dropped[why] += 1
                    item = by_id.get(j, {})
                    rejected.append({"ticker": c.ticker, "reason": why, "question": item.get("question", ""),
                                     "evidence": item.get("evidence", ""), "period": label, "chunk": c.id})
        print(f" kept {len(out) - before}", flush=True)
    generate.rejected = rejected
    return out, dict(dropped)


def estimate_tokens(con, tickers: list[str], per_company: int) -> int:
    avg = con.execute("SELECT avg(length(text)) FROM sections").fetchone()[0] or 400
    passages = per_company * len(tickers)
    return int(passages * 3 * avg / 4 + (passages / BATCH) * (len(SYSTEM) / 4 + 200))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tickers", nargs="*", help="default: every company in the database")
    p.add_argument("--per-company", type=int, default=25)
    p.add_argument("--seed", type=int, default=7, help="change it to get a different, independent set")
    p.add_argument("--out", default="eval/rag_generated.json")
    p.add_argument("--yes", action="store_true", help="don't ask before spending")
    p.add_argument("--db", help="database path (default: the project database)")
    args = p.parse_args()

    con = db.connect(args.db) if args.db else db.connect()
    tickers = args.tickers or [r[0] for r in con.execute("SELECT DISTINCT ticker FROM filings ORDER BY 1").fetchall()]
    if not tickers:
        raise SystemExit("No filings in the database. Run scripts.ingest first.")
    print(f"  {len(tickers)} companies ({', '.join(tickers)}), {args.per_company} passages each, "
          f"about {estimate_tokens(con, tickers, args.per_company):,} input tokens with the cheap model.")
    if not args.yes and input("  Proceed? [y/N] ").strip().lower() != "y":
        return
    from copilot.analysis.llm import AnthropicLLM
    llm = AnthropicLLM(max_tokens=4096)
    qs, dropped = generate(con, tickers, args.per_company, llm, args.seed)

    out = Path(args.out)
    out.write_text(json.dumps(qs, indent=1))
    review = out.with_name(out.stem + "_review.csv")
    with review.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ticker", "kind", "question", "evidence", "period", "overlap", "gold_chunk", "ok? (y/n)"])
        for q in qs:
            w.writerow([q["ticker"], q["kind"], q["q"], q["evidence"], q["period"], q["overlap"], q["gold_chunk"], ""])
    dropped_csv = out.with_name(out.stem + "_dropped.csv")
    with dropped_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, ["reason", "ticker", "question", "evidence", "period", "chunk"])
        w.writeheader()
        w.writerows(sorted(getattr(generate, "rejected", []), key=lambda r: (r["reason"], r["ticker"])))
    kinds = pd.Series([q["kind"] for q in qs]).value_counts().to_dict() if qs else {}
    print(f"\n  Kept {len(qs)} questions: {kinds}")
    print(f"  Dropped {sum(dropped.values())}: {dropped}")
    print(f"  Model usage: {llm.usage.calls} calls, {llm.usage.cached_calls} cached, "
          f"{llm.usage.input_tokens:,} input / {llm.usage.output_tokens:,} output tokens")
    print(f"\n  Wrote {out} and {review} (spot-check ~20 rows in the CSV),")
    print(f"  and {dropped_csv}: every dropped question with its reason.")
    print(f"  Next: python -m scripts.rag_eval --questions {out} --compare --embedder st")


if __name__ == "__main__":
    main()
