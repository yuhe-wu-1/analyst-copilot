"""Measure how often the AI's labels agree with an analyst's. Blind by design.

    python -m scripts.labels export --n 60          # writes labels_to_score.csv (no AI scores in it)
    python -m scripts.labels review                 # score them one at a time in the terminal
    python -m scripts.labels score                  # compare your scores with the AI's
    python -m scripts.labels relabel                # label your scored changes with the current prompt
    python -m scripts.labels compare                # every prompt version, on the same changes

(Scoring in Excel instead of `review` also works: fill in my_materiality and my_direction.)

Why blind: if you can see the AI's score while scoring, you anchor on it and agreement looks
better than it is. The export hides every AI field; they're joined back only when scoring.

Why stratified: most changes are 0 or 1, so a purely random sample would contain almost no
2s and 3s, which are the scores that matter. The export draws evenly across the AI's levels
(without telling you which is which), then shuffles.
"""
from __future__ import annotations

import argparse
import random
import re
import shutil
import sys
import textwrap
from difflib import SequenceMatcher

import numpy as np
import pandas as pd

from copilot.analysis import classify as clf
from copilot.store import db

DIRECTIONS = {"deterioration", "improvement", "neutral"}
DIR_SHORTHAND = {"d": "deterioration", "i": "improvement", "n": "neutral", "-": "deterioration",
                 "+": "improvement", "0": "neutral"}
EXPORT_COLS = ["change_id", "company", "filing", "section", "change_type", "text_before", "text_after",
               "my_materiality", "my_direction", "notes"]


def export(con, n: int, out: str, seed: int = 7) -> pd.DataFrame:
    df = con.execute("""
        SELECT c.change_id, f.ticker AS company, f.form || ' ' || strftime(f.report_date, '%Y-%m-%d') AS filing,
               c.section, c.change_type, c.text_before, c.text_after, l.materiality AS ai_materiality
        FROM change_labels l
        JOIN filing_changes c USING (change_id)
        JOIN filings f ON f.accession_no = c.accession_no
        LEFT JOIN human_labels h USING (change_id)
        WHERE l.prompt_version = ? AND h.change_id IS NULL
    """, [clf.PROMPT_VERSION]).df()
    if df.empty:
        sys.exit("No AI-labeled changes to export yet. Run scripts.analyze --classify first.")
    rng = random.Random(seed)
    per_level = max(1, n // 4)
    picked = []
    for level in range(4):
        ids = df.index[df["ai_materiality"] == level].tolist()
        rng.shuffle(ids)
        picked += ids[:per_level]
    rest = [i for i in df.index if i not in set(picked)]  # top up if some levels were thin
    rng.shuffle(rest)
    picked += rest[:max(0, n - len(picked))]
    rng.shuffle(picked)
    sample = df.loc[picked].copy()
    sample["my_materiality"], sample["my_direction"], sample["notes"] = "", "", ""
    sample = sample[EXPORT_COLS]              # AI fields are dropped here
    sample.to_csv(out, index=False, encoding="utf-8-sig")  # utf-8-sig so Excel shows quotes correctly
    return sample


def _parse_scores(path: str) -> tuple[pd.DataFrame, list[str]]:
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    rows, problems = [], []
    for r in raw.itertuples():
        m, d = r.my_materiality.strip(), r.my_direction.strip().lower()
        if not m and not d:
            continue                                   # not scored yet: skip silently
        d = DIR_SHORTHAND.get(d, d)
        if m not in {"0", "1", "2", "3"} or d not in DIRECTIONS:
            problems.append(f"{r.change_id}: materiality={m!r} direction={r.my_direction!r}")
            continue
        rows.append({"change_id": r.change_id, "materiality": int(m), "direction": d, "notes": r.notes})
    return pd.DataFrame(rows), problems


def weighted_kappa(a: np.ndarray, b: np.ndarray, k: int = 4) -> float:
    """Quadratic-weighted Cohen's kappa: agreement beyond chance, where a 0-vs-3 disagreement
    counts far more than 1-vs-2. 1 = perfect, 0 = chance level."""
    obs = np.zeros((k, k))
    for x, y in zip(a, b):
        obs[x, y] += 1
    obs /= obs.sum()
    exp = np.outer(obs.sum(axis=1), obs.sum(axis=0))
    w = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
    denom = (w * exp).sum()
    return float(1 - (w * obs).sum() / denom) if denom else float("nan")


def import_scores(con, path: str) -> int:
    """Read a scored CSV into human_labels. Returns how many rows were stored."""
    human, problems = _parse_scores(path)
    for p in problems:
        print(f"  skipped (couldn't read): {p}")
    if human.empty:
        sys.exit("No scored rows found. Fill in my_materiality (0-3) and my_direction, then save as CSV.")
    con.executemany("INSERT OR REPLACE INTO human_labels (change_id, materiality, direction, notes) VALUES (?,?,?,?)",
                    human[["change_id", "materiality", "direction", "notes"]].values.tolist())
    return len(human)


def _check_scores_match_database(con) -> None:
    """Stop with a clear message when scores were loaded into a database that doesn't contain the
    scored changes, which happens when the project folder is missing its store/ database."""
    n_changes = con.execute("SELECT count(*) FROM filing_changes").fetchone()[0]
    n_matched = con.execute("""SELECT count(*) FROM human_labels h
                               JOIN filing_changes c USING (change_id)""").fetchone()[0]
    if n_changes == 0:
        path = con.execute("SELECT path FROM duckdb_databases() WHERE database_name = current_database()").fetchone()[0]
        sys.exit(f"This database has no filings in it ({path}).\n"
                 "If you moved the project, copy your old store/ folder into this one.")
    if n_matched == 0:
        sys.exit("None of your scored changes exist in this database. Is this the database the "
                 "CSV was exported from?")


def _joined(con, version: str, since: str | None = None) -> pd.DataFrame:
    """Human scores joined to one prompt version's AI labels. `since` keeps only human scores
    recorded on or after that date, so a prompt can be judged on changes it wasn't tuned on."""
    since_clause = "AND h.labeled_at >= CAST(? AS TIMESTAMP)" if since else ""
    return con.execute(f"""
        SELECT h.change_id, h.materiality AS human, l.materiality AS ai,
               h.direction AS human_dir, l.direction AS ai_dir, l.rationale, c.section,
               coalesce(nullif(c.text_after, ''), c.text_before) AS text
        FROM human_labels h JOIN change_labels l USING (change_id) JOIN filing_changes c USING (change_id)
        WHERE l.prompt_version = ? {since_clause}""", [version] + ([since] if since else [])).df()


def agreement(both: pd.DataFrame) -> dict:
    h, a = both["human"].to_numpy(), both["ai"].to_numpy()
    return {
        "n": len(both),
        "exact": float((h == a).mean()),
        "within_one": float((abs(h - a) <= 1).mean()),
        "kappa": weighted_kappa(h, a),
        "direction": float((both["human_dir"] == both["ai_dir"]).mean()),
        "ai_minus_human": float((a - h).mean()),
        "material_precision": float(((a >= 2) & (h >= 2)).sum() / max(1, (a >= 2).sum())),
        "material_recall": float(((a >= 2) & (h >= 2)).sum() / max(1, (h >= 2).sum())),
    }


def score(con, path: str | None = None, version: str | None = None, since: str | None = None) -> dict:
    if path:
        import_scores(con, path)
    version = version or clf.PROMPT_VERSION
    _check_scores_match_database(con)
    both = _joined(con, version, since)
    if both.empty:
        sys.exit(f"None of your scored changes have a {version} label yet. Run: python -m scripts.labels relabel")
    res = agreement(both)
    h, a = both["human"].to_numpy(), both["ai"].to_numpy()
    scored = con.execute("SELECT count(*) FROM human_labels").fetchone()[0]
    print(f"\n  {res['n']} changes scored by both you and the AI ({version})"
          + (f", human scores since {since}" if since else ""))
    if res["n"] < scored and not since:
        print(f"  ({scored - res['n']} of your {scored} scored changes have no {version} label;"
              f" run `python -m scripts.labels relabel` to include them)")
    print(f"  Exact materiality agreement:   {res['exact']:.0%}")
    print(f"  Within one point:              {res['within_one']:.0%}")
    print(f"  Weighted kappa:                {res['kappa']:.2f}   (0 = chance, 1 = perfect)")
    print(f"  Direction agreement:           {res['direction']:.0%}")
    bias = res["ai_minus_human"]
    print(f"  AI scores {abs(bias):.2f} points {'higher' if bias > 0 else 'lower'} than you on average")
    print(f"  Of changes the AI calls material (2+), you agree on {res['material_precision']:.0%}")
    print(f"  Of changes you call material (2+), the AI catches {res['material_recall']:.0%}")
    print("\n  Confusion matrix (rows = you, columns = AI):")
    cm = pd.crosstab(both["human"], both["ai"]).reindex(index=range(4), columns=range(4), fill_value=0)
    print("  " + cm.to_string().replace("\n", "\n  "))
    worst = both.assign(gap=abs(h - a)).sort_values("gap", ascending=False).head(5)
    print("\n  Biggest disagreements:")
    for r in worst.itertuples():
        if r.gap == 0:
            break
        print(f"    you {r.human} vs AI {r.ai}  [{r.section}]  {r.text[:110]}...")
        print(f"      AI's reason: {r.rationale}")
    return res


def compare(con, since: str | None = None, versions: list[str] | None = None) -> pd.DataFrame:
    """Every prompt version side by side, on only the changes ALL of them labeled. Comparing
    versions on different changes mixes up 'better prompt' with 'easier filings'."""
    versions = [v for (v,) in con.execute("""SELECT DISTINCT l.prompt_version FROM change_labels l
                                             JOIN human_labels h USING (change_id) ORDER BY 1""").fetchall()
                if not versions or v in versions]
    frames = {v: _joined(con, v, since) for v in versions}
    shared = set.intersection(*(set(f["change_id"]) for f in frames.values())) if frames else set()
    if not shared:
        sys.exit("No scored change has labels from every prompt version. Run `relabel` with each version.")
    rows = []
    for v, f in frames.items():
        r = agreement(f[f["change_id"].isin(shared)])
        rows.append({"version": v, **r})
    table = pd.DataFrame(rows).set_index("version")
    print(f"\n  {len(shared)} changes labeled by every version" + (f" (human scores since {since})" if since else ""))
    show = table.assign(**{c: table[c].map("{:.0%}".format) for c in
                           ["exact", "within_one", "direction", "material_precision", "material_recall"]})
    show["kappa"] = table["kappa"].map("{:.2f}".format)
    show["ai_minus_human"] = table["ai_minus_human"].map("{:+.2f}".format)
    print("  " + show.drop(columns="n").rename(columns={
        "within_one": "within 1", "ai_minus_human": "bias", "material_precision": "precision",
        "material_recall": "recall"}).to_string().replace("\n", "\n  "))
    aligned = {v: f[f["change_id"].isin(shared)].set_index("change_id").sort_index() for v, f in frames.items()}
    _print_significance(aligned, versions)
    return table


BOOTSTRAP_REPS = 2000


def paired_bootstrap(base: pd.DataFrame, other: pd.DataFrame, metric, reps: int = BOOTSTRAP_REPS,
                     seed: int = 0) -> tuple[float, float, float]:
    """Difference metric(other) - metric(base) on the same changes, with a 90% interval.

    Resamples CHANGES (with replacement) and recomputes both versions on each resample, so the
    interval shows how much the difference depends on which changes happened to be scored. If it
    includes 0, the difference could be luck: a few changes going the other way would erase it.
    """
    import numpy as np
    rng = np.random.default_rng(seed)
    n = len(base)
    diffs = []
    for _ in range(reps):
        idx = rng.integers(0, n, n)
        diffs.append(metric(other.iloc[idx]) - metric(base.iloc[idx]))
    lo, hi = np.percentile(diffs, [5, 95])
    return metric(other) - metric(base), float(lo), float(hi)


def sign_test(gained: int, lost: int) -> float:
    """Two-sided exact sign test (McNemar's test for paired yes/no outcomes): of the changes where
    two versions disagree, how likely is a split at least this uneven if each disagreement were a
    coin flip? 2 gained vs 0 lost -> 50%; 8 vs 1 -> 4%."""
    from math import comb
    n, k = gained + lost, min(gained, lost)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def _recall(df):
    m = df["human"] >= 2
    return float(((df["ai"] >= 2) & m).sum() / max(1, m.sum()))


def _precision(df):
    f = df["ai"] >= 2
    return float(((df["human"] >= 2) & f).sum() / max(1, f.sum()))


def _kappa(df):
    return weighted_kappa(df["human"].to_numpy(), df["ai"].to_numpy())


def _print_significance(aligned: dict, versions: list[str]) -> None:
    base_v = versions[0]
    base = aligned[base_v]
    n_material = int((base["human"] >= 2).sum())
    print(f"\n  You rated {n_material} of these changes material (2+), so ONE change caught or missed "
          f"moves recall by {100 / max(1, n_material):.0f} points.")
    for v in versions[1:]:
        other = aligned[v]
        gained = int(((other["ai"] >= 2) & (base["ai"] < 2) & (base["human"] >= 2)).sum())
        lost = int(((other["ai"] < 2) & (base["ai"] >= 2) & (base["human"] >= 2)).sum())
        p = sign_test(gained, lost)
        print(f"\n  {v} vs {base_v}: catches {gained} material change(s) {base_v} missed, "
              f"misses {lost} that it caught.")
        print(f"    If the two versions were equally good, a split at least this lopsided would happen "
              f"{p:.0%} of the time" + (" -> could be chance." if p > 0.05 else " -> unlikely to be chance."))
        for name, fn, fmt in (("recall", _recall, "{:+.0%}"), ("precision", _precision, "{:+.0%}"),
                              ("kappa", _kappa, "{:+.2f}")):
            d, lo, hi = paired_bootstrap(base, other, fn)
            print(f"    {name:9} {fmt.format(d):>6}   90% range {fmt.format(lo)} to {fmt.format(hi)}")
    print("\n  The 90% ranges only cover WHICH changes were scored. They can't see that the AI answers differently"
          "\n  on every run, so a range excluding 0 does NOT mean a difference is real. Compare against a repeat"
          "\n  run of the same prompt (relabel --sample 2): a gap no bigger than that one is noise.")
    for rep_v in [v for v in aligned if "#s" in v]:
        parent = rep_v.split("#s")[0]
        if parent in aligned:              # a repeat run vs its own original: same prompt, so pure noise
            a, b = aligned[parent], aligned[rep_v]
            nb = int((((a["ai"] >= 2) != (b["ai"] >= 2)) & (a["human"] >= 2)).sum())
            print(f"  Noise floor: {rep_v} and {parent} (same prompt) disagree on {nb} material change(s).")


def relabel(con, version: str | None = None, yes: bool = False, llm=None, model: str | None = None,
            overwrite: bool = False, sample: int = 0) -> int:
    """Label every human-scored change with a prompt version (default: current) that hasn't labeled it yet.
    This is what makes a fair comparison possible: same changes, different prompts."""
    version = version or clf.PROMPT_VERSION
    if version not in clf.PROMPTS:
        sys.exit(f"Unknown prompt version {version!r}. Known: {', '.join(clf.PROMPTS)}")
    prompt = clf.PROMPTS[version]
    if model:
        # A different model gets its own label name (classify-v4@claude-sonnet-5-5), so its labels sit
        # beside the default model's instead of overwriting them, and `compare` shows both.
        version = f"{version}@{model}"
    if sample:
        # An independent repeat of the same prompt (classify-v5#s2). Comparing it with the original
        # run shows the noise floor: how much two runs of the SAME prompt disagree.
        version = f"{version}#s{sample}"
    if not con.execute("SELECT count(*) FROM human_labels").fetchone()[0]:
        sys.exit("No scores loaded yet. First run: python -m scripts.labels score labels_scored.csv")
    _check_scores_match_database(con)
    df = con.execute("""
        SELECT c.* FROM human_labels h JOIN filing_changes c USING (change_id)
        LEFT JOIN change_labels l ON l.change_id = c.change_id AND l.prompt_version = ?
        WHERE l.change_id IS NULL OR ?""", [version, overwrite]).df()
    if df.empty:
        print(f"  All scored changes already have a {version} label.")
        return 0
    inputs = [clf.ChangeInput(r.change_id, r.section, r.change_type, r.text_before or "", r.text_after or "",
                              getattr(r, "counterpart", None) or "")
              for r in df.itertuples()]
    print(f"  {len(inputs)} scored changes to label with {version}, "
          f"about {clf.estimate_tokens(inputs):,} input tokens.")
    if not yes and input("  Proceed? [y/N] ").strip().lower() != "y":
        return 0
    if llm is None:
        from copilot.analysis.llm import AnthropicLLM
        llm = AnthropicLLM(**({"model": model} if model else {}), sample=sample)
    labels, failures = clf.classify(inputs, llm, system=prompt)
    db.save_labels(con, labels, getattr(llm, "model", "unknown"), version)
    print(f"  Labeled {len(labels)}, failed {len(failures)}.")
    return len(labels)


RED, GREEN, BOLD, DIM, RESET = "\033[31m", "\033[32m", "\033[1m", "\033[2m", "\033[0m"
RUBRIC = """  Materiality: 0 = noise   1 = routine   2 = worth a note in a memo   3 = significant
  Direction:   d = deterioration   i = improvement   n = neutral
  Type both, e.g. "2d" or "0n".   s = skip   b = back   ? = this help   q = save and quit"""


def word_diff(before: str, after: str, color: bool = True) -> str:
    """The after-text with removed words in red [-like this-] and added words in green {+like this+}."""
    a, b = before.split(), after.split()
    out = []
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            out.append(" ".join(a[i1:i2]))
            continue
        if i2 > i1:
            gone = " ".join(a[i1:i2])
            out.append(f"{RED}[-{gone}-]{RESET}" if color else f"[-{gone}-]")
        if j2 > j1:
            added = " ".join(b[j1:j2])
            out.append(f"{GREEN}{{+{added}+}}{RESET}" if color else f"{{+{added}+}}")
    return " ".join(out)


def parse_answer(text: str) -> tuple[int, str] | None:
    """'2d', '2 d', '0N', '3-' -> (materiality, direction). None if unreadable."""
    m = re.fullmatch(r"\s*([0-3])\s*([dinDIN+\-0])\s*", text)
    if not m:
        return None
    return int(m.group(1)), DIR_SHORTHAND[m.group(2).lower()]


def _wrap(text: str, width: int) -> str:
    return "\n".join(textwrap.wrap(text, width=width, initial_indent="    ", subsequent_indent="    "))


def review(path: str, input_fn=input, color: bool = True) -> int:
    """Score unscored rows one at a time. Saves after every answer, so you can quit any time."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    todo = [i for i in df.index if not df.at[i, "my_materiality"].strip()]
    width = min(110, shutil.get_terminal_size((100, 20)).columns - 4)
    print(f"\n{len(df) - len(todo)} of {len(df)} already scored. {len(todo)} to go.\n{RUBRIC}")
    done, k = 0, 0
    while k < len(todo):
        i = todo[k]
        r = df.loc[i]
        print(f"\n{'=' * width}\n{BOLD if color else ''}[{len(df) - len(todo) + k + 1}/{len(df)}]  "
              f"{r.company}  {r.filing}  {r.section}  ({r.change_type}){RESET if color else ''}")
        if r.change_type == "modified":
            print(_wrap(word_diff(r.text_before, r.text_after, color), width))
        elif r.change_type == "added":
            print(f"  {GREEN if color else ''}ADDED:{RESET if color else ''}\n" + _wrap(r.text_after, width))
        else:
            print(f"  {RED if color else ''}DELETED:{RESET if color else ''}\n" + _wrap(r.text_before, width))
        ans = input_fn("\n  Your score> ").strip().lower()
        if ans == "q":
            break
        if ans == "?":
            print(RUBRIC)
            continue
        if ans == "s":
            k += 1
            continue
        if ans == "b":
            k = max(0, k - 1)
            continue
        parsed = parse_answer(ans)
        if not parsed:
            print('  Not understood. Type a score and direction like "2d", or ? for help.')
            continue
        df.at[i, "my_materiality"], df.at[i, "my_direction"] = str(parsed[0]), parsed[1]
        df.to_csv(path, index=False, encoding="utf-8-sig")      # save every answer
        done += 1
        k += 1
    left = sum(1 for i in df.index if not df.at[i, "my_materiality"].strip())
    print(f"\nSaved. Scored {done} this session; {left} left. "
          + ("Run: python -m scripts.labels score" if left == 0 else "Run review again to continue."))
    return done


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--n", type=int, default=60)
    e.add_argument("--out", default="labels_to_score.csv")
    rv = sub.add_parser("review")
    rv.add_argument("file", nargs="?", default="labels_to_score.csv")
    rv.add_argument("--no-color", action="store_true")
    s = sub.add_parser("score")
    s.add_argument("file", nargs="?", default="labels_to_score.csv")
    s.add_argument("--version", help="prompt version to score (default: the current one)")
    s.add_argument("--since", help="only human scores recorded on/after this date, e.g. 2026-10-05")
    c = sub.add_parser("compare")
    c.add_argument("--since", help="only human scores recorded on/after this date")
    c.add_argument("--versions", nargs="+", help="e.g. classify-v3 classify-v4 (default: all)")
    r = sub.add_parser("relabel")
    r.add_argument("--version", help="prompt version to run (default: the current one)")
    r.add_argument("--model", help="run with a different model, e.g. claude-sonnet-5-5; labels are kept separately")
    r.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    r.add_argument("--overwrite", action="store_true",
                   help="re-label changes that already have a label for this version")
    r.add_argument("--sample", type=int, default=0,
                   help="an independent repeat run (2, 3, ...) of the same prompt, to measure run-to-run noise")
    args = p.parse_args()
    if args.cmd == "review":
        review(args.file, color=not args.no_color)
        return
    con = db.connect()
    if args.cmd == "export":
        sample = export(con, args.n, args.out)
        print(f"Wrote {len(sample)} changes to {args.out}. Score them with:")
        print("  python -m scripts.labels review")
    elif args.cmd == "relabel":
        relabel(con, version=args.version, yes=args.yes, model=args.model, overwrite=args.overwrite,
                sample=args.sample)
    elif args.cmd == "compare":
        compare(con, since=args.since, versions=args.versions)
    else:
        import os
        score(con, args.file if os.path.exists(args.file) else None, version=args.version, since=args.since)


if __name__ == "__main__":
    main()
