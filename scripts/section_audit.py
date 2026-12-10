"""Measure how accurately filings are split into sections, against the original documents.

    python -m scripts.section_audit export              # writes section_audit.csv (about 40 rows)
    python -m scripts.section_audit export --n 6        # fewer filings, quicker
    # fill in start_ok / end_ok (y or n) for each row, save as CSV
    python -m scripts.section_audit score section_audit.csv

The health check (scripts.check_company) catches big failures: missing, tiny, overlapping or
run-on sections. It can't see a boundary that is off by a few paragraphs. Only a comparison with
the filing itself can, and this tool turns that comparison into a number.

For each row: open the url, search (Cmd+F) for the start of `first_paragraph`, then for
`last_paragraph`.
  start_ok = y  if first_paragraph is the first paragraph of that section in the filing
                (just after its heading; a sub-heading such as "Overview" counts as the start)
  end_ok   = y  if last_paragraph is the last paragraph before the next section begins
                (nothing of this section is left out, nothing of the next one is included)
Free: no AI. Sampling is random but repeatable (--seed), stratified by company and form.
"""
from __future__ import annotations

import argparse
import random
import sys

import pandas as pd

from copilot import config
from copilot.store import db

KEY_SECTIONS = {
    "10-K": ["business", "risk_factors", "mdna", "financial_statements"],
    "10-Q": ["mdna", "financial_statements", "risk_factors"],
}
FILL = ["start_ok", "end_ok", "notes"]


def _short(text: str, n: int = 300) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[:n] + " ..."


def sample_filings(con, n: int, seed: int) -> pd.DataFrame:
    """About n filings: one 10-K and one 10-Q per company in turn, random years, until n."""
    f = con.execute("""SELECT accession_no, ticker, form, report_date, url FROM filings
                       WHERE form IN ('10-K', '10-Q') AND accession_no IN (SELECT DISTINCT accession_no FROM sections)
                       ORDER BY ticker, form, report_date""").df()
    if f.empty:
        sys.exit("No parsed 10-K/10-Q filings in the database. Run scripts.ingest first.")
    rng = random.Random(seed)
    pools = {k: g.index.tolist() for k, g in f.groupby(["ticker", "form"])}
    for v in pools.values():
        rng.shuffle(v)
    picked, keys = [], sorted(pools)
    while len(picked) < n and any(pools.values()):
        for k in keys:
            if pools[k] and len(picked) < n:
                picked.append(pools[k].pop())
    return f.loc[picked].sort_values(["ticker", "form", "report_date"])


def export(con, path: str, n: int, seed: int) -> int:
    rows = []
    for x in sample_filings(con, n, seed).itertuples():
        secs = db.load_sections(con, x.accession_no)
        for name in KEY_SECTIONS[x.form]:
            paras = secs.get(name, [])
            rows.append({"ticker": x.ticker, "form": x.form, "period": f"{x.report_date:%Y-%m-%d}",
                         "section": name, "accession_no": x.accession_no, "paragraphs": len(paras),
                         "chars": sum(len(p) for p in paras),
                         "first_paragraph": _short(paras[0]) if paras else "(section not found)",
                         "last_paragraph": _short(paras[-1]) if paras else "",
                         "url": x.url, "start_ok": "", "end_ok": "", "notes": ""})
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"Wrote {len(rows)} rows ({n} filings) to {path}.")
    print("For each row: open the url, Cmd+F the first and last paragraph, fill start_ok / end_ok with y or n.")
    return len(rows)


def _yes(v) -> bool | None:
    s = str(v).strip().lower()
    return True if s in ("y", "yes", "1", "true") else False if s in ("n", "no", "0", "false") else None


def score(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str).fillna("")
    df["start"], df["end"] = df["start_ok"].map(_yes), df["end_ok"].map(_yes)
    done = df[df["start"].notna() & df["end"].notna()].copy()
    if done.empty:
        sys.exit("No rows checked yet: fill start_ok and end_ok with y or n.")
    done["both"] = done["start"] & done["end"]
    print(f"\n  {len(done)} of {len(df)} rows checked "
          f"({done['accession_no'].nunique()} filings, {done['ticker'].nunique()} companies)")
    print(f"  Start correct:  {done['start'].mean():.0%}")
    print(f"  End correct:    {done['end'].mean():.0%}")
    print(f"  Both correct:   {done['both'].mean():.0%}   <- the headline number")
    k = int(done["both"].sum())
    lo, hi = _wilson(k, len(done))
    print(f"  90% range for 'both correct': {lo:.0%} to {hi:.0%} (wide when few rows are checked)")
    for col in ("section", "ticker", "form"):
        t = done.groupby(col)["both"].agg(["mean", "size"])
        print(f"\n  By {col}:")
        for name, r in t.iterrows():
            print(f"    {name:22} {r['mean']:>5.0%}  of {int(r['size'])}")
    bad = done[~done["both"]]
    if len(bad):
        print("\n  Wrong boundaries (inspect with: python check_sections.py <accession> <section>):")
        for r in bad.itertuples():
            which = " and ".join(w for w, ok in (("start", r.start), ("end", r.end)) if not ok)
            print(f"    {r.ticker} {r.form} {r.period} {r.section}: {which} wrong   {r.accession_no}"
                  + (f"   ({r.notes})" if r.notes else ""))
    return done


def _wilson(k: int, n: int, z: float = 1.645) -> tuple[float, float]:
    """90% confidence interval for a proportion; honest at small n, unlike +/- 2 standard errors."""
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return max(0.0, c - h), min(1.0, c + h)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--n", type=int, default=12, help="number of filings to sample (default 12, about 40 rows)")
    e.add_argument("--seed", type=int, default=1, help="change for a different random sample")
    e.add_argument("--out", default="section_audit.csv")
    s = sub.add_parser("score")
    s.add_argument("file", nargs="?", default="section_audit.csv")
    args = p.parse_args()
    if args.cmd == "export":
        export(db.connect(str(config.DB_PATH)), args.out, args.n, args.seed)
    else:
        score(args.file)


if __name__ == "__main__":
    main()
