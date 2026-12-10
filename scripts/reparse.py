"""Re-parse 10-K/10-Q filings from the downloaded copies in store/cache, after a parser fix.

    python -m scripts.reparse              # compare only: what would change, nothing is written
    python -m scripts.reparse JPM          # just these tickers
    python -m scripts.reparse --write      # save the new sections for the filings that changed

No SEC requests and no AI calls. A filing whose copy isn't in the cache, or whose 10-K needs the
annual report exhibit (EX-13), is skipped and listed; re-run scripts.ingest for those.
After --write, run `python -m scripts.analyze <TICKER>` (free, no AI) so the filing diffs are
rebuilt from the new sections.
"""
from __future__ import annotations

import argparse

from copilot import config
from copilot.data.http import DiskCache
from copilot.data.sections import parse_filing, sections_needing_annual_report
from copilot.store import db


def overlap(sections: dict[str, list[str]]) -> int:
    """Long paragraphs that appear in more than one section (tables excluded)."""
    where: dict[str, set] = {}
    for name, paras in sections.items():
        if name.endswith("_tables"):
            continue
        for p in paras:
            key = " ".join(p.split())
            if len(key) > 80:
                where.setdefault(key, set()).add(name)
    return sum(1 for v in where.values() if len(v) > 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tickers", nargs="*")
    ap.add_argument("--write", action="store_true", help="save the new sections for filings that changed")
    args = ap.parse_args()

    con = db.connect(str(config.DB_PATH))
    cache = DiskCache(config.CACHE_DIR)
    sql = "SELECT accession_no, ticker, form, report_date, url FROM filings WHERE form LIKE '10-%'"
    params: list = []
    if args.tickers:
        sql += f" AND ticker IN ({','.join('?' * len(args.tickers))})"
        params = [t.upper() for t in args.tickers]
    rows = con.execute(sql + " ORDER BY ticker, report_date", params).fetchall()

    changed, skipped = [], []
    for acc, ticker, form, date, url in rows:
        html = cache.get(url)
        if html is None:
            skipped.append(f"{ticker} {form} {date}: not in the cache")
            continue
        new = parse_filing(html, form)
        if form.startswith("10-K") and sections_needing_annual_report(new):
            skipped.append(f"{ticker} {form} {date}: needs the EX-13 annual report; re-run scripts.ingest")
            continue
        old = db.load_sections(con, acc, include_search_only=True)
        if old == new.sections:
            continue
        names = sorted(set(old) | set(new.sections))
        diffs = [f"{n} {len(old.get(n, []))}->{len(new.sections.get(n, []))}" for n in names
                 if old.get(n, []) != new.sections.get(n, [])]
        print(f"{ticker:5} {form:5} {date}  overlap {overlap(old):>4} -> {overlap(new.sections):<4}  " + ", ".join(diffs))
        changed.append((acc, new))

    print(f"\n{len(rows)} filings checked, {len(changed)} would change, {len(skipped)} skipped")
    for s in skipped:
        print("  skipped:", s)
    if not changed:
        return
    if args.write:
        for acc, new in changed:
            db.save_sections(con, acc, new)
        print(f"Saved {len(changed)} filings. Now run: python -m scripts.analyze <TICKER> (free, no AI)")
    else:
        print("Nothing written. Add --write to save these.")


if __name__ == "__main__":
    main()
