"""Measure the 12% rule that decides which tables are number tables (written out as rows) and
which are text tables (flattened into lines), on real filings from your download cache.

    python -m scripts.table_threshold                 # five varied companies' latest 10-K
    python -m scripts.table_threshold AAPL JPM        # chosen companies

A safe threshold shows two groups with few tables near 12%. The tables closest to the line are
listed: check them by eye, and count how many the rule gets wrong.
"""
from __future__ import annotations

import argparse

from bs4 import BeautifulSoup

from copilot.data.edgar import Edgar
from copilot.data.http import SecClient

BUCKETS = [(0, .05), (.05, .08), (.08, .12), (.12, .16), (.16, .25), (.25, 1.01)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tickers", nargs="*", default=["AAPL", "JPM", "XOM", "PFE", "NFLX"])
    args = p.parse_args()
    ed, rows = Edgar(SecClient()), []
    for t in args.tickers:
        filings = ed.filings(t.upper(), forms=("10-K",))
        if not filings:
            print(f"{t}: no 10-K found")
            continue
        soup = BeautifulSoup(ed.document(filings[-1]), "lxml")
        for tab in soup.find_all("table"):
            if tab.find("table"):
                continue
            text = tab.get_text(" ", strip=True)
            d, l = sum(c.isdigit() for c in text), sum(c.isalpha() for c in text)
            if d + l >= 20:
                rows.append((d / (d + l), t.upper(), text[:100]))
    print(f"{len(rows)} tables")
    for lo, hi in BUCKETS:
        n = sum(lo <= s < hi for s, _, _ in rows)
        print(f"  {lo:4.0%}-{hi:4.0%} digits: {n:4} {'#' * min(60, n // 3)}")
    print("\nClosest to the 12% line:")
    for s, t, text in sorted(rows, key=lambda r: abs(r[0] - .12))[:15]:
        print(f"  {s:4.0%}  {'number table' if s > .12 else 'text table  '}  {t:5} {text}")


if __name__ == "__main__":
    main()
