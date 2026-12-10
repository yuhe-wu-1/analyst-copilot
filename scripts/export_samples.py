"""Package the raw files needed to debug a company's parsing, from the local download cache.

    python -m scripts.export_samples JPM INTC NVDA
    python -m scripts.export_samples O --period 2025-03-31 2025-06-30    # also these specific filings

Writes samples.zip in the project folder with, for each company: its latest 10-K and latest 10-Q
exactly as downloaded from the SEC, and its XBRL financial data. Nothing is downloaded again.
Everything in it is public SEC data.
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

from copilot import config
from copilot.store import db


def _cache_index() -> dict[str, Path]:
    """URL -> cached body, from the cache's .meta.json files."""
    out = {}
    for meta in config.CACHE_DIR.glob("*/*.meta.json"):
        try:
            key = json.loads(meta.read_text())["key"]
        except (OSError, ValueError, KeyError):
            continue
        body = meta.with_name(meta.name.replace(".meta.json", ".body"))
        if body.exists():
            out[key] = body
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("tickers", nargs="+")
    p.add_argument("--period", nargs="+", default=[], help="also export filings for these period-end dates")
    args = p.parse_args()
    con = db.connect()
    index = _cache_index()
    out_path = config.ROOT / "samples.zip"
    manifest, missing = [], []
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as z:
        for t in [x.upper() for x in args.tickers]:
            cik = con.execute("SELECT cik FROM companies WHERE ticker = ?", [t]).fetchone()
            if not cik:
                missing.append(f"{t}: not in the database")
                continue
            wanted = [con.execute("""SELECT accession_no, report_date, url, form FROM filings WHERE ticker = ? AND form = ?
                                         ORDER BY report_date DESC LIMIT 1""", [t, f]).fetchone() for f in ("10-K", "10-Q")]
            wanted += con.execute(f"""SELECT accession_no, report_date, url, form FROM filings WHERE ticker = ?
                                      AND form IN ('10-K','10-Q') AND report_date IN ({','.join('?' * len(args.period)) or 'NULL'})""",
                                  [t, *args.period]).fetchall()
            seen = set()
            for row in wanted:
                if not row or row[0] in seen:
                    continue
                seen.add(row[0])
                form = row[3]
                folder = row[0].replace("-", "")
                docs = {url: path for url, path in index.items()
                        if f"/{folder}/" in url and url.lower().endswith((".htm", ".html"))}
                main = row[2] if row[2] in docs else max(docs, key=lambda u: docs[u].stat().st_size, default=None)
                if not main:
                    missing.append(f"{t} {form}: not in the download cache")
                    continue
                stem = f"{t}_{form}_{row[1]:%Y-%m-%d}"
                for url, path in docs.items():          # the main document, plus any downloaded exhibits (EX-13)
                    name = f"{stem}.htm" if url == main else f"{stem}__{url.rsplit('/', 1)[-1]}"
                    z.write(path, name)
                    manifest.append({"file": name, "ticker": t, "form": form, "accession_no": row[0], "url": url,
                                     "main": url == main})
            facts = [path for url, path in index.items() if f"companyfacts/CIK{int(cik[0]):010d}.json" in url]
            if facts:
                z.write(facts[0], f"{t}_companyfacts.json")
                manifest.append({"file": f"{t}_companyfacts.json", "ticker": t})
            else:
                missing.append(f"{t}: financial data not in the download cache")
        z.writestr("manifest.json", json.dumps(manifest, indent=1))
    for m in missing:
        print("  not found:", m)
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB, {len(manifest)} files). Upload it to the chat.")


if __name__ == "__main__":
    main()
