"""Load the companies used to test search, with several years of filings each.

    python -m scripts.rag_testbed                  # 22 'core' companies across 11 industries
    python -m scripts.rag_testbed --tier full      # all 47
    python -m scripts.rag_testbed --check-only     # no downloads: report what's loaded
    python -m scripts.rag_testbed --only Banks     # some industries only

Companies come from eval/rag_companies.json. Each is downloaded from --start (default 2022, so
about four years: ~16 quarterly and annual reports) unless it's already loaded that far back, so
the command can be re-run after an interruption and only fetches what's missing. One company
failing doesn't stop the rest. Prices are skipped: search tests don't use them.

Then generate questions and compare search modes on them:

    python -m scripts.gen_questions --per-company 30
    python -m scripts.rag_eval --questions eval/rag_generated.json --compare --embedder st
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import date

from copilot import config
from copilot.store import db
import subprocess
import sys

COMPANIES = config.ROOT / "eval" / "rag_companies.json"


def run_ingest(ticker: str, start: str) -> tuple[bool, str]:
    """(ok, reason). ingest prints "TICKER: FAILED - reason" when a company fails; that line is
    the useful one, so it's what's reported."""
    p = subprocess.run([sys.executable, "-m", "scripts.ingest", ticker, "--start", start, "--no-prices"],
                       capture_output=True, text=True, cwd=config.ROOT)
    out = (p.stdout or "") + (p.stderr or "")
    reason = next((ln.split("FAILED - ", 1)[1] for ln in out.splitlines() if "FAILED - " in ln), "")
    if p.returncode and not reason:
        reason = (out.strip().splitlines() or ["crashed"])[-1]
    return p.returncode == 0, reason[:160]


def load(tier: str = "core", only: list[str] | None = None) -> dict[str, list[str]]:
    """{industry: [tickers]}; 'full' includes 'core'."""
    data = json.loads(COMPANIES.read_text())
    tiers = ["core"] if tier == "core" else ["core", "full"]
    groups: dict[str, list[str]] = {}
    for t in tiers:
        for industry, tickers in data[t].items():
            groups.setdefault(industry, []).extend(tickers)
    if only:
        groups = {k: v for k, v in groups.items() if any(o.lower() in k.lower() for o in only)}
    return groups


def loaded_since(con, ticker: str) -> tuple[int, date | None, date | None]:
    """(number of 10-K/10-Q filings with text, earliest period, latest period) for a company."""
    n, lo, hi = con.execute("""
        SELECT count(DISTINCT f.accession_no), min(f.report_date), max(f.report_date)
        FROM filings f JOIN sections s USING (accession_no)
        WHERE f.ticker = ? AND f.form IN ('10-K', '10-Q')""", [ticker]).fetchone()
    return n, lo, hi


def covers(lo, start: date) -> bool:
    """Loaded far enough back: the earliest period is within about a quarter of the start."""
    return lo is not None and (lo - start).days <= 120


def report(con, groups: dict[str, list[str]], errors: dict[str, str]) -> None:
    print(f"\n{'company':8}{'industry':22}{'filings':>8}  {'periods':25}{'parse warnings':>15}")
    total = 0
    for industry, tickers in groups.items():
        for t in tickers:
            n, lo, hi = loaded_since(con, t)
            warns = con.execute("""SELECT count(*) FROM parse_warnings w JOIN filings f USING (accession_no)
                                   WHERE f.ticker = ?""", [t]).fetchone()[0]
            span = f"{lo} to {hi}" if n else ("ERROR: " + errors[t] if t in errors else "not loaded")
            print(f"{t:8}{industry:22}{n:>8}  {span:25}{warns:>15}")
            total += n
    print(f"\n{total} filings with text across {sum(map(len, groups.values()))} companies.")
    if errors:
        print(f"{len(errors)} failed: {', '.join(errors)}. Re-run to retry them; the rest are kept.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tier", choices=("core", "full"), default="core")
    p.add_argument("--only", nargs="+", help="industries to include (part of the name is enough)")
    p.add_argument("--start", default="2022-01-01", help="earliest filing date to download")
    p.add_argument("--check-only", action="store_true", help="no downloads: report what's loaded")
    p.add_argument("--refresh", action="store_true", help="re-download companies already loaded")
    args = p.parse_args()

    start = date.fromisoformat(args.start)
    groups = load(args.tier, args.only)
    tickers = [t for ts in groups.values() for t in ts]
    errors: dict[str, str] = {}
    if not args.check_only:
        try:                 # fail once, clearly, instead of once per company
            config.sec_user_agent()
        except RuntimeError as e:
            raise SystemExit(f"{e}\nCopy your .env into this folder, or add the line to it, then re-run.")
        con = db.connect()
        todo = [t for t in tickers if args.refresh or not covers(loaded_since(con, t)[1], start)]
        con.close()        # each ingest runs in its own process and opens the database itself
        print(f"{len(tickers)} companies; {len(tickers) - len(todo)} already loaded since {start}, "
              f"{len(todo)} to download.")
        t0 = time.time()
        for i, t in enumerate(todo, 1):
            print(f"[{i}/{len(todo)}] {t} ...", end=" ", flush=True)
            ok, err = run_ingest(t, args.start)
            if ok:   # double-check that filings with text actually arrived
                with db.connect() as con:
                    if loaded_since(con, t)[0] == 0:
                        ok, err = False, "no filings with text were loaded"
            print("ok" if ok else f"ERROR: {err}")
            if not ok:
                errors[t] = err or "crashed"
            elapsed = time.time() - t0
            if ok and i < len(todo):
                print(f"         about {elapsed / i * (len(todo) - i) / 60:.0f} min left", flush=True)
    report(db.connect(), groups, errors)
    print("\nNext:\n  python -m scripts.gen_questions --per-company 30\n"
          "  python -m scripts.rag_eval --questions eval/rag_generated.json --compare --embedder st")


if __name__ == "__main__":
    main()
