"""Coverage test: ingest a broad set of companies, run the health check on each, and measure how
many the system handles. Free (no AI); takes a while because the SEC limits download speed.

    python -m scripts.coverage                       # all companies in eval/coverage_companies.json
    python -m scripts.coverage --only Insurers REITs # some industries
    python -m scripts.coverage --check-only          # re-check what's already loaded, no downloads

Each company is processed on its own, so one failure doesn't stop the run, and companies already
loaded are skipped (re-running continues where it stopped; --refresh redoes them).
Per company the result is:
  OK      no FAIL (warnings allowed: they mean "look", not "wrong")
  FAIL    at least one health-check FAIL: its text or numbers can't be fully trusted
  ERROR   ingesting or analysing crashed
The report groups failures by check, because the point is to find the most common CAUSES: one fix
for a cause shared by six companies is worth more than six one-off fixes.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime

from copilot import config

COMPANIES = config.ROOT / "eval" / "coverage_companies.json"
REPORT = config.ROOT / "eval" / "coverage_report.md"


def load_companies(path=COMPANIES, only=None) -> dict[str, list[str]]:
    data = json.loads(path.read_text())
    groups = {k: v for k, v in data.items() if not k.startswith("_")}
    if only:
        groups = {k: v for k, v in groups.items() if any(o.lower() in k.lower() for o in only)}
    return groups


def _run(args: list[str]) -> tuple[bool, str]:
    p = subprocess.run([sys.executable, "-m", *args], capture_output=True, text=True, cwd=config.ROOT)
    tail = (p.stderr or p.stdout).strip().splitlines()[-1:] if p.returncode else []
    return p.returncode == 0, tail[0][:200] if tail else ""


def classify(report) -> tuple[str, list[str], list[str]]:
    """(status, failing check names, warning check names) for one company's health report."""
    fails = [check for _, status, check, _ in report.rows if status == "FAIL"]
    warns = [check for _, status, check, _ in report.rows if status == "WARN"]
    return ("FAIL" if fails else "OK"), fails, warns


def summarize(results: dict) -> str:
    """results: {ticker: {"industry", "status", "fails", "warns", "error"}} -> markdown report."""
    n = len(results)
    by_status = Counter(r["status"] for r in results.values())
    lines = [f"# Coverage test, {datetime.now():%Y-%m-%d %H:%M}", "",
             f"**{by_status['OK']} of {n} companies OK** ({by_status['OK'] / max(1, n):.0%}), "
             f"{by_status['FAIL']} with a health-check failure, {by_status['ERROR']} crashed while loading.", "",
             "OK means no FAIL; warnings are allowed (they mean look, not wrong).", "",
             "## By industry", "", "| Industry | OK | FAIL | ERROR | Companies |", "|---|---|---|---|---|"]
    industries = defaultdict(list)
    for t, r in results.items():
        industries[r["industry"]].append((t, r))
    for ind, rows in industries.items():
        c = Counter(r["status"] for _, r in rows)
        names = ", ".join(f"{t}" + ("" if r["status"] == "OK" else f" ({r['status']})") for t, r in rows)
        lines.append(f"| {ind} | {c['OK']} | {c['FAIL']} | {c['ERROR']} | {names} |")
    causes = Counter(f for r in results.values() for f in set(r["fails"]))
    if causes:
        lines += ["", "## Most common failures (fix these first)", "", "| Check that failed | Companies |", "|---|---|"]
        for check, count in causes.most_common():
            who = ", ".join(t for t, r in results.items() if check in r["fails"])
            lines.append(f"| {check} | {count}: {who} |")
    errors = {t: r["error"] for t, r in results.items() if r["status"] == "ERROR"}
    if errors:
        lines += ["", "## Crashed while loading", ""] + [f"- **{t}**: {e}" for t, e in errors.items()]
    warns = Counter(w for r in results.values() for w in set(r["warns"]))
    if warns:
        lines += ["", "## Warnings (worth a look)", ""] + [f"- {w}: {c}" for w, c in warns.most_common()]
    return "\n".join(lines) + "\n"


def main() -> None:
    from scripts.check_company import run as health_check
    from copilot.store import db
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="+", help="industries to include (part of the name is enough)")
    p.add_argument("--check-only", action="store_true", help="no downloads: check what's already loaded")
    p.add_argument("--refresh", action="store_true", help="re-ingest companies that are already loaded")
    p.add_argument("--start", default="2024-01-01")
    p.add_argument("--max-filings", type=int, default=8)
    args = p.parse_args()
    groups = load_companies(only=args.only)
    total = sum(len(v) for v in groups.values())
    results, i = {}, 0
    for industry, tickers in groups.items():
        for t in tickers:
            i += 1
            print(f"[{i}/{total}] {t} ({industry})", end=" ", flush=True)
            r = {"industry": industry, "status": "OK", "fails": [], "warns": [], "error": ""}
            con = db.connect()
            loaded = db.has_financials(con, t) and con.execute(
                "SELECT count(*) FROM filings WHERE ticker = ? AND form IN ('10-K','10-Q')", [t]).fetchone()[0] > 0
            con.close()
            if not args.check_only and (args.refresh or not loaded):
                ok, err = _run(["scripts.ingest", t, "--start", args.start, "--max-filings", str(args.max_filings)])
                if ok:
                    ok, err = _run(["scripts.analyze", t])
                if not ok:
                    r.update(status="ERROR", error=err or "crashed")
                    results[t] = r
                    print("ERROR")
                    continue
            con = db.connect()
            try:
                (report,) = health_check(con, [t])
                r["status"], r["fails"], r["warns"] = classify(report)
            except Exception as e:                 # a broken check is itself a finding
                r.update(status="ERROR", error=f"health check: {e}")
            finally:
                con.close()
            results[t] = r
            print(r["status"] + (f": {', '.join(r['fails'][:2])}" if r["fails"] else ""))
    text = summarize(results)
    REPORT.write_text(text)
    print("\n" + text)
    print(f"Saved to {REPORT}")


if __name__ == "__main__":
    main()
