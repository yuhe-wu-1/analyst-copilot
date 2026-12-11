"""Market-risk numbers from bank filings, with change flags.

    python -m scripts.market_risk                      # JPM, BAC, C, WFC, GS, MS (those loaded)
    python -m scripts.market_risk JPM BAC

Reads every loaded 10-K and 10-Q's market-risk and MD&A sections, including the tables the parser
keeps as rows (run scripts.ingest with v30 or later), extracts VaR by risk type, rate
sensitivities, backtesting exceptions, loss days and VaR methodology, saves them to the
risk_metrics table, and writes reports/market_risk_YYYYMMDD.md (plus a CSV of every number with
its source). The report starts with extraction coverage per bank: layouts differ, so check any
bank whose filings yielded few numbers, and compare a few values with the filing.
"""
from __future__ import annotations

import argparse
import csv
from datetime import date
from pathlib import Path

import pandas as pd

from copilot.analysis import market_risk as MR
from copilot.store import db

BANKS = ["JPM", "BAC", "C", "WFC", "GS", "MS"]
RISK_ORDER = ["interest_rate", "fx", "equity", "commodity", "credit", "other", "diversification", "total"]


def extract_company(con, ticker: str) -> list[dict]:
    filings = con.execute("""SELECT accession_no, form, report_date FROM filings
                             WHERE ticker = ? AND form IN ('10-K', '10-Q') ORDER BY report_date""", [ticker]).fetchall()
    rows = []
    for accn, form, end in filings:
        secs = db.load_sections(con, accn, include_search_only=True)
        rows += MR.extract_filing(secs, end, accn, form, ticker)
    return rows


def report(per_bank: dict[str, list[dict]]) -> tuple[str, list[dict]]:
    lines = [f"# Market risk: {', '.join(per_bank)}", "",
             f"_Generated {date.today().isoformat()} from 10-K and 10-Q market-risk and MD&A sections. Numbers are "
             f"read from tables and standard sentences; check a few against the filing before relying on them._", "",
             "## Extraction coverage", "", "| Bank | Filings read | Filings with VaR | Sensitivity | Backtesting | Numbers |",
             "|---|---|---|---|---|---|"]
    all_flags = []
    for t, rows in per_bank.items():
        df = pd.DataFrame(rows)
        n = len({r["accession_no"] for r in rows})
        cnt = lambda m: df[df["metric"] == m]["accession_no"].nunique() if len(df) else 0  # noqa: E731
        lines.append(f"| {t} | {n} | {cnt('var')} | {cnt('nii_sensitivity') + cnt('eve_sensitivity')} | "
                     f"{cnt('backtest_exceptions')} | {len(rows)} |")
    lines += ["", "_'Filings read' counts filings with any number extracted. A bank with no VaR rows probably lays "
              "its table out differently, or puts it in a section the parser didn't recognise._", ""]
    for t, rows in per_bank.items():
        if not rows:
            lines += [f"## {t}", "", "Nothing extracted.", ""]
            continue
        s = MR.series(pd.DataFrame(rows))
        flags = MR.flag_changes(s)
        all_flags += flags
        lines += [f"## {t}", ""]
        var_all = s[(s["metric"] == "var") & (s["risk_type"] == "total")]
        for basis, var in sorted(var_all.groupby("basis"), key=lambda kv: -len(kv[1]))[:3]:
            name = f" [{basis}]" if basis else ""
            pivot = var.pivot_table(index="period_end", columns="stat", values="value", aggfunc="first").tail(8)
            lines += [f"Total VaR{name}, $ millions (latest 8 periods):", "", "| Period | " + " | ".join(pivot.columns) + " |",
                      "|---|" + "---|" * len(pivot.columns)]
            for d, r in pivot.iterrows():
                lines.append(f"| {pd.Timestamp(d):%Y-%m-%d} | " + " | ".join("-" if pd.isna(v) else f"{v:,.0f}" for v in r) + " |")
            lines.append("")
        if len(var_all):
            last = s[(s["metric"] == "var") & (s["period_end"] == var_all["period_end"].max()) & (s["basis"] == var_all["basis"].mode()[0])]
            by = last.pivot_table(index="risk_type", columns="stat", values="value", aggfunc="first")
            by = by.reindex([x for x in RISK_ORDER if x in by.index])
            lines += [f"VaR by risk type, period ended {var_all['period_end'].max():%Y-%m-%d}"
                      f"{' [' + var_all['basis'].mode()[0] + ']' if var_all['basis'].mode()[0] else ''}, $ millions:", "",
                      "| Risk type | " + " | ".join(by.columns) + " |", "|---|" + "---|" * len(by.columns)]
            for rt, r in by.iterrows():
                lines.append(f"| {rt.replace('_', ' ')} | " + " | ".join("-" if pd.isna(v) else f"{v:,.0f}" for v in r) + " |")
            lines.append("")
        for metric, label in (("nii_sensitivity", "Net interest income sensitivity"), ("eve_sensitivity", "EVE sensitivity")):
            d = s[s["metric"] == metric]
            if len(d):
                latest = d[d["period_end"] == d["period_end"].max()]
                lines.append(f"{label}, period ended {d['period_end'].max():%Y-%m-%d}: " + "; ".join(
                    f"{r.risk_type} {r.value:+,.0f}{'%' if r.unit == 'pct' else ' $m'}" for r in latest.itertuples()))
        for metric, label in (("backtest_exceptions", "Backtesting exceptions"), ("loss_days", "Trading loss days"),
                              ("var_confidence", "VaR confidence level (%)"), ("var_horizon_days", "VaR holding period (days)")):
            d = s[s["metric"] == metric].tail(4)
            if len(d):
                lines.append(f"{label}: " + ", ".join(f"{pd.Timestamp(r.period_end):%Y-%m-%d}: {r.value:g}" for r in d.itertuples()))
        lines += ["", "**Flags:**" if flags else "No flags.", ""]
        for f in flags:
            lines.append(f"- {pd.Timestamp(f['period_end']):%Y-%m-%d}: {f['message']}  \n  _source: {f['source']}_")
        lines.append("")
    return "\n".join(lines), all_flags


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tickers", nargs="*", default=BANKS)
    p.add_argument("--out", default="reports")
    args = p.parse_args()
    con = db.connect()
    loaded = {r[0] for r in con.execute("SELECT DISTINCT ticker FROM filings").fetchall()}
    tickers = [t.upper() for t in args.tickers if t.upper() in loaded]
    missing = [t.upper() for t in args.tickers if t.upper() not in loaded]
    if missing:
        print(f"Not loaded, skipped: {', '.join(missing)} (python -m scripts.ingest {' '.join(missing)})")
    per_bank = {}
    for t in tickers:
        rows = extract_company(con, t)
        db.save_risk_metrics(con, t, rows)
        per_bank[t] = rows
        print(f"  {t}: {len(rows)} numbers from {len({r['accession_no'] for r in rows})} filings")
    text, flags = report(per_bank)
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    md, cs = out / f"market_risk_{date.today():%Y%m%d}.md", out / f"market_risk_{date.today():%Y%m%d}.csv"
    md.write_text(text)
    cols = ["ticker", "form", "accession_no", "period_end", "metric", "risk_type", "stat", "basis", "value", "unit", "label", "source"]
    with cs.open("w", newline="") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(r for rows in per_bank.values() for r in rows)
    print(f"Wrote {md} and {cs} ({len(flags)} flags).")


if __name__ == "__main__":
    main()
