"""Forward DCF from your assumptions, next to what the market implies.

    python -m scripts.dcf MSFT --init            # write assumptions/MSFT.toml to edit (history as comments)
    python -m scripts.dcf MSFT                   # value it: scenarios, sensitivity, market-implied growth
    python -m scripts.dcf MSFT --as-of 2025-06-30
    python -m scripts.dcf MSFT --file my_case.toml

Growth is never filled in for you: the file must say what you expect. Every other setting you
leave out is the company's 3-year average, labelled as history wherever it appears. See
copilot/analysis/dcf.py for the method and the checks.
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from copilot.analysis import dcf as D
from copilot.store import db

ET = ZoneInfo("America/New_York")


def money(x: float) -> str:
    a = abs(x)
    s = f"${a / 1e9:,.1f}bn" if a >= 1e9 else f"${a / 1e6:,.0f}m" if a >= 1e6 else f"${a:,.0f}"
    return "-" + s if x < 0 else s


def pct(x, d=1):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:.{d}f}%"


def report(r: dict) -> str:
    h, m = r["history"], r["market"]
    out = [f"{r['ticker']} forward DCF, as of {r['when']:%Y-%m-%d} "
           f"(filings to the quarter ending {h['quarter_end']:%Y-%m-%d})", ""]
    out += ["Starting point (from filings and prices):",
            f"  revenue, trailing twelve months   {money(r['revenue0'])}",
            f"  net debt                          {money(r['net_debt'])}  (debt minus cash and short-term investments)",
            f"  shares                            "
            + (f"{m['shares'] / 1e6:,.1f}m" if m["shares"] >= 1e6 else f"{m['shares']:,.0f}") + f"  ({m['share_source']})",
            f"  share price                       ${m['price']:,.2f}  (close {m['price_date']:%Y-%m-%d})",
            f"  enterprise value at that price    {money(r['market_ev'])}",
            f"  revenue growth, actual            3-year {pct(h['revenue_cagr_3y'])} a year, "
            f"5-year {pct(h['revenue_cagr_5y'])} a year", ""]

    keys = [("revenue_growth", "revenue growth"), ("ebit_margin", "EBIT margin"), ("tax_rate", "tax rate"),
            ("da_pct_revenue", "D&A, % of revenue"), ("capex_pct_revenue", "capex, % of revenue"),
            ("nwc_pct_revenue", "working capital, % of revenue"), ("wacc", "WACC"),
            ("terminal_growth", "terminal growth")]
    for name, s in r["scenarios"].items():
        a = s["assumptions"]
        out.append(f"[{name}]")
        for k, label in keys:
            v = getattr(a, k)
            if isinstance(v, tuple):
                shown = ", ".join(pct(x) for x in v) if len(set(v)) > 1 else pct(v[0])
            else:
                shown = pct(v)
            out.append(f"  {label:<31} {shown:<40} {a.sources.get(k, '')}")
        out += [f"  -> enterprise value {money(s['enterprise_value'])}, equity {money(s['equity_value'])}, "
                f"${s['per_share']:,.2f} a share ({s['upside'] * 100:+.0f}% vs the price)",
                f"     revenue growth {pct(s['growth_cagr'])} a year over {a.years} years; terminal value "
                f"{pct(s['terminal_share'], 0)} of EV; implies {s['exit_ev_ebitda']:.1f}x EBITDA at the end"
                if s["exit_ev_ebitda"] else "", ""]

    base = r["scenarios"]["base"]
    g = r["market_implied_growth"]
    out.append("What the market implies, in the same model:")
    if g is None:
        out.append("  no growth rate between -50% and 100% a year reproduces today's enterprise value")
    else:
        out.append(f"  today's enterprise value needs {pct(g)} revenue growth every year for "
                   f"{base['assumptions'].years} years, with the base case's margins, tax, capex, D&A, working "
                   "capital, WACC and terminal growth")
        out.append(f"  your base case: {pct(base['growth_cagr'])} a year. The gap is "
                   f"{(base['growth_cagr'] - g) * 100:+.1f} points a year: "
                   + ("you expect more than the price assumes" if base["growth_cagr"] > g else
                      "the price assumes more than you expect"))
    out += ["", "Base case value per share: WACC (rows) x terminal growth (columns); blank = not computable"]
    sens = r["sensitivity"]
    out.append("          " + "".join(f"{c * 100:>9.1f}%" for c in sens.columns))
    for w, row in sens.iterrows():
        out.append(f"  {w * 100:>5.1f}%  " + "".join(f"{'':>10}" if np.isnan(v) else f"{v:>10,.2f}" for v in row))

    if r["warnings"]:
        out += ["", "Check these (each needs a reason):"] + [f"  - {w}" for w in r["warnings"]]
    out += ["", "Not deducted from enterprise value: leases, minority interests, preferred stock, pension "
            "deficits. Values are as good as the assumptions; nothing here is a recommendation."]
    return "\n".join(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ticker")
    p.add_argument("--init", action="store_true", help="write an assumptions file to edit, with history as comments")
    p.add_argument("--file", type=Path, help="assumptions file (default assumptions/TICKER.toml)")
    p.add_argument("--as-of", help="YYYY-MM-DD: filings and price known at the end of that day")
    p.add_argument("--overwrite", action="store_true", help="with --init: replace an existing file")
    args = p.parse_args()

    t = args.ticker.upper()
    when = (datetime.combine(date.fromisoformat(args.as_of), time(23, 0), tzinfo=ET)
            if args.as_of else datetime.now(ET))
    con = db.connect()
    panel = db.load_panel(con, t)
    if panel.empty:
        raise SystemExit(f"No data for {t}. Load it with: python -m scripts.ingest {t}")
    path = args.file or D.path_for(t)
    try:
        if args.init:
            if path.exists() and not args.overwrite:
                raise SystemExit(f"{path} already exists (your assumptions). Use --overwrite to replace it.")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(D.template(t, D.history(panel, when)))
            print(f"Wrote {path}. Fill in revenue_growth under [base] (and [bull]/[bear] if you want them), "
                  f"then run: python -m scripts.dcf {t}")
            return
        raw = D.load_file(path)
        r = D.run(panel, db.load_prices(con, [t]), db.load_splits(con, [t]), t, when, raw)
    except D.DCFError as e:
        raise SystemExit(f"Not computed: {e}")
    print(report(r))


if __name__ == "__main__":
    main()
