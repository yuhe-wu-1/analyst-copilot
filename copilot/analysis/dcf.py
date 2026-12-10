"""Forward DCF: what the company is worth if YOUR forecast is right.

The reverse DCF (valuation.py) asks what growth today's price implies. This asks the opposite,
and the two are meant to be read together: a base case that needs 14% growth against a market
pricing in 7% is the thesis, and has to be argued.

Who decides what:
  * You give the forecast: revenue growth for each year, in an assumptions file
    (assumptions/<TICKER>.toml, written by `scripts.dcf TICKER --init`). Growth has no default:
    nothing here invents a forecast, and no AI is involved anywhere.
  * Anything else you leave out (EBIT margin, tax rate, D&A, capex, working capital) is the
    company's own 3-year average, computed from its filings and labelled "3-year average (history,
    not a forecast)" wherever it is shown.
  * Every number is point-in-time: filings, shares, net debt and price as known at `when`.

Method, per year t = 1..N (annual, end-of-year discounting unless mid_year = true):
    revenue_t = revenue_(t-1) x (1 + growth_t)          revenue_0 = trailing twelve months
    FCF_t     = EBIT_t x (1 - tax) + D&A_t - capex_t - change in working capital_t
    working capital_t = revenue_t x nwc_pct              so its change is nwc_pct x revenue growth
                                                         (receivables + inventory - payables - deferred revenue)
EBIT margin, D&A and capex can be one number or one per year (an investment peak that fades); the
terminal value uses the last year's.
    terminal  = FCF_N x (1 + g) / (WACC - g), discounted with year N
    EV = sum of discounted FCF + discounted terminal; equity = EV - net debt; per share = / shares
EBIT is after stock-based compensation expense, so SBC is treated as the cost it is. The bridge
from enterprise to equity value is net debt only (debt minus cash and short-term investments):
leases, minority interests, preferred stock and pension deficits are not deducted, which flatters
companies that have them.

Checks that warn (they don't stop the calculation; each needs a reason): the terminal value is
more than 85% of EV; terminal growth above 4%; WACC is within 2 points of terminal growth; a year's growth is above anything
the company did in the last 5 years; a margin is far outside its own 5-year range; the terminal
year implies a higher EV/EBITDA than today's, or under half of it; the last year's capex is over
1.5x its D&A while terminal growth is low (an investment peak assumed to last forever). Checks that
stop it: a bank or insurer (free cash
flow isn't meaningful for them), terminal growth at or above WACC, negative terminal-year cash
flow, an unknown key in the file (a typo would otherwise be silently ignored).
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from copilot.analysis.financials import compute_metrics, is_financial_company, quarterly_table
from copilot.analysis.valuation import DEFAULT_WACC, TERMINAL_GROWTH, valuation_snapshot
from copilot.config import ROOT
from copilot.data.xbrl import as_of

ASSUMPTIONS_DIR = ROOT / "assumptions"
SCENARIOS = ("base", "bull", "bear")
STATUTORY_TAX = 0.21
# With a 5-year forecast the terminal value is usually 65-80% of EV; above this, the forecast years
# barely matter. A warning that fired on every normal case would be ignored, so not lower.
TERMINAL_SHARE_WARN = 0.85
TERMINAL_GROWTH_WARN = 0.04       # above long-run nominal growth of the economy
EXIT_MULTIPLE_LOW = 0.5           # terminal EV/EBITDA under half of today's
# Steady-state capex near D&A plus what growth needs: at 3% growth, 1.5x D&A is already generous.
CAPEX_DA_WARN = 1.5
HISTORY = "3-year average (history, not a forecast)"
YOU = "your assumption"

# key -> (lowest allowed, highest allowed). Outside these the file is rejected: they are typos,
# not opinions (a 90% tax rate, a 14 instead of 0.14).
LIMITS = {
    "revenue_growth": (-0.6, 1.5), "ebit_margin": (-1.0, 0.9), "tax_rate": (0.0, 0.6),
    "da_pct_revenue": (0.0, 0.5), "capex_pct_revenue": (0.0, 0.6), "nwc_pct_revenue": (-0.6, 0.8),
    "wacc": (0.03, 0.25), "terminal_growth": (-0.03, 0.06),
}
SCENARIO_KEYS = set(LIMITS) | {"mid_year"}
PER_YEAR = ("ebit_margin", "da_pct_revenue", "capex_pct_revenue")   # one number, or one per year
TOP_KEYS = SCENARIO_KEYS | set(SCENARIOS) | {"ticker", "note"}


class DCFError(Exception):
    """The DCF can't be computed meaningfully. Nothing is shown as a value."""


@dataclass(frozen=True)
class Assumptions:
    revenue_growth: tuple[float, ...]
    ebit_margin: tuple[float, ...]        # one per year
    tax_rate: float
    da_pct_revenue: tuple[float, ...]     # one per year
    capex_pct_revenue: tuple[float, ...]  # one per year
    nwc_pct_revenue: float
    wacc: float = DEFAULT_WACC
    terminal_growth: float = TERMINAL_GROWTH
    mid_year: bool = False
    sources: dict = field(default_factory=dict, compare=False)   # key -> YOU / HISTORY / ...

    @property
    def years(self) -> int:
        return len(self.revenue_growth)


# ---------- the company's history: defaults and reference ranges ----------

def history(panel: pd.DataFrame, when) -> dict:
    """Trailing-twelve-month ratios now, a year ago and two years ago, their 3-year averages, and
    5-year ranges of growth and margin to check forecasts against. Point-in-time at `when`."""
    t = compute_metrics(quarterly_table(as_of(panel, when)))
    if t.empty or pd.isna(t["revenue_ttm"].iloc[-1]):
        raise DCFError("not enough quarterly data for trailing-twelve-month figures")
    if is_financial_company(t):
        raise DCFError("this is a bank or insurer: free cash flow (operating cash flow minus capex) isn't "
                       "meaningful for it, so a free-cash-flow DCF would mislead. Value it on book value "
                       "or dividends instead.")
    t = t[t["revenue_ttm"].notna()]
    wc_lines = ["receivables", "inventory", "payables", "deferred_revenue_current"]
    nwc = (t["receivables"].fillna(0) + t["inventory"].fillna(0) - t["payables"].fillna(0)
           - t["deferred_revenue_current"].fillna(0))
    ratios = pd.DataFrame({
        "ebit_margin": t["operating_income_ttm"] / t["revenue_ttm"],
        "tax_rate": t["tax_rate_ttm"],
        "da_pct_revenue": t["d_and_a_ttm"] / t["revenue_ttm"],
        "capex_pct_revenue": t["capex_ttm"] / t["revenue_ttm"],
        "nwc_pct_revenue": nwc.where(t[wc_lines].notna().any(axis=1)) / t["revenue_ttm"],
    })
    # Now, a year ago, two years ago: every 4th quarter back from the latest.
    picks = ratios.iloc[::-1].iloc[[i for i in (0, 4, 8) if i < len(ratios)]]
    avg = {k: (float(picks[k].dropna().mean()) if picks[k].notna().any() else None) for k in ratios}
    last20 = t.tail(20)
    growth = last20["revenue_ttm"].pct_change(4).dropna()
    margin = (last20["operating_income_ttm"] / last20["revenue_ttm"]).dropna()
    rev = t["revenue_ttm"]
    last = t.iloc[-1]
    debt = last[["debt_noncurrent", "debt_current", "short_term_borrowings"]]
    liquid = last["cash_and_st_investments"]
    if pd.isna(liquid) and pd.notna(last["cash"]):
        liquid = last["cash"] + (0 if pd.isna(last["short_term_investments"]) else last["short_term_investments"])

    def cagr(years):
        past = rev[rev.index <= rev.index[-1] - pd.DateOffset(years=years) + pd.Timedelta(days=20)]
        return float((rev.iloc[-1] / past.iloc[-1]) ** (1 / years) - 1) if len(past) and past.iloc[-1] > 0 else None

    return {
        "quarter_end": t.index[-1], "revenue_ttm": float(rev.iloc[-1]),
        "ebitda_ttm": float(t["ebitda_ttm"].iloc[-1]) if pd.notna(t["ebitda_ttm"].iloc[-1]) else None,
        "averages": avg, "n_years_averaged": int(len(picks)),
        "growth_max_5y": float(growth.max()) if len(growth) else None,
        "growth_min_5y": float(growth.min()) if len(growth) else None,
        "margin_max_5y": float(margin.max()) if len(margin) else None,
        "margin_min_5y": float(margin.min()) if len(margin) else None,
        "revenue_cagr_3y": cagr(3), "revenue_cagr_5y": cagr(5),
        "total_debt": float(debt.sum()) if debt.notna().any() else None,
        "liquid_assets": float(liquid) if pd.notna(liquid) else None,
    }


# ---------- the assumptions file ----------

def _check_value(key, v, where):
    vals = v if isinstance(v, list) else [v]
    if key == "mid_year":
        if not isinstance(v, bool):
            raise DCFError(f"{where}: mid_year must be true or false")
        return
    for x in vals:
        if not isinstance(x, (int, float)) or isinstance(x, bool):
            raise DCFError(f"{where}: {key} must be a number (as a fraction: 0.14 for 14%), got {x!r}")
        lo, hi = LIMITS[key]
        if not lo <= x <= hi:
            raise DCFError(f"{where}: {key} = {x} is outside {lo} to {hi}. Write rates as fractions "
                           f"(0.14 for 14%)")


def load_file(path: Path) -> dict:
    """Parse and validate an assumptions file. Unknown keys and impossible values are errors."""
    try:
        raw = tomllib.loads(Path(path).read_text())
    except FileNotFoundError:
        raise DCFError(f"no assumptions file at {path}. Write one with: python -m scripts.dcf TICKER --init")
    except tomllib.TOMLDecodeError as e:
        raise DCFError(f"{path} is not valid TOML: {e}")
    for k in raw:
        if k not in TOP_KEYS:
            raise DCFError(f"{path}: unknown setting {k!r} (allowed: {', '.join(sorted(TOP_KEYS))})")
    for k, v in raw.items():
        if k in SCENARIO_KEYS:
            _check_value(k, v, path.name)
    if "base" not in raw:
        raise DCFError(f"{path}: needs a [base] section")
    for sc in SCENARIOS:
        if sc not in raw:
            continue
        if not isinstance(raw[sc], dict):
            raise DCFError(f"{path}: [{sc}] must be a section")
        for k, v in raw[sc].items():
            if k not in SCENARIO_KEYS:
                raise DCFError(f"{path}: unknown setting {k!r} in [{sc}] (allowed: {', '.join(sorted(SCENARIO_KEYS))})")
            _check_value(k, v, f"{path.name} [{sc}]")
    if "revenue_growth" not in raw["base"]:
        raise DCFError(f"{path}: [base] needs revenue_growth, one rate per forecast year (e.g. "
                       "[0.12, 0.11, 0.10, 0.09, 0.08]). Growth is never filled in for you.")
    return raw


def build(raw: dict, hist: dict) -> dict[str, Assumptions]:
    """Scenarios from the file: each takes its own values, then [base]'s, then the file's top level,
    then the company's 3-year averages. Growth comes only from the file."""
    out = {}
    avg = hist["averages"]
    for sc in SCENARIOS:
        if sc not in raw:
            continue
        layers = [(raw[sc], YOU), (raw["base"], YOU if sc == "base" else f"{YOU} (from [base])"),
                  ({k: v for k, v in raw.items() if k in SCENARIO_KEYS}, YOU)]
        values, sources = {}, {}
        for key in SCENARIO_KEYS:
            for layer, label in layers:
                if key in layer:
                    values[key], sources[key] = layer[key], label
                    break
        growth = values.get("revenue_growth")
        if not isinstance(growth, list) or not growth:
            raise DCFError(f"[{sc}] revenue_growth must be a list, one rate per year")
        n = len(growth)
        for key in ("ebit_margin", "tax_rate", "da_pct_revenue", "capex_pct_revenue", "nwc_pct_revenue"):
            if key not in values:
                if key == "tax_rate" and avg.get("tax_rate") is None:
                    values[key], sources[key] = STATUTORY_TAX, "US statutory rate (no usable tax history)"
                elif avg.get(key) is None:
                    if key == "nwc_pct_revenue":
                        values[key], sources[key] = 0.0, "zero (no working-capital lines reported)"
                    else:
                        raise DCFError(f"[{sc}] {key} isn't in the file and the company's history doesn't "
                                       "give it; set it in the assumptions file")
                else:
                    values[key], sources[key] = avg[key], HISTORY
        per_year = {}
        for key in PER_YEAR:
            v = values[key]
            per_year[key] = tuple(float(x) for x in v) if isinstance(v, list) else (float(v),) * n
            if len(per_year[key]) != n:
                raise DCFError(f"[{sc}] {key} has {len(per_year[key])} values but revenue_growth has {n}")
        wacc = float(values.get("wacc", DEFAULT_WACC))
        tg = float(values.get("terminal_growth", TERMINAL_GROWTH))
        sources.setdefault("wacc", f"default {DEFAULT_WACC:.0%} (as in the reverse DCF)")
        sources.setdefault("terminal_growth", f"default {TERMINAL_GROWTH:.0%} (as in the reverse DCF)")
        if tg >= wacc - 0.005:
            raise DCFError(f"[{sc}] terminal growth {tg:.1%} must be below WACC {wacc:.1%}: otherwise the "
                           "terminal value is infinite or negative")
        for key in ("tax_rate", "nwc_pct_revenue"):
            if isinstance(values[key], list):
                raise DCFError(f"[{sc}] {key} must be one number (not one per year)")
        out[sc] = Assumptions(tuple(float(g) for g in growth), per_year["ebit_margin"], float(values["tax_rate"]),
                              per_year["da_pct_revenue"], per_year["capex_pct_revenue"],
                              float(values["nwc_pct_revenue"]), wacc, tg, bool(values.get("mid_year", False)),
                              sources)
    return out


# ---------- the calculation ----------

def project(revenue0: float, a: Assumptions) -> pd.DataFrame:
    rows, rev_prev = [], revenue0
    for t, (g, m, da_pct, capex_pct) in enumerate(zip(a.revenue_growth, a.ebit_margin, a.da_pct_revenue,
                                                       a.capex_pct_revenue), start=1):
        rev = rev_prev * (1 + g)
        ebit = rev * m
        da, capex = rev * da_pct, rev * capex_pct
        d_nwc = a.nwc_pct_revenue * (rev - rev_prev)
        fcf = ebit * (1 - a.tax_rate) + da - capex - d_nwc
        period = t - 0.5 if a.mid_year else t
        df = 1 / (1 + a.wacc) ** period
        rows.append({"year": t, "revenue": rev, "growth": g, "ebit": ebit, "ebit_margin": m,
                     "taxes": ebit * a.tax_rate, "d_and_a": da, "capex": capex, "change_nwc": d_nwc,
                     "fcf": fcf, "discount_factor": df, "pv_fcf": fcf * df})
        rev_prev = rev
    return pd.DataFrame(rows).set_index("year")


def enterprise_value(revenue0: float, a: Assumptions) -> tuple[float, dict]:
    p = project(revenue0, a)
    last = p.iloc[-1]
    if last["fcf"] <= 0:
        raise DCFError(f"free cash flow in the last forecast year is {last['fcf']:,.0f} (not positive): a "
                       "terminal value on it means nothing. Lengthen the forecast or revisit margins and capex.")
    terminal = last["fcf"] * (1 + a.terminal_growth) / (a.wacc - a.terminal_growth)
    pv_terminal = terminal / (1 + a.wacc) ** a.years           # terminal at end of year N
    ev = p["pv_fcf"].sum() + pv_terminal
    ebitda_n = last["ebit"] + last["d_and_a"]
    return ev, {"projection": p, "terminal_value": terminal, "pv_terminal": pv_terminal,
                "terminal_share": pv_terminal / ev if ev > 0 else None,
                "exit_ev_ebitda": terminal / ebitda_n if ebitda_n > 0 else None}


def implied_constant_growth(target_ev: float, revenue0: float, a: Assumptions) -> float | None:
    """The single growth rate, every year, that makes this scenario's EV equal `target_ev`, with all
    its other assumptions unchanged: what the market prices in, in the forward model's own terms."""
    def f(g):
        try:
            return enterprise_value(revenue0, replace(a, revenue_growth=(g,) * a.years))[0] - target_ev
        except DCFError:
            return None
    lo, hi = -0.5, 1.0
    flo, fhi = f(lo), f(hi)
    if flo is None:                       # very low growth can make terminal FCF negative
        for lo in np.linspace(-0.5, 1.0, 61):
            flo = f(lo)
            if flo is not None:
                break
    if flo is None or fhi is None or flo > 0 or fhi < 0:
        return None
    for _ in range(100):
        mid = (lo + hi) / 2
        fm = f(mid)
        if fm is None or fm < 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def run(panel, prices, splits, ticker: str, when, raw: dict) -> dict:
    """Value every scenario in the file. Returns inputs, per-scenario results, a sensitivity table
    for the base case, what growth the market implies in the same model, and warnings."""
    hist = history(panel, when)
    scen = build(raw, hist)
    val = valuation_snapshot(panel, prices, splits, ticker, when)
    if not val:
        raise DCFError("no share price or share count known at this date")
    warnings = []
    debt, liquid = hist["total_debt"], hist["liquid_assets"]
    if debt is None and liquid is None:
        raise DCFError("neither debt nor cash is reported, so equity value can't be derived from enterprise value")
    if debt is None:
        debt = 0.0
        warnings.append("no debt lines are reported: counted as no debt")
    net_debt = debt - (liquid or 0.0)
    market_ev = val["market_cap"] + net_debt
    rev0 = hist["revenue_ttm"]
    results = {}
    for name, a in scen.items():
        ev, d = enterprise_value(rev0, a)
        equity = ev - net_debt
        per_share = equity / val["shares"]
        results[name] = {"assumptions": a, "enterprise_value": ev, "equity_value": equity,
                         "per_share": per_share, "upside": per_share / val["price"] - 1,
                         "growth_cagr": float(np.prod([1 + g for g in a.revenue_growth]) ** (1 / a.years) - 1), **d}
        warnings += [f"[{name}] {w}" for w in checks(a, d, hist, val)]
    base = scen["base"]
    sens = sensitivity(rev0, base, net_debt, val["shares"])
    implied = implied_constant_growth(market_ev, rev0, base)
    return {"ticker": ticker.upper(), "when": when, "history": hist, "market": val, "net_debt": net_debt,
            "market_ev": market_ev,
            "revenue0": rev0, "scenarios": results, "sensitivity": sens,
            "market_implied_growth": implied, "warnings": warnings}


def sensitivity(revenue0: float, a: Assumptions, net_debt: float, shares: float,
                wacc_steps=(-0.01, -0.005, 0.0, 0.005, 0.01), tg_steps=(-0.01, -0.005, 0.0, 0.005, 0.01)) -> pd.DataFrame:
    """Value per share for WACC (rows) x terminal growth (columns) around the base case; blank where
    terminal growth would not be below WACC."""
    rows = {}
    for dw in wacc_steps:
        w = round(a.wacc + dw, 4)
        row = {}
        for dg in tg_steps:
            g = round(a.terminal_growth + dg, 4)
            if g >= w - 0.005:
                row[g] = np.nan
                continue
            try:
                ev, _ = enterprise_value(revenue0, replace(a, wacc=w, terminal_growth=g))
                row[g] = (ev - net_debt) / shares
            except DCFError:
                row[g] = np.nan
        rows[w] = row
    df = pd.DataFrame(rows).T
    df.index.name, df.columns.name = "wacc", "terminal_growth"
    return df


def checks(a: Assumptions, d: dict, hist: dict, val: dict) -> list[str]:
    out = []
    if d["terminal_share"] is not None and d["terminal_share"] > TERMINAL_SHARE_WARN:
        out.append(f"the terminal value is {d['terminal_share']:.0%} of enterprise value: the answer rests mostly "
                   "on what happens after the forecast years")
    if a.terminal_growth > TERMINAL_GROWTH_WARN:
        out.append(f"terminal growth of {a.terminal_growth:.1%} forever is above long-run growth of the economy "
                   f"(about {TERMINAL_GROWTH_WARN:.0%} nominal): the company would eventually outgrow it")
    if a.wacc - a.terminal_growth < 0.02:
        out.append(f"WACC ({a.wacc:.1%}) is within 2 points of terminal growth ({a.terminal_growth:.1%}): "
                   "small changes swing the value a lot")
    gmax = hist.get("growth_max_5y")
    if gmax is not None and max(a.revenue_growth) > gmax + 0.005:
        out.append(f"growth of {max(a.revenue_growth):.1%} in a year is above anything in the last 5 years "
                   f"(highest: {gmax:.1%})")
    mmax, mmin = hist.get("margin_max_5y"), hist.get("margin_min_5y")
    if mmax is not None and max(a.ebit_margin) > mmax + 0.05:
        out.append(f"an EBIT margin of {max(a.ebit_margin):.1%} is more than 5 points above the 5-year high "
                   f"({mmax:.1%})")
    if mmin is not None and min(a.ebit_margin) < mmin - 0.05:
        out.append(f"an EBIT margin of {min(a.ebit_margin):.1%} is more than 5 points below the 5-year low "
                   f"({mmin:.1%})")
    now = val.get("ev_ebitda_ttm")
    if d["exit_ev_ebitda"] is not None and now and d["exit_ev_ebitda"] > now * 1.1:
        out.append(f"the terminal value implies {d['exit_ev_ebitda']:.1f}x EBITDA, above today's {now:.1f}x: "
                   "the company would have to be valued more richly at the end than now")
    if d["exit_ev_ebitda"] is not None and now and d["exit_ev_ebitda"] < now * EXIT_MULTIPLE_LOW:
        out.append(f"the terminal value implies {d['exit_ev_ebitda']:.1f}x EBITDA, under half of today's "
                   f"{now:.1f}x: the steady state assumed after the forecast is far from how the market values "
                   "the company now. Check the last year's capex, margins and growth, and the forecast length")
    capex_n, da_n = a.capex_pct_revenue[-1], a.da_pct_revenue[-1]
    if da_n > 0 and capex_n > da_n * CAPEX_DA_WARN and a.terminal_growth <= TERMINAL_GROWTH_WARN:
        out.append(f"in the last year, and so forever after it, capex is {capex_n:.1%} of revenue against D&A of "
                   f"{da_n:.1%} ({capex_n / da_n:.1f}x) while revenue grows {a.terminal_growth:.1%}: heavy "
                   "investment for slow growth, forever. If capex is at a peak, let it fade (one value per year)")
    return out


# ---------- the template ----------

def template(ticker: str, hist: dict) -> str:
    """An assumptions file to edit: history shown as comments, growth left for you to write."""
    a = hist["averages"]
    f = lambda k: f"{a[k]:.3f}" if a.get(k) is not None else "unknown"
    g3 = f"{hist['revenue_cagr_3y']:.1%}" if hist.get("revenue_cagr_3y") is not None else "unknown"
    g5 = f"{hist['revenue_cagr_5y']:.1%}" if hist.get("revenue_cagr_5y") is not None else "unknown"
    hi = f"{hist['growth_max_5y']:.1%}" if hist.get("growth_max_5y") is not None else "unknown"
    lo = f"{hist['growth_min_5y']:.1%}" if hist.get("growth_min_5y") is not None else "unknown"
    return f'''# Forward DCF assumptions for {ticker.upper()}. These are YOUR forecasts: nothing here is generated.
# Rates are fractions: 0.12 means 12%. Run: python -m scripts.dcf {ticker.upper()}
#
# History to anchor on (trailing twelve months to {hist["quarter_end"]:%Y-%m-%d}, from the company's filings):
#   revenue growth: 3-year {g3} a year, 5-year {g5} a year; single years ranged {lo} to {hi}
#   3-year averages, used for any setting you leave out:
#     ebit_margin       = {f("ebit_margin")}
#     tax_rate          = {f("tax_rate")}
#     da_pct_revenue    = {f("da_pct_revenue")}
#     capex_pct_revenue = {f("capex_pct_revenue")}
#     nwc_pct_revenue   = {f("nwc_pct_revenue")}   (receivables + inventory - payables - deferred revenue, over revenue)
#
# EBIT margin, D&A and capex take one number or one per year. The terminal value uses the LAST
# year's, forever: if capex is at a peak (well above D&A), let it fade toward D&A by the last year.
# A 10-year forecast that fades growth toward the terminal rate avoids a cliff after year 5.

wacc = {DEFAULT_WACC}
terminal_growth = {TERMINAL_GROWTH}
# mid_year = true     # discount each year's cash flow at mid-year instead of year-end

[base]
# One growth rate per forecast year. Required: write your own.
# revenue_growth = [0.10, 0.09, 0.08, 0.07, 0.06]
# ebit_margin = 0.30                 # one number, or one per year
# capex_pct_revenue = [0.20, 0.18, 0.16, 0.14, 0.12]   # e.g. an investment peak that fades
# da_pct_revenue = [0.10, 0.11, 0.12, 0.12, 0.12]      # D&A catches up with past capex

# [bull] and [bear] take [base]'s settings for anything they don't set.
# [bull]
# revenue_growth = [0.14, 0.13, 0.11, 0.10, 0.08]
# ebit_margin = 0.32

# [bear]
# revenue_growth = [0.05, 0.04, 0.04, 0.03, 0.03]
# ebit_margin = 0.27
'''


def path_for(ticker: str) -> Path:
    return ASSUMPTIONS_DIR / f"{ticker.upper()}.toml"
