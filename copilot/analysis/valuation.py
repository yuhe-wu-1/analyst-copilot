"""Valuation: market cap, enterprise value, multiples vs the company's own history, reverse DCF.

Deterministic. Everything is point-in-time: fundamentals, share counts and prices are all taken
as known at `when`.

Reverse DCF instead of a forward DCF: a forward DCF needs a growth forecast, which would be an
invented number. A reverse DCF asks the opposite question: what revenue growth does today's
enterprise value imply, given explicit assumptions (FCF margin, discount rate, terminal growth)?
That growth can then be compared with what the company has actually delivered.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from copilot.analysis.financials import compute_metrics, quarterly_table, snapshot
from copilot.data.prices import visible_prices
from copilot.data.xbrl import as_of, latest

DEFAULT_WACC = 0.09
TERMINAL_GROWTH = 0.03
DCF_YEARS = 10


# ---------- share count and market cap ----------

def split_factor_after(splits: pd.DataFrame, ticker: str, after) -> float:
    """Product of split ratios after a date: converts an old share count into today's units."""
    if splits is None or splits.empty:
        return 1.0
    s = splits[(splits["ticker"] == ticker.upper()) & (splits["date"] > pd.Timestamp(after))]
    return float(np.prod(s["ratio"])) if len(s) else 1.0


def shares_as_of(panel: pd.DataFrame, splits: pd.DataFrame, ticker: str, when) -> tuple[float, str] | None:
    """Latest share count known at `when`, in today's split-adjusted units, and where it came from."""
    row = latest(panel, "shares_outstanding", "I", when)
    source = "shares outstanding (cover page)"
    if row is None:
        # Multi-class companies: fall back to diluted weighted-average shares, latest quarter or year.
        row = latest(panel, "diluted_shares", "Q", when)
        if row is None:
            row = latest(panel, "diluted_shares", "FY", when)
        source = "diluted weighted-average shares"
    if row is None:
        return None
    return float(row["value"]) * split_factor_after(splits, ticker, row["end"]), source


def valuation_snapshot(panel, prices, splits, ticker: str, when, fin: dict | None = None) -> dict | None:
    fin = fin or snapshot(panel, when)
    px = visible_prices(prices, ticker, when)
    sh = shares_as_of(panel, splits, ticker, when)
    if not fin or px.empty or not sh:
        return None
    m = fin["metrics"]
    price = float(px["close"].iloc[-1])
    shares, share_source = sh
    mcap = price * shares
    notes = []
    net_debt = m.get("net_debt")
    if net_debt is None:
        net_debt = 0.0
        notes.append("no debt or cash figures found; enterprise value assumes zero net debt")
    ev = mcap + net_debt

    def ratio(num, den):
        return num / den if (num is not None and den not in (None, 0) and den > 0) else None

    out = {
        "price": price, "price_date": px["date"].iloc[-1], "shares": shares, "share_source": share_source,
        "market_cap": mcap, "enterprise_value": ev,
        "pe_ttm": ratio(mcap, m.get("net_income_ttm")),
        "ev_ebitda_ttm": ratio(ev, m.get("ebitda_ttm")),
        "ev_sales_ttm": ratio(ev, m.get("revenue_ttm")),
        "fcf_yield_ttm": (m["fcf_ttm"] / mcap) if m.get("fcf_ttm") is not None and mcap > 0 else None,
        "notes": notes,
    }
    return out


# ---------- multiples vs own history ----------

MULTIPLES = ["pe_ttm", "ev_ebitda_ttm", "ev_sales_ttm", "fcf_yield_ttm"]


def multiple_history(panel, prices, splits, ticker: str, when, years: int = 5) -> pd.DataFrame:
    """Month-end multiples over the past `years`, each computed with data known at that month-end."""
    end = pd.Timestamp(when)
    end = end.tz_convert("America/New_York").tz_localize(None) if end.tzinfo else end
    rows = []
    for d in pd.date_range(end - pd.DateOffset(years=years), end, freq="ME"):
        stamp = d + pd.Timedelta(hours=23)      # after that day's close
        v = valuation_snapshot(panel, prices, splits, ticker, stamp)
        if v:
            rows.append({"date": d, **{k: v[k] for k in MULTIPLES}})
    return pd.DataFrame(rows)


def percentile_vs_history(current: float | None, history: pd.Series) -> float | None:
    """Share of past observations at or below today's value (0.9 = higher than 90% of history)."""
    h = history.dropna()
    if current is None or len(h) < 12:
        return None
    return float((h <= current).mean())


# ---------- reverse DCF ----------

def dcf_value(revenue0: float, growth: float, fcf_margin: float, wacc: float = DEFAULT_WACC,
              terminal_growth: float = TERMINAL_GROWTH, years: int = DCF_YEARS) -> float:
    """Present value of FCF = revenue x margin, revenue growing at `growth` for `years`, then a
    Gordon-growth terminal value."""
    pv, rev = 0.0, revenue0
    for t in range(1, years + 1):
        rev *= 1 + growth
        pv += rev * fcf_margin / (1 + wacc) ** t
    terminal = rev * fcf_margin * (1 + terminal_growth) / (wacc - terminal_growth)
    return pv + terminal / (1 + wacc) ** years


def implied_growth(ev: float, revenue0: float, fcf_margin: float, wacc: float = DEFAULT_WACC,
                   terminal_growth: float = TERMINAL_GROWTH, years: int = DCF_YEARS) -> float | None:
    """Annual revenue growth over `years` that makes the DCF value equal today's EV (bisection)."""
    if ev <= 0 or revenue0 <= 0 or fcf_margin <= 0 or wacc <= terminal_growth:
        return None
    lo, hi = -0.5, 1.0
    f = lambda g: dcf_value(revenue0, g, fcf_margin, wacc, terminal_growth, years) - ev
    if f(lo) > 0 or f(hi) < 0:
        return None           # outside a plausible range
    for _ in range(100):
        mid = (lo + hi) / 2
        if f(mid) > 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def reverse_dcf(panel, val: dict, fin: dict, when) -> dict | None:
    m = fin["metrics"]
    rev, margin = m.get("revenue_ttm"), m.get("fcf_margin_ttm")
    if not rev or margin is None:
        return None
    hist = compute_metrics(quarterly_table(as_of(panel, when)))
    avg_margin = hist["fcf_margin_ttm"].dropna().tail(20).mean()      # up to 5 years of quarters
    ttm = hist["revenue_ttm"].dropna()

    def cagr(years: int) -> float | None:
        past = ttm[ttm.index <= ttm.index[-1] - pd.DateOffset(years=years) + pd.Timedelta(days=20)]
        return float((ttm.iloc[-1] / past.iloc[-1]) ** (1 / years) - 1) if len(past) else None

    ev = val["enterprise_value"]
    return {
        "assumptions": {"wacc": DEFAULT_WACC, "terminal_growth": TERMINAL_GROWTH, "years": DCF_YEARS},
        "fcf_margin_current": margin,
        "fcf_margin_avg": float(avg_margin) if pd.notna(avg_margin) else None,
        "implied_growth": implied_growth(ev, rev, margin),
        "implied_growth_wacc_8": implied_growth(ev, rev, margin, wacc=0.08),
        "implied_growth_wacc_10": implied_growth(ev, rev, margin, wacc=0.10),
        "implied_growth_avg_margin": implied_growth(ev, rev, float(avg_margin)) if pd.notna(avg_margin) else None,
        "revenue_cagr_3y": cagr(3),
        "revenue_cagr_5y": cagr(5),
    }
