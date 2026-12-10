"""Financial metrics and flags from the XBRL panel. Deterministic: no LLM touches a number.

`snapshot(panel, when)` answers: "what did the financials look like to an investor at `when`?"
It filters the panel to values public at that moment, then computes everything from those.

Flags are plain rules with thresholds listed in FLAG_RULES, so each one can be explained and
tuned. They are prompts for attention, not verdicts.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from copilot.data.xbrl import as_of

FLOWS = ["revenue", "cogs", "gross_profit", "operating_income", "net_income", "ocf", "capex",
         "d_and_a", "depreciation", "amortization_intangibles", "interest_expense", "sbc",
         "income_tax", "pretax_income"]
STOCKS = ["cash", "cash_and_st_investments", "short_term_investments", "receivables", "inventory",
          "payables", "deferred_revenue_current", "total_assets", "total_equity", "debt_noncurrent", "debt_current", "short_term_borrowings"]
DA_PARTS = ["d_and_a", "depreciation", "amortization_intangibles"]


def quarterly_table(panel: pd.DataFrame) -> pd.DataFrame:
    """One row per fiscal quarter end: quarterly flows + balances at that date."""
    q = panel[panel["period"] == "Q"]
    flows = q.pivot_table(index="end", columns="metric", values="value", aggfunc="first")
    bal = panel[panel["period"] == "I"].pivot_table(index="end", columns="metric", values="value", aggfunc="first")
    t = flows.join(bal, how="left")
    for col in FLOWS + STOCKS:
        if col not in t.columns:
            t[col] = np.nan
    t = t.sort_index()

    # Latest full-year D&A known at each quarter end: a fallback for filers that disclose
    # depreciation only in their annual report, so no quarterly series exists.
    fy = panel[(panel["period"] == "FY") & panel["metric"].isin(DA_PARTS)]
    fy = fy.pivot_table(index="end", columns="metric", values="value", aggfunc="first")
    for col in DA_PARTS:
        if col not in fy.columns:
            fy[col] = np.nan
    fy_da = fy["d_and_a"].fillna(fy["depreciation"] + fy["amortization_intangibles"].fillna(0)).dropna()
    t["d_and_a_fy"] = [fy_da[fy_da.index <= e].iloc[-1] if (fy_da.index <= e).any() else np.nan
                       for e in t.index]
    return t


def _year_ago_positions(ends: pd.DatetimeIndex) -> list[int | None]:
    """For each quarter, the position of the quarter ending ~1 year earlier (350-380 days)."""
    out = []
    for i, e in enumerate(ends):
        match = None
        for j in range(i - 1, -1, -1):
            gap = (e - ends[j]).days
            if 350 <= gap <= 380:
                match = j
                break
            if gap > 380:
                break
        out.append(match)
    return out


def _ttm(t: pd.DataFrame, col: str) -> pd.Series:
    """Trailing four quarters, only where the four quarters are consecutive."""
    ends = t.index.to_series()
    gaps_ok = ends.diff().dt.days.between(80, 100)
    consecutive = gaps_ok & gaps_ok.shift(1, fill_value=False) & gaps_ok.shift(2, fill_value=False)
    s = t[col].rolling(4, min_periods=4).sum()
    return s.where(consecutive)


def _ya(series: pd.Series, pos: list[int | None]) -> pd.Series:
    vals = series.to_numpy()
    return pd.Series([vals[p] if p is not None else np.nan for p in pos], index=series.index)


def _div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return (a / b).where(b.abs() > 0) if isinstance(b, pd.Series) else (a / b if b else np.nan)


def compute_metrics(t: pd.DataFrame) -> pd.DataFrame:
    t = t.copy()
    t["gross_profit"] = t["gross_profit"].fillna(t["revenue"] - t["cogs"])
    # D&A from its parts when no combined figure is reported.
    t["d_and_a"] = t["d_and_a"].fillna(t["depreciation"] + t["amortization_intangibles"].fillna(0))
    pos = _year_ago_positions(t.index)
    days = t.index.to_series().diff().dt.days.fillna(91).clip(80, 100)

    # Growth
    t["revenue_growth_yoy"] = _div(t["revenue"], _ya(t["revenue"], pos)) - 1
    t["revenue_growth_change"] = t["revenue_growth_yoy"].diff()  # vs last quarter's YoY growth
    t["op_income_growth_yoy"] = _div(t["operating_income"], _ya(t["operating_income"], pos).abs()) - 1

    # Margins
    for name, num in [("gross_margin", "gross_profit"), ("operating_margin", "operating_income"),
                      ("net_margin", "net_income")]:
        t[name] = _div(t[num], t["revenue"])
        t[f"{name}_change_yoy"] = t[name] - _ya(t[name], pos)

    # Trailing twelve months
    for col in ["revenue", "net_income", "ocf", "capex", "operating_income", "d_and_a", "interest_expense", "sbc",
                "income_tax", "pretax_income"]:
        t[f"{col}_ttm"] = _ttm(t, col)
    # Effective tax rate, only when pre-tax income is positive (a rate on a loss means nothing).
    t["tax_rate_ttm"] = _div(t["income_tax_ttm"], t["pretax_income_ttm"]).where(t["pretax_income_ttm"] > 0)
    if "d_and_a_fy" in t.columns:  # annual D&A as TTM when there is no quarterly series
        t["d_and_a_ttm"] = t["d_and_a_ttm"].fillna(t["d_and_a_fy"])
    t["fcf_ttm"] = t["ocf_ttm"] - t["capex_ttm"]
    t["fcf_margin_ttm"] = _div(t["fcf_ttm"], t["revenue_ttm"])
    t["cash_conversion_ttm"] = _div(t["ocf_ttm"], t["net_income_ttm"]).where(t["net_income_ttm"] > 0)
    t["sbc_pct_revenue_ttm"] = _div(t["sbc_ttm"], t["revenue_ttm"])

    # Quality of earnings: accruals and working capital
    avg_assets = (t["total_assets"] + _ya(t["total_assets"], pos)) / 2
    t["accrual_ratio"] = _div(t["net_income_ttm"] - t["ocf_ttm"], avg_assets)   # Sloan (1996)
    t["dso"] = _div(t["receivables"], t["revenue"]) * days
    t["dio"] = _div(t["inventory"], t["cogs"]) * days
    t["dpo"] = _div(t["payables"], t["cogs"]) * days
    # Compare with the same quarter last year, not a trailing average: many businesses are
    # seasonal (year-end billing, pre-launch inventory), and a trailing average mixes seasons.
    for col in ["dso", "dio"]:
        t[f"{col}_change_yoy"] = _div(t[col], _ya(t[col], pos)) - 1

    # Balance sheet
    debt = t[["debt_noncurrent", "debt_current", "short_term_borrowings"]]
    t["total_debt"] = debt.sum(axis=1, min_count=1)
    # Net debt counts short-term investments as cash, as analysts do. Negative = net cash.
    liquid = t["cash_and_st_investments"].fillna(t["cash"] + t["short_term_investments"].fillna(0))
    t["net_debt"] = t["total_debt"] - liquid
    t["ebitda_ttm"] = t["operating_income_ttm"] + t["d_and_a_ttm"]
    t["net_debt_to_ebitda"] = _div(t["net_debt"], t["ebitda_ttm"]).where(t["ebitda_ttm"] > 0)  # < 0 = net cash
    t["interest_coverage"] = _div(t["operating_income_ttm"], t["interest_expense_ttm"])
    # Net income above operating income means non-operating items (investment gains, one-offs)
    # are inflating earnings, which flatters the P/E.
    t["ni_to_oi_ttm"] = _div(t["net_income_ttm"], t["operating_income_ttm"]).where(t["operating_income_ttm"] > 0)
    avg_equity = (t["total_equity"] + _ya(t["total_equity"], pos)) / 2
    t["roe_ttm"] = _div(t["net_income_ttm"], avg_equity).where(avg_equity > 0)
    if is_financial_company(t):
        t[list(NOT_FOR_FINANCIALS)] = float("nan")
    return t


# Metrics that assume a non-financial business. For a bank, operating cash flow swings by hundreds
# of billions with trading and deposits (JPM: -$252bn one quarter, +$148bn another), deposits are
# its raw material rather than debt, and interest expense is a cost of goods, not of financing. So
# these numbers, and the flags built on them, would be misleading rather than just imprecise.
NOT_FOR_FINANCIALS = ("fcf_ttm", "fcf_margin_ttm", "cash_conversion_ttm", "accrual_ratio", "dso", "dso_change_yoy",
                      "dio", "dio_change_yoy", "dpo", "net_debt", "ebitda_ttm", "net_debt_to_ebitda",
                      "interest_coverage")


def is_financial_company(t: pd.DataFrame) -> bool:
    """A bank or broker: no cost of goods, gross profit, capex or operating income in any quarter
    (JPM reports none of the four), AND it reports net interest income. The absences alone aren't
    enough: Realty Income, a REIT, lacks all four too, and for a REIT net debt and leverage are the
    key numbers, not meaningless ones. Net interest income is what banks report and others don't."""
    cols = [c for c in ("cogs", "gross_profit", "capex", "operating_income") if c in t.columns]
    lacks_industrial_lines = len(cols) == 4 and bool(t[cols].isna().all().all())
    reports_nii = "net_interest_income" in t.columns and bool(t["net_interest_income"].notna().any())
    return lacks_industrial_lines and reports_nii


@dataclass(frozen=True)
class FlagRule:
    name: str
    metric: str
    op: str          # "<" or ">"
    threshold: float
    message: str
    # Only apply the rule when this metric is at least this big. Stops flags on items too small
    # to matter, e.g. a 21% rise in inventory days from 3 to 4 at a software company.
    guard: tuple[str, float] | None = None


FLAG_RULES = (
    FlagRule("revenue_decline", "revenue_growth_yoy", "<", 0.0, "Revenue is down year over year"),
    FlagRule("growth_deceleration", "revenue_growth_change", "<", -0.05,
             "YoY revenue growth slowed by more than 5 points vs last quarter"),
    FlagRule("gross_margin_compression", "gross_margin_change_yoy", "<", -0.02,
             "Gross margin down more than 200bp year over year"),
    FlagRule("operating_margin_compression", "operating_margin_change_yoy", "<", -0.03,
             "Operating margin down more than 300bp year over year"),
    FlagRule("receivables_building", "dso_change_yoy", ">", 0.15,
             "Days sales outstanding more than 15% above the same quarter last year", guard=("dso", 10)),
    FlagRule("inventory_building", "dio_change_yoy", ">", 0.15,
             "Inventory days more than 15% above the same quarter last year", guard=("dio", 10)),
    FlagRule("high_accruals", "accrual_ratio", ">", 0.10,
             "Earnings well ahead of operating cash flow relative to assets"),
    FlagRule("weak_cash_conversion", "cash_conversion_ttm", "<", 0.8,
             "Operating cash flow below 80% of net income (TTM)"),
    FlagRule("negative_fcf", "fcf_ttm", "<", 0.0, "Free cash flow negative (TTM)"),
    FlagRule("non_operating_gains", "ni_to_oi_ttm", ">", 1.0,
             "Net income exceeds operating income (TTM): non-operating items are inflating earnings and the P/E"),
    FlagRule("high_leverage", "net_debt_to_ebitda", ">", 3.0, "Net debt above 3x EBITDA"),
    FlagRule("low_interest_coverage", "interest_coverage", "<", 3.0,
             "Operating income covers interest less than 3x"),
)


def evaluate_flags(row: pd.Series) -> list[dict]:
    out = []
    for r in FLAG_RULES:
        v = row.get(r.metric)
        if v is None or pd.isna(v):
            continue
        if r.guard:
            g = row.get(r.guard[0])
            if g is None or pd.isna(g) or g < r.guard[1]:
                continue
        hit = v < r.threshold if r.op == "<" else v > r.threshold
        if hit:
            out.append({"flag": r.name, "metric": r.metric, "value": float(v),
                        "threshold": r.threshold, "message": r.message})
    return out


KEY_METRICS = [
    "revenue", "revenue_growth_yoy", "revenue_growth_change", "gross_margin", "gross_margin_change_yoy",
    "operating_margin", "operating_margin_change_yoy", "net_margin", "revenue_ttm", "net_income_ttm",
    "fcf_ttm", "fcf_margin_ttm", "cash_conversion_ttm", "accrual_ratio", "dso", "dso_change_yoy",
    "dio", "dio_change_yoy", "total_debt", "net_debt", "ebitda_ttm", "operating_income_ttm", "ni_to_oi_ttm",
    "net_debt_to_ebitda", "interest_coverage",
    "roe_ttm", "sbc_pct_revenue_ttm",
]


def snapshot(panel: pd.DataFrame, when) -> dict | None:
    """Latest quarter's metrics and flags, using only data public at `when`."""
    visible = as_of(panel, when)
    if visible.empty or (visible["period"] == "Q").sum() == 0:
        return None
    m = compute_metrics(quarterly_table(visible))
    row = m.iloc[-1]
    return {
        "quarter_end": m.index[-1],
        "metrics": {k: float(row[k]) for k in KEY_METRICS if k in row and pd.notna(row[k])},
        "flags": evaluate_flags(row),
    }
