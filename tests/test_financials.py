from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from copilot.analysis.financials import compute_metrics, evaluate_flags, quarterly_table, snapshot

ET = ZoneInfo("America/New_York")
ENDS = pd.to_datetime(["2024-03-31", "2024-06-30", "2024-09-30", "2024-12-31",
                       "2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"])


def panel_rows():
    rows = []
    for i, e in enumerate(ENDS):
        filed = e + pd.Timedelta(days=35)
        rev = 100 + 10 * i
        flows = {"revenue": rev, "cogs": rev * 0.4, "operating_income": rev * 0.3,
                 "net_income": rev * 0.2, "ocf": rev * 0.25, "capex": rev * 0.05,
                 "d_and_a": 5, "interest_expense": 2}
        # Inventory jumps in the final quarter.
        stocks = {"receivables": rev * 0.5, "inventory": 30 if i < 7 else 60,
                  "total_assets": 1000 + 20 * i, "total_equity": 500 + 10 * i,
                  "cash": 100, "debt_noncurrent": 200}
        for m, v in flows.items():
            rows.append({"metric": m, "period": "Q", "start": e - pd.Timedelta(days=90), "end": e,
                         "value": v, "filed": filed, "accn": f"a{i}", "concept": m, "derived": False})
        for m, v in stocks.items():
            rows.append({"metric": m, "period": "I", "start": pd.NaT, "end": e,
                         "value": v, "filed": filed, "accn": f"a{i}", "concept": m, "derived": False})
    return pd.DataFrame(rows)


def test_growth_margins_and_ttm():
    m = compute_metrics(quarterly_table(panel_rows()))
    last = m.iloc[-1]
    assert last["revenue_growth_yoy"] == pytest.approx(170 / 130 - 1)
    assert last["gross_margin"] == pytest.approx(0.6)          # gross profit derived from revenue - cogs
    assert last["revenue_ttm"] == pytest.approx(140 + 150 + 160 + 170)
    assert last["fcf_ttm"] == pytest.approx(0.20 * 620)
    assert last["cash_conversion_ttm"] == pytest.approx(1.25)
    assert pd.isna(m.iloc[2]["revenue_ttm"])                     # needs four quarters


def test_inventory_flag_fires_only_when_inventory_builds():
    m = compute_metrics(quarterly_table(panel_rows()))
    names_last = {f["flag"] for f in evaluate_flags(m.iloc[-1])}
    names_prev = {f["flag"] for f in evaluate_flags(m.iloc[-2])}
    assert "inventory_building" in names_last
    assert "inventory_building" not in names_prev


def test_snapshot_is_point_in_time():
    panel = panel_rows()
    before_last = snapshot(panel, datetime(2026, 1, 20, tzinfo=ET))    # last quarter not yet filed
    after_last = snapshot(panel, datetime(2026, 2, 10, tzinfo=ET))
    assert before_last["quarter_end"] == pd.Timestamp("2025-09-30")
    assert after_last["quarter_end"] == pd.Timestamp("2025-12-31")
    assert "inventory_building" not in {f["flag"] for f in before_last["flags"]}


def test_snapshot_none_before_any_data():
    assert snapshot(panel_rows(), datetime(2020, 1, 1, tzinfo=ET)) is None


def test_seasonal_receivables_not_flagged():
    """A company that bills heavily every fourth quarter shouldn't be flagged for it each year."""
    rows = []
    for i, e in enumerate(ENDS):
        filed = e + pd.Timedelta(days=35)
        rev = 100.0
        receivables = 90.0 if e.month == 12 else 40.0   # same spike every December
        for m, v, per in [("revenue", rev, "Q"), ("cogs", 40.0, "Q"), ("receivables", receivables, "I")]:
            rows.append({"metric": m, "period": per, "start": e - pd.Timedelta(days=90) if per == "Q" else pd.NaT,
                         "end": e, "value": v, "filed": filed, "accn": f"a{i}", "concept": m, "derived": False})
    m = compute_metrics(quarterly_table(pd.DataFrame(rows)))
    last = m.iloc[-1]                                   # a December quarter
    assert last["dso"] > m.iloc[-2]["dso"] * 2          # big jump vs the prior quarter...
    assert abs(last["dso_change_yoy"]) < 1e-9           # ...but identical to last December
    assert "receivables_building" not in {f["flag"] for f in evaluate_flags(last)}


def test_immaterial_inventory_not_flagged():
    """Inventory days 3 -> 4 is a big percentage move on something that doesn't matter."""
    row = pd.Series({"dio": 4.0, "dio_change_yoy": 0.21})
    assert "inventory_building" not in {f["flag"] for f in evaluate_flags(row)}
    row = pd.Series({"dio": 18.0, "dio_change_yoy": 0.72})
    assert "inventory_building" in {f["flag"] for f in evaluate_flags(row)}


def _row(metric, period, end, value, start=None):
    e = pd.Timestamp(end)
    return {"metric": metric, "period": period, "end": e,
            "start": pd.Timestamp(start) if start else (e - pd.Timedelta(days=90) if period == "Q" else pd.NaT),
            "value": value, "filed": e + pd.Timedelta(days=30), "accn": "a", "concept": metric, "derived": False}


def _msft_like(quarterly_depreciation: bool):
    rows = []
    for e in ENDS[-5:]:
        rows += [_row("revenue", "Q", e, 100.0), _row("operating_income", "Q", e, 40.0),
                 _row("cash", "I", e, 20.0), _row("short_term_investments", "I", e, 60.0),
                 _row("debt_noncurrent", "I", e, 30.0), _row("debt_current", "I", e, 10.0)]
        if quarterly_depreciation:
            rows += [_row("depreciation", "Q", e, 8.0), _row("amortization_intangibles", "Q", e, 2.0)]
    rows += [_row("depreciation", "FY", "2025-06-30", 30.0, start="2024-07-01"),
             _row("amortization_intangibles", "FY", "2025-06-30", 6.0, start="2024-07-01")]
    return pd.DataFrame(rows)


def test_d_and_a_built_from_parts_and_net_cash():
    last = compute_metrics(quarterly_table(_msft_like(quarterly_depreciation=True))).iloc[-1]
    assert last["d_and_a_ttm"] == pytest.approx(40.0)        # (8 + 2) x 4
    assert last["ebitda_ttm"] == pytest.approx(160 + 40)
    assert last["net_debt"] == pytest.approx(40 - 80)         # debt minus cash AND short-term investments
    assert last["net_debt_to_ebitda"] < 0                      # net cash


def test_annual_d_and_a_used_when_no_quarterly_series():
    last = compute_metrics(quarterly_table(_msft_like(quarterly_depreciation=False))).iloc[-1]
    assert last["d_and_a_ttm"] == pytest.approx(36.0)         # latest full-year figure
    assert last["ebitda_ttm"] == pytest.approx(160 + 36)


def test_bank_gets_no_industrial_metrics_but_keeps_margins_and_roe():
    rows = []
    for e in ENDS[-8:]:
        rows += [_row("revenue", "Q", e, 45.0), _row("net_income", "Q", e, 15.0), _row("ocf", "Q", e, -250.0),
                 _row("net_interest_income", "Q", e, 24.0),
                 _row("total_equity", "I", e, 340.0), _row("total_assets", "I", e, 4000.0),
                 _row("cash", "I", e, 500.0), _row("debt_noncurrent", "I", e, 400.0)]
    last = compute_metrics(quarterly_table(pd.DataFrame(rows))).iloc[-1]
    for m in ("fcf_ttm", "cash_conversion_ttm", "accrual_ratio", "net_debt", "ebitda_ttm"):
        assert pd.isna(last[m]), m
    assert last["net_margin"] == pytest.approx(15 / 45) and last["roe_ttm"] == pytest.approx(60 / 340)
    assert not [f for f in evaluate_flags(last) if "cash" in str(f).lower()]


def test_company_missing_some_lines_is_not_treated_as_a_bank():
    last = compute_metrics(quarterly_table(_msft_like(quarterly_depreciation=True))).iloc[-1]   # no cogs/capex
    assert pd.notna(last["net_debt"]) and pd.notna(last["ebitda_ttm"])


def test_reit_lacking_the_same_lines_is_not_treated_as_a_bank():
    # Realty Income: no cost of goods, gross profit, operating income or capex tag either, but no
    # net interest income: its net debt (the key REIT number) must stay.
    rows = []
    for e in ENDS[-8:]:
        rows += [_row("revenue", "Q", e, 1.4), _row("net_income", "Q", e, 0.3), _row("ocf", "Q", e, 0.9),
                 _row("cash", "I", e, 0.4), _row("debt_noncurrent", "I", e, 27.0), _row("total_equity", "I", e, 39.0)]
    last = compute_metrics(quarterly_table(pd.DataFrame(rows))).iloc[-1]
    assert pd.notna(last["net_debt"]) and last["net_debt"] == pytest.approx(26.6)
