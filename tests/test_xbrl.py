from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from copilot.data.xbrl import METRICS_BY_NAME, as_of, build_panel, facts_frame, flow_series, latest

ET = ZoneInfo("America/New_York")


def fact(start, end, val, accn, filed, form="10-Q"):
    d = {"end": end, "val": val, "accn": accn, "filed": filed, "form": form}
    if start:
        d["start"] = start
    return d


# Fiscal year Oct 2022 - Sep 2023. Q1-Q3 from 10-Qs, full year from the 10-K.
REVENUE = [
    fact("2022-10-01", "2022-12-31", 100, "q1", "2023-02-03"),
    fact("2023-01-01", "2023-03-31", 90, "q2", "2023-05-05"),
    fact("2022-10-01", "2023-03-31", 190, "q2", "2023-05-05"),
    fact("2023-04-01", "2023-06-30", 95, "q3", "2023-08-04"),
    fact("2022-10-01", "2023-06-30", 285, "q3", "2023-08-04"),
    fact("2022-10-01", "2023-09-30", 400, "k", "2023-11-03", "10-K"),
    # A later filing restates Q1. An investor in 2023 only saw 100.
    fact("2022-10-01", "2022-12-31", 105, "q1_next", "2024-02-02"),
]
# Cash flow statements in 10-Qs are year-to-date only.
OCF = [
    fact("2022-10-01", "2022-12-31", 50, "q1", "2023-02-03"),
    fact("2022-10-01", "2023-03-31", 110, "q2", "2023-05-05"),
    fact("2022-10-01", "2023-06-30", 150, "q3", "2023-08-04"),
    fact("2022-10-01", "2023-09-30", 220, "k", "2023-11-03", "10-K"),
]
OLD_REVENUE = [fact("2017-10-01", "2017-12-31", 70, "old", "2018-02-02")]
ASSETS = [fact(None, "2023-09-30", 1000, "k", "2023-11-03", "10-K")]

COMPANYFACTS = {"facts": {
    "us-gaap": {
        "RevenueFromContractWithCustomerExcludingAssessedTax": {"units": {"USD": REVENUE}},
        "SalesRevenueNet": {"units": {"USD": OLD_REVENUE}},
        "NetCashProvidedByUsedInOperatingActivities": {"units": {"USD": OCF}},
        "Assets": {"units": {"USD": ASSETS}},
    }
}}


def quarters(metric):
    s = flow_series(facts_frame(COMPANYFACTS), METRICS_BY_NAME[metric])
    return s[s["period"] == "Q"].set_index("end")


def test_first_reported_value_kept_not_restatement():
    q = quarters("revenue")
    assert q.loc[pd.Timestamp("2022-12-31"), "value"] == 100


def test_q4_derived_from_annual_minus_nine_months():
    q = quarters("revenue")
    row = q.loc[pd.Timestamp("2023-09-30")]
    assert row["value"] == 400 - 285
    assert bool(row["derived"]) is True
    assert row["filed"] == pd.Timestamp("2023-11-03")


def test_direct_quarter_preferred_over_derivation():
    q = quarters("revenue")
    row = q.loc[pd.Timestamp("2023-03-31")]
    assert row["value"] == 90 and bool(row["derived"]) is False


def test_cash_flow_quarters_from_year_to_date():
    q = quarters("ocf")
    assert list(q["value"]) == [50, 60, 40, 70]


def test_concept_switch_handled_per_period():
    q = quarters("revenue")
    assert q.loc[pd.Timestamp("2017-12-31"), "concept"] == "us-gaap:SalesRevenueNet"
    assert q.loc[pd.Timestamp("2023-03-31"), "concept"].endswith("RevenueFromContractWithCustomerExcludingAssessedTax")


def test_as_of_is_conservative_on_filing_day():
    panel = build_panel(facts_frame(COMPANYFACTS))
    same_evening = datetime(2023, 11, 3, 16, 30, tzinfo=ET)
    next_day = datetime(2023, 11, 4, 9, 0, tzinfo=ET)
    assert latest(panel, "revenue", "FY", same_evening) is None
    assert latest(panel, "revenue", "FY", next_day)["value"] == 400


def test_as_of_hides_future_restatement():
    panel = build_panel(facts_frame(COMPANYFACTS))
    visible = as_of(panel, datetime(2023, 12, 1, tzinfo=ET))
    assert 105 not in set(visible["value"])


def test_stock_metric():
    panel = build_panel(facts_frame(COMPANYFACTS))
    row = latest(panel, "total_assets", "I", datetime(2023, 12, 1, tzinfo=ET))
    assert row["value"] == 1000


# --- Found by the health check on companies other than AAPL/MSFT ---------------------------------

def _frame(concepts: dict) -> "pd.DataFrame":
    """{concept: [fact(...), ...]} -> a facts frame, in USD."""
    return facts_frame({"facts": {"us-gaap": {c: {"units": {"USD": fs}} for c, fs in concepts.items()}}})


def test_trailing_twelve_months_in_a_10q_is_not_a_fiscal_year():
    # Amazon's 10-Qs report twelve-month columns; only the 10-K's figure is a fiscal year.
    df = _frame({"NetIncomeLoss": [
        fact("2024-01-01", "2024-12-31", 59.2e9, "k", "2025-02-07", form="10-K"),
        fact("2024-07-01", "2025-06-30", 70.6e9, "q", "2025-08-01", form="10-Q")]})
    fy = flow_series(df, METRICS_BY_NAME["net_income"]).query("period == 'FY'")
    assert list(fy["end"].dt.strftime("%Y-%m-%d")) == ["2024-12-31"]


def test_q4_found_when_the_10k_reports_the_year_under_two_concepts():
    # Oracle: the 10-K tags the year as both Revenues and RevenueFromContract...; the 10-Qs only
    # used RevenueFromContract... Choosing one concept first used to leave Q4 out entirely.
    rfc = "RevenueFromContractWithCustomerExcludingAssessedTax"
    df = _frame({
        rfc: [fact("2024-06-01", "2025-02-28", 41.5e9, "q3", "2025-03-11"),
              fact("2024-06-01", "2025-05-31", 57.4e9, "k", "2025-06-18", form="10-K")],
        "Revenues": [fact("2024-06-01", "2025-05-31", 57.4e9, "k", "2025-06-18", form="10-K")]})
    q = flow_series(df, METRICS_BY_NAME["revenue"]).query("period == 'Q'")
    q4 = q[q["end"] == "2025-05-31"]
    assert len(q4) == 1 and abs(q4.value.iloc[0] - 15.9e9) < 1 and q4.derived.iloc[0]
    assert q4.concept.iloc[0].endswith(rfc)                 # same concept on both sides of the subtraction


def test_different_concepts_are_never_subtracted():
    df = _frame({
        "RevenueFromContractWithCustomerExcludingAssessedTax": [fact("2024-01-01", "2024-09-30", 76e9, "q3", "2024-10-25")],
        "Revenues": [fact("2024-01-01", "2024-12-31", 110e9, "k", "2025-02-05", form="10-K")]})
    q = flow_series(df, METRICS_BY_NAME["revenue"]).query("period == 'Q'")
    assert q.empty                                          # no Q4 rather than a wrong one


def test_implausible_derived_quarter_is_dropped_but_normal_ones_kept():
    # IBM 2021: the 10-K's full year excludes the spun-off Kyndryl; the 10-Qs' nine months include it.
    def year(fy_start, quarters, nine_months, full_year, fy_form_filed):
        q1, q2, q3 = quarters
        s, e = pd.Timestamp(fy_start), pd.Timestamp(fy_start) + pd.DateOffset(years=1) - pd.Timedelta(days=1)
        ends = [s + pd.DateOffset(months=m) - pd.Timedelta(days=1) for m in (3, 6, 9)]
        return [fact(f"{s:%Y-%m-%d}", f"{ends[0]:%Y-%m-%d}", q1, "a", f"{ends[0] + pd.Timedelta(days=30):%Y-%m-%d}"),
                fact(f"{ends[0] + pd.Timedelta(days=1):%Y-%m-%d}", f"{ends[1]:%Y-%m-%d}", q2, "b", f"{ends[1] + pd.Timedelta(days=30):%Y-%m-%d}"),
                fact(f"{ends[1] + pd.Timedelta(days=1):%Y-%m-%d}", f"{ends[2]:%Y-%m-%d}", q3, "c", f"{ends[2] + pd.Timedelta(days=30):%Y-%m-%d}"),
                fact(f"{s:%Y-%m-%d}", f"{ends[2]:%Y-%m-%d}", nine_months, "c", f"{ends[2] + pd.Timedelta(days=30):%Y-%m-%d}"),
                fact(f"{s:%Y-%m-%d}", f"{e:%Y-%m-%d}", full_year, "k", fy_form_filed, form="10-K")]
    normal = year("2020-01-01", (18e9, 18e9, 17.5e9), 53.5e9, 73.5e9, "2021-02-20")
    spin = year("2021-01-01", (17.7e9, 18.7e9, 17.6e9), 54.0e9, 57.3e9, "2022-02-20")   # Q4 would be 3.3bn
    q = flow_series(_frame({"Revenues": normal + spin}), METRICS_BY_NAME["revenue"]).query("period == 'Q'")
    ends = set(q["end"].dt.strftime("%Y-%m-%d"))
    assert "2020-12-31" in ends                                     # a normal derived Q4 is kept
    assert "2021-12-31" not in ends                                 # the spin-off mismatch is dropped
