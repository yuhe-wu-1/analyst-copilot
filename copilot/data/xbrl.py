"""Financial data from EDGAR XBRL company facts, kept point-in-time.

Rules this module enforces:
  * As first reported: for each (concept, period) keep the value from the EARLIEST filing.
    Later restatements are ignored, because an investor on that date only saw the original.
  * Every value carries `filed`, the date it became public, so any as-of filter is exact.
  * Quarterly flows are derived when not reported directly:
      - Q4 = full year minus nine-month year-to-date (10-Ks don't report Q4 on its own)
      - 10-Q cash flow statements are year-to-date only, so Q2 = 6M YTD minus Q1, etc.
  * Companies switch XBRL concepts over time (e.g. SalesRevenueNet -> RevenueFromContract...
    after ASC 606). Each metric has a priority chain, resolved period by period.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from copilot.data.http import SecClient

COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"

QUARTER_DAYS = (80, 100)
ANNUAL_DAYS = (350, 380)
# A 12-month figure is a fiscal year only if it comes from an annual report or the company marks it
# as one. Some 10-Qs also report trailing twelve months (Amazon does), which are not fiscal years.
ANNUAL_FORMS = {"10-K", "10-K/A", "10-KT", "10-KT/A", "20-F", "20-F/A", "40-F", "40-F/A"}
# Lines that move gradually from quarter to quarter, so a derived quarter at less than half or
# more than double its neighbours is a calculation error. Not net income or cash flow: those swing
# for real (Intel lost $11bn in one quarter).
STABLE_LINES = {"revenue", "cogs", "gross_profit"}


@dataclass(frozen=True)
class Metric:
    name: str
    concepts: tuple[str, ...]  # "taxonomy:Concept", highest priority first
    unit: str
    kind: str                  # "flow" (summable over a period), "average" (over a period, not
                               # summable: never derived by subtraction), or "stock" (point in time)


G = "us-gaap:"
METRICS: tuple[Metric, ...] = (
    # Income statement / cash flow (flows)
    Metric("revenue", (G + "Revenues", G + "RevenueFromContractWithCustomerExcludingAssessedTax",
                       G + "RevenueFromContractWithCustomerIncludingAssessedTax",
                       G + "SalesRevenueNet", G + "SalesRevenueGoodsNet"), "USD", "flow"),
    Metric("cogs", (G + "CostOfRevenue", G + "CostOfGoodsAndServicesSold", G + "CostOfGoodsSold"), "USD", "flow"),
    Metric("gross_profit", (G + "GrossProfit",), "USD", "flow"),
    Metric("operating_income", (G + "OperatingIncomeLoss",), "USD", "flow"),
    Metric("net_income", (G + "NetIncomeLoss", G + "ProfitLoss"), "USD", "flow"),
    Metric("interest_expense", (G + "InterestExpense", G + "InterestExpenseNonoperating",
                                G + "InterestExpenseDebt"), "USD", "flow"),
    Metric("d_and_a", (G + "DepreciationDepletionAndAmortization", G + "DepreciationAndAmortization",
                       G + "DepreciationAmortizationAndAccretionNet"), "USD", "flow"),
    # Parts of D&A, for filers (e.g. Microsoft) that don't report a combined figure in us-gaap.
    Metric("depreciation", (G + "Depreciation", G + "DepreciationNonproduction"), "USD", "flow"),
    Metric("amortization_intangibles", (G + "AmortizationOfIntangibleAssets",), "USD", "flow"),
    Metric("sbc", (G + "ShareBasedCompensation", G + "AllocatedShareBasedCompensationExpense"), "USD", "flow"),
    # For the effective tax rate in a forward DCF. Pre-tax income before minority interest and
    # equity-method results, as most filers tag it; not the domestic/foreign parts.
    Metric("income_tax", (G + "IncomeTaxExpenseBenefit",), "USD", "flow"),
    Metric("pretax_income", (G + "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
                             G + "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments"),
           "USD", "flow"),
    # Banks: their core earnings line, and the positive evidence that a company IS a bank (see
    # financials.is_financial_company). Other companies almost never report it.
    Metric("net_interest_income", (G + "InterestIncomeExpenseNet",), "USD", "flow"),
    Metric("ocf", (G + "NetCashProvidedByUsedInOperatingActivities",
                   G + "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"), "USD", "flow"),
    Metric("capex", (G + "PaymentsToAcquirePropertyPlantAndEquipment",
                     G + "PaymentsToAcquireProductiveAssets"), "USD", "flow"),
    # Balance sheet (stocks)
    Metric("cash", (G + "CashAndCashEquivalentsAtCarryingValue",
                    G + "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"), "USD", "stock"),
    Metric("cash_and_st_investments", (G + "CashCashEquivalentsAndShortTermInvestments",), "USD", "stock"),
    Metric("short_term_investments", (G + "ShortTermInvestments", G + "MarketableSecuritiesCurrent",
                                      G + "AvailableForSaleSecuritiesDebtSecuritiesCurrent"), "USD", "stock"),
    Metric("receivables", (G + "AccountsReceivableNetCurrent", G + "ReceivablesNetCurrent"), "USD", "stock"),
    Metric("inventory", (G + "InventoryNet",), "USD", "stock"),
    Metric("payables", (G + "AccountsPayableCurrent",), "USD", "stock"),
    # Customer prepayments (subscriptions billed ahead): a source of working capital, large at
    # software companies. ASC 606 name first, the older one after.
    Metric("deferred_revenue_current", (G + "ContractWithCustomerLiabilityCurrent", G + "DeferredRevenueCurrent"),
           "USD", "stock"),
    Metric("total_assets", (G + "Assets",), "USD", "stock"),
    Metric("total_equity", (G + "StockholdersEquity",
                            G + "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"), "USD", "stock"),
    Metric("debt_noncurrent", (G + "LongTermDebtNoncurrent", G + "LongTermDebtAndCapitalLeaseObligations"), "USD", "stock"),
    Metric("debt_current", (G + "LongTermDebtCurrent", G + "DebtCurrent"), "USD", "stock"),
    Metric("short_term_borrowings", (G + "ShortTermBorrowings", G + "CommercialPaper"), "USD", "stock"),
    Metric("shares_outstanding", ("dei:EntityCommonStockSharesOutstanding",
                                  G + "CommonStockSharesOutstanding"), "shares", "stock"),
    # Fallback share count for multi-class companies whose total isn't reported as one number.
    Metric("diluted_shares", (G + "WeightedAverageNumberOfDilutedSharesOutstanding",), "shares", "average"),
)
METRICS_BY_NAME = {m.name: m for m in METRICS}


def fetch_companyfacts(client: SecClient, cik: int) -> dict:
    # Changes with every filing: 1-day TTL plus a frozen daily snapshot.
    return client.get_json(COMPANYFACTS_URL.format(cik=cik), ttl_seconds=86_400, snapshot=True)


def facts_frame(companyfacts: dict) -> pd.DataFrame:
    """Flatten companyfacts JSON into one row per reported fact."""
    rows = []
    for taxonomy, concepts in companyfacts.get("facts", {}).items():
        for concept, body in concepts.items():
            for unit, facts in body.get("units", {}).items():
                for f in facts:
                    rows.append({
                        "concept": f"{taxonomy}:{concept}",
                        "unit": unit,
                        "start": f.get("start"),
                        "end": f["end"],
                        "val": f["val"],
                        "accn": f["accn"],
                        "form": f.get("form"),
                        "fy": f.get("fy"),
                        "fp": f.get("fp"),
                        "filed": f["filed"],
                    })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for col in ("start", "end", "filed"):
        df[col] = pd.to_datetime(df[col])
    return df


def first_reported(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the earliest-filed value for each (concept, unit, start, end)."""
    keys = ["concept", "unit", "start", "end"]
    df = df.sort_values(["filed", "accn"])
    return df.drop_duplicates(subset=keys, keep="first").reset_index(drop=True)


def _days(start: pd.Series, end: pd.Series) -> pd.Series:
    return (end - start).dt.days + 1


def _resolve_priority(df: pd.DataFrame, metric: Metric) -> pd.DataFrame:
    """For each period keep only the highest-priority concept that reported it."""
    rank = {c: i for i, c in enumerate(metric.concepts)}
    df = df.assign(_rank=df["concept"].map(rank)).sort_values(["_rank", "filed"])
    df = df.drop_duplicates(subset=["start", "end"], keep="first")
    return df.drop(columns="_rank")


def _metric_facts(facts: pd.DataFrame, metric: Metric) -> pd.DataFrame:
    sub = facts[facts["concept"].isin(metric.concepts) & (facts["unit"] == metric.unit)]
    return first_reported(sub) if not sub.empty else sub


def flow_series(facts: pd.DataFrame, metric: Metric, derive: bool = True) -> pd.DataFrame:
    """Quarterly and annual values for a flow metric.

    Columns: metric, period ('Q' or 'FY'), start, end, value, filed, accn, concept, derived.
    """
    cols = ["metric", "period", "start", "end", "value", "filed", "accn", "concept", "derived"]
    allc = _metric_facts(facts, metric)
    allc = allc[allc["start"].notna()] if not allc.empty else allc
    if allc.empty:
        return pd.DataFrame(columns=cols)
    allc = allc.assign(days=_days(allc["start"], allc["end"]))
    sub = _resolve_priority(allc, metric)

    out = []
    annual = sub[sub["days"].between(*ANNUAL_DAYS)]
    if "form" in annual.columns:
        annual = annual[annual["form"].isin(ANNUAL_FORMS) | (annual.get("fp") == "FY")]
    for r in annual.itertuples():
        out.append((metric.name, "FY", r.start, r.end, r.val, r.filed, r.accn, r.concept, False))

    direct = sub[sub["days"].between(*QUARTER_DAYS)]
    have_q_end = set(direct["end"])
    for r in direct.itertuples():
        out.append((metric.name, "Q", r.start, r.end, r.val, r.filed, r.accn, r.concept, False))

    # Derive missing quarters from two cumulative periods sharing a start date AND a concept:
    # value(start..E1) - value(start..E0), where E1 - E0 is about one quarter. Done per concept,
    # before choosing one concept per period: a 10-K may report the full year under two concepts
    # while the 10-Qs used only one (Oracle, Alphabet). Choosing first would leave no matching
    # nine-month figure, and Q4 would silently go missing. Different concepts are never subtracted.
    if derive:
        rank = {c: i for i, c in enumerate(metric.concepts)}
        candidates: dict = {}
        for (concept, _start), grp in allc.groupby(["concept", "start"]):
            recs = list(grp.sort_values("end").itertuples())
            for i, later in enumerate(recs):
                if later.end in have_q_end:
                    continue
                for earlier in recs[:i]:
                    gap = (later.end - earlier.end).days
                    if QUARTER_DAYS[0] <= gap <= QUARTER_DAYS[1]:
                        cand = (rank[concept], metric.name, "Q", earlier.end + pd.Timedelta(days=1), later.end,
                                later.val - earlier.val, max(later.filed, earlier.filed), later.accn, concept, True)
                        if later.end not in candidates or cand[0] < candidates[later.end][0]:
                            candidates[later.end] = cand
                        break
        # A derived quarter is full year minus nine months from DIFFERENT filings. After a spin-off or
        # restatement the two describe different companies: IBM's 2021 10-K excludes Kyndryl, its
        # 2021 10-Qs include it, and the subtraction gave Q4 revenue of $3.3bn instead of ~$16.7bn.
        # For lines that are stable quarter to quarter, drop a derived value far from the quarters
        # before it: a missing quarter is reported by the health check; a wrong one isn't.
        if metric.name in STABLE_LINES:
            direct_by_end = {r.end: r.val for r in direct.itertuples()}
            kept = {}
            for end, c in candidates.items():
                prior = [v for e, v in direct_by_end.items() if end - pd.Timedelta(days=300) <= e < end]
                if len(prior) >= 2:
                    avg = sum(prior) / len(prior)
                    if avg > 0 and not (0.5 * avg <= c[5] <= 2.0 * avg):
                        continue
                kept[end] = c
            candidates = kept
        out += [c[1:] for c in candidates.values()]

    res = pd.DataFrame(out, columns=cols)
    return res.sort_values(["period", "end"]).reset_index(drop=True)


def stock_series(facts: pd.DataFrame, metric: Metric) -> pd.DataFrame:
    """Point-in-time balances. Columns match flow_series (start is empty, period 'I')."""
    cols = ["metric", "period", "start", "end", "value", "filed", "accn", "concept", "derived"]
    sub = _metric_facts(facts, metric)
    sub = sub[sub["start"].isna()] if not sub.empty else sub
    if sub.empty:
        return pd.DataFrame(columns=cols)
    sub = _resolve_priority(sub, metric)
    res = pd.DataFrame({
        "metric": metric.name, "period": "I", "start": pd.NaT, "end": sub["end"],
        "value": sub["val"], "filed": sub["filed"], "accn": sub["accn"],
        "concept": sub["concept"], "derived": False,
    })
    return res.sort_values("end").reset_index(drop=True)


# Banks don't report one revenue line each quarter: they report net interest income and
# noninterest income separately. Their sum is a bank's total net revenue. Checked on JPM: equal to
# its reported annual "Revenues" to the dollar in every year 2018-2025.
BANK_REVENUE_PARTS = (METRICS_BY_NAME["net_interest_income"],
                      Metric("_noninterest_income", (G + "NoninterestIncome",), "USD", "flow"))


def _bank_revenue(facts: pd.DataFrame, have: pd.DataFrame) -> pd.DataFrame:
    """Revenue for periods with no revenue figure but both bank revenue parts. Only fills gaps:
    a reported revenue figure is never replaced."""
    nii, nonii = (flow_series(facts, m) for m in BANK_REVENUE_PARTS)
    if nii.empty or nonii.empty:
        return pd.DataFrame()
    keys = ["period", "start", "end"]
    both = nii.merge(nonii, on=keys, suffixes=("_a", "_b"))
    if not have.empty:
        both = both.merge(have[keys].drop_duplicates(), on=keys, how="left", indicator=True)
        both = both[both["_merge"] == "left_only"]
    if both.empty:
        return pd.DataFrame()
    return pd.DataFrame({
        "metric": "revenue", "period": both["period"], "start": both["start"], "end": both["end"],
        "value": both["value_a"] + both["value_b"],
        "filed": both[["filed_a", "filed_b"]].max(axis=1),      # public only once both parts were
        "accn": both["accn_a"], "concept": "derived:InterestIncomeExpenseNet+NoninterestIncome",
        "derived": both["derived_a"] | both["derived_b"],
    })


def build_panel(facts: pd.DataFrame, metrics: tuple[Metric, ...] = METRICS) -> pd.DataFrame:
    """All metrics in one long table. This is what gets stored and what later stages read."""
    parts = []
    for m in metrics:
        if m.kind == "stock":
            s = stock_series(facts, m)
        else:
            s = flow_series(facts, m, derive=(m.kind == "flow"))
        if m.name == "revenue":
            bank = _bank_revenue(facts, s)
            if not bank.empty:
                s = pd.concat([s, bank], ignore_index=True) if not s.empty else bank
        if not s.empty:
            parts.append(s)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def as_of(panel: pd.DataFrame, when) -> pd.DataFrame:
    """Only values that were public at `when`.

    companyfacts gives a filing DATE, not a time, so we are conservative: a value filed on day D
    counts as known from D+1 00:00. That can make a value one day late, never one day early.
    Most 10-Q/10-K filings are accepted after the close, so the cost is usually nil.
    """
    ts = pd.Timestamp(when)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("America/New_York").tz_localize(None)
    return panel[panel["filed"] + pd.Timedelta(days=1) <= ts]


def latest(panel: pd.DataFrame, metric: str, period: str, when) -> pd.Series | None:
    """Most recent value of a metric known on `when`, or None."""
    sub = as_of(panel, when)
    sub = sub[(sub["metric"] == metric) & (sub["period"] == period)]
    if sub.empty:
        return None
    return sub.sort_values("end").iloc[-1]
