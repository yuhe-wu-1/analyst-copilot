from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from copilot.analysis import valuation as V

ET = ZoneInfo("America/New_York")
QE = pd.to_datetime(["2024-03-31", "2024-06-30", "2024-09-30", "2024-12-31",
                     "2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"])


def _r(metric, period, end, value, filed_lag=30):
    e = pd.Timestamp(end)
    return {"metric": metric, "period": period, "end": e,
            "start": e - pd.Timedelta(days=90) if period == "Q" else pd.NaT,
            "value": value, "filed": e + pd.Timedelta(days=filed_lag), "accn": "a", "concept": metric, "derived": False}


def panel(shares_rows=True):
    rows = []
    for e in QE:
        rows += [_r("revenue", "Q", e, 100.0), _r("net_income", "Q", e, 20.0), _r("operating_income", "Q", e, 30.0),
                 _r("d_and_a", "Q", e, 5.0), _r("ocf", "Q", e, 28.0), _r("capex", "Q", e, 3.0),
                 _r("cash", "I", e, 50.0), _r("debt_noncurrent", "I", e, 150.0)]
        if shares_rows:
            rows.append(_r("shares_outstanding", "I", e + pd.Timedelta(days=25), 100.0, filed_lag=5))
        else:
            rows.append(_r("diluted_shares", "Q", e, 100.0))
    return pd.DataFrame(rows)


def px(ticker="ABC", price=10.0):
    d = pd.bdate_range("2024-01-01", "2026-03-31")
    return pd.DataFrame({"ticker": ticker, "date": d, "close": price, "adj_close": price, "volume": 1.0})


WHEN = datetime(2026, 3, 15, 12, tzinfo=ET)


def test_market_cap_ev_and_multiples():
    v = V.valuation_snapshot(panel(), px(), pd.DataFrame(columns=["ticker", "date", "ratio"]), "ABC", WHEN)
    assert v["market_cap"] == pytest.approx(1000)
    assert v["enterprise_value"] == pytest.approx(1000 + 150 - 50)
    assert v["pe_ttm"] == pytest.approx(1000 / 80)
    assert v["ev_ebitda_ttm"] == pytest.approx(1100 / 140)
    assert v["fcf_yield_ttm"] == pytest.approx(100 / 1000)


def test_split_after_share_count_is_applied():
    """Shares reported pre-split; prices are split-adjusted, so shares must be scaled up."""
    splits = pd.DataFrame({"ticker": ["ABC"], "date": [pd.Timestamp("2026-02-01")], "ratio": [4.0]})
    v = V.valuation_snapshot(panel(), px(price=2.5), splits, "ABC", WHEN)   # 10 / 4 in new units
    assert v["shares"] == pytest.approx(400)
    assert v["market_cap"] == pytest.approx(1000)                          # unchanged by the split


def test_diluted_shares_fallback():
    v = V.valuation_snapshot(panel(shares_rows=False), px(), None, "ABC", WHEN)
    assert v["market_cap"] == pytest.approx(1000) and "diluted" in v["share_source"]


def test_implied_growth_recovers_known_growth():
    ev = V.dcf_value(revenue0=400, growth=0.12, fcf_margin=0.25)
    assert V.implied_growth(ev, 400, 0.25) == pytest.approx(0.12, abs=1e-6)
    assert V.implied_growth(ev, 400, 0.25, wacc=0.10) > 0.12      # higher discount rate needs more growth
    assert V.implied_growth(ev, 400, -0.05) is None                # negative FCF: not meaningful


def test_reverse_dcf_and_history():
    p, prices = panel(), px()
    fin = V.snapshot(p, WHEN)
    val = V.valuation_snapshot(p, prices, None, "ABC", WHEN, fin=fin)
    r = V.reverse_dcf(p, val, fin, WHEN)
    assert r["fcf_margin_current"] == pytest.approx(0.25)
    assert r["implied_growth"] is not None
    hist = V.multiple_history(p, prices, None, "ABC", WHEN, years=2)
    assert len(hist) >= 12 and hist["pe_ttm"].notna().any()
    assert V.percentile_vs_history(hist["pe_ttm"].max(), hist["pe_ttm"]) == 1.0
