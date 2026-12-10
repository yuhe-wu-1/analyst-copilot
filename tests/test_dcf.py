"""Forward DCF: arithmetic against hand calculations and the reverse DCF, the assumptions file,
history defaults, and the checks. Offline; synthetic company data."""
from dataclasses import replace
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from copilot.analysis import dcf as D
from copilot.analysis import valuation as V

ET = ZoneInfo("America/New_York")
QE = pd.date_range("2023-03-31", periods=12, freq="QE")
WHEN = datetime(2026, 3, 15, 12, tzinfo=ET)
NO_SPLITS = pd.DataFrame(columns=["ticker", "date", "ratio"])


def _r(metric, period, end, value, filed_lag=30):
    e = pd.Timestamp(end)
    return {"metric": metric, "period": period, "end": e,
            "start": e - pd.Timedelta(days=90) if period == "Q" else pd.NaT,
            "value": value, "filed": e + pd.Timedelta(days=filed_lag), "accn": "a", "concept": metric, "derived": False}


def panel(bank=False, deferred=None):
    """Revenue 100 a quarter growing 2% a quarter; EBIT margin 30%; tax 20% of pre-tax income (= EBIT);
    D&A 5%, capex 4% of revenue; receivables 40, inventory 20, payables 30 (NWC 30 = 7.5% of a 400 year)."""
    rows = []
    for i, e in enumerate(QE):
        rev = 100.0 * 1.02 ** i
        rows += [_r("revenue", "Q", e, rev), _r("operating_income", "Q", e, 0.30 * rev),
                 _r("pretax_income", "Q", e, 0.30 * rev), _r("income_tax", "Q", e, 0.06 * rev),
                 _r("net_income", "Q", e, 0.24 * rev), _r("d_and_a", "Q", e, 0.05 * rev),
                 _r("ocf", "Q", e, 0.29 * rev), _r("capex", "Q", e, 0.04 * rev),
                 _r("receivables", "I", e, 40.0), _r("inventory", "I", e, 20.0), _r("payables", "I", e, 30.0),
                 _r("cash", "I", e, 50.0), _r("debt_noncurrent", "I", e, 150.0),
                 *([_r("deferred_revenue_current", "I", e, deferred)] if deferred is not None else []),
                 _r("shares_outstanding", "I", e + pd.Timedelta(days=25), 100.0, filed_lag=5)]
        if bank:
            rows.append(_r("net_interest_income", "Q", e, 0.5 * rev))
    df = pd.DataFrame(rows)
    if bank:       # as JPM files: no operating income, capex, cost of goods or gross profit
        df = df[~df["metric"].isin(["operating_income", "capex"])]
    return df


def px(price=20.0):
    d = pd.bdate_range("2023-01-01", "2026-03-31")
    return pd.DataFrame({"ticker": "ABC", "date": d, "close": price, "adj_close": price, "volume": 1.0})


def A(**kw):
    base = dict(revenue_growth=(0.05,) * 5, ebit_margin=(0.30,) * 5, tax_rate=0.20, da_pct_revenue=0.05,
                capex_pct_revenue=0.04, nwc_pct_revenue=0.0, wacc=0.09, terminal_growth=0.03)
    base.update(kw)
    n = len(base["revenue_growth"])
    for k in ("da_pct_revenue", "capex_pct_revenue"):
        if not isinstance(base[k], tuple):
            base[k] = (base[k],) * n
    return D.Assumptions(**base)


# ---------- arithmetic ----------

def test_two_years_by_hand():
    a = A(revenue_growth=(0.10, 0.10), ebit_margin=(0.20, 0.20), tax_rate=0.25, da_pct_revenue=0.05,
          capex_pct_revenue=0.06, nwc_pct_revenue=0.10, wacc=0.10, terminal_growth=0.02)
    ev, d = D.enterprise_value(100.0, a)
    p = d["projection"]
    # year 1: revenue 110, EBIT 22, NOPAT 16.5, +D&A 5.5, -capex 6.6, -dNWC 0.1 x 10 = 1.0 -> 14.4
    # year 2: revenue 121, EBIT 24.2, NOPAT 18.15, +6.05, -7.26, -1.1 -> 15.84
    assert list(p["fcf"].round(6)) == [14.4, 15.84]
    terminal = 15.84 * 1.02 / 0.08
    assert d["terminal_value"] == pytest.approx(terminal)
    assert ev == pytest.approx(14.4 / 1.1 + 15.84 / 1.1 ** 2 + terminal / 1.1 ** 2)
    assert d["exit_ev_ebitda"] == pytest.approx(terminal / (24.2 + 6.05))


def test_constant_margin_case_equals_the_reverse_dcf_formula():
    """With no working capital and constant growth, FCF is a constant share of revenue, so the forward
    DCF must equal valuation.dcf_value for the same 10 years."""
    a = A(revenue_growth=(0.07,) * 10, ebit_margin=(0.30,) * 10)
    fcf_margin = 0.30 * (1 - 0.20) + 0.05 - 0.04
    ev, _ = D.enterprise_value(1000.0, a)
    assert ev == pytest.approx(V.dcf_value(1000.0, 0.07, fcf_margin, 0.09, 0.03, 10))
    assert V.implied_growth(ev, 1000.0, fcf_margin) == pytest.approx(0.07, abs=1e-6)


def test_implied_growth_round_trip():
    a = A(revenue_growth=(0.12, 0.10, 0.08, 0.06, 0.05), nwc_pct_revenue=0.08)
    ev_at_7 = D.enterprise_value(500.0, replace(a, revenue_growth=(0.07,) * 5))[0]
    assert D.implied_constant_growth(ev_at_7, 500.0, a) == pytest.approx(0.07, abs=1e-6)


def test_working_capital_and_mid_year_move_value_the_right_way():
    ev0, _ = D.enterprise_value(100.0, A())
    assert D.enterprise_value(100.0, A(nwc_pct_revenue=0.2))[0] < ev0      # growth ties up cash
    assert D.enterprise_value(100.0, A(mid_year=True))[0] > ev0            # cash arrives earlier


def test_negative_terminal_cash_flow_stops_the_calculation():
    with pytest.raises(D.DCFError, match="not positive"):
        D.enterprise_value(100.0, A(ebit_margin=(0.02,) * 5, capex_pct_revenue=0.10))


def test_sensitivity_centre_is_the_base_case_and_impossible_cells_are_blank():
    a = A(wacc=0.06, terminal_growth=0.04)
    s = D.sensitivity(100.0, a, net_debt=10.0, shares=5.0)
    ev, _ = D.enterprise_value(100.0, a)
    assert s.loc[0.06, 0.04] == pytest.approx((ev - 10.0) / 5.0)
    assert np.isnan(s.loc[0.05, 0.05])                       # terminal growth not below WACC
    assert s.loc[0.07, 0.04] < s.loc[0.06, 0.04] < s.loc[0.06, 0.045]


# ---------- history and the file ----------

def test_history_defaults_from_the_company_filings():
    h = D.history(panel(), WHEN)
    avg = h["averages"]
    assert avg["ebit_margin"] == pytest.approx(0.30) and avg["tax_rate"] == pytest.approx(0.20)
    assert avg["da_pct_revenue"] == pytest.approx(0.05) and avg["capex_pct_revenue"] == pytest.approx(0.04)
    assert h["n_years_averaged"] == 3
    assert h["growth_max_5y"] == pytest.approx(1.02 ** 4 - 1)
    assert h["total_debt"] == 150.0 and h["liquid_assets"] == 50.0


def test_banks_are_refused():
    with pytest.raises(D.DCFError, match="bank or insurer"):
        D.history(panel(bank=True), WHEN)


def _file(tmp_path, text):
    p = tmp_path / "ABC.toml"
    p.write_text(text)
    return p


def test_file_scenarios_inherit_and_record_where_each_value_came_from(tmp_path):
    raw = D.load_file(_file(tmp_path, """
wacc = 0.10
[base]
revenue_growth = [0.08, 0.07, 0.06]
[bull]
revenue_growth = [0.12, 0.10, 0.09]
ebit_margin = 0.33
[bear]
revenue_growth = [0.03, 0.03, 0.02]
"""))
    s = D.build(raw, D.history(panel(), WHEN))
    assert set(s) == {"base", "bull", "bear"}
    assert s["bull"].ebit_margin == (0.33,) * 3 and s["bull"].sources["ebit_margin"] == D.YOU
    assert s["base"].ebit_margin == pytest.approx((0.30,) * 3) and s["base"].sources["ebit_margin"] == D.HISTORY
    assert s["bear"].wacc == 0.10 and s["bear"].tax_rate == pytest.approx(0.20)
    assert s["bear"].sources["tax_rate"] == D.HISTORY


@pytest.mark.parametrize("text, message", [
    ("[base]\nrevenue_growht = [0.1]\nrevenue_growth = [0.1]", "unknown setting 'revenue_growht'"),
    ("[base]\nrevenue_growth = [14, 12]", "outside"),                        # 14 instead of 0.14
    ("[base]\nebit_margin = 0.3", "needs revenue_growth"),
    ("wacc = 0.05\nterminal_growth = 0.05\n[base]\nrevenue_growth = [0.1]", "outside|below WACC"),
    ("[base]\nrevenue_growth = [0.1, 0.1]\nebit_margin = [0.3]", "has 1 values"),
    ("revenue_growth = [0.1", "not valid TOML"),
])
def test_bad_files_are_rejected_with_the_reason(tmp_path, text, message):
    with pytest.raises(D.DCFError, match=message):
        D.build(D.load_file(_file(tmp_path, text)), D.history(panel(), WHEN))


def test_template_is_valid_toml_and_needs_your_growth(tmp_path):
    t = D.template("ABC", D.history(panel(), WHEN))
    assert "ebit_margin       = 0.300" in t
    with pytest.raises(D.DCFError, match="needs revenue_growth"):
        D.load_file(_file(tmp_path, t))
    filled = t.replace("# revenue_growth = [0.10, 0.09, 0.08, 0.07, 0.06]", "revenue_growth = [0.10, 0.09, 0.08, 0.07, 0.06]")
    assert set(D.build(D.load_file(_file(tmp_path, filled)), D.history(panel(), WHEN))) == {"base"}


# ---------- the whole run ----------

def test_run_bridges_to_equity_per_share_and_finds_what_the_market_implies():
    raw = {"base": {"revenue_growth": [0.08] * 5}}
    r = D.run(panel(), px(), NO_SPLITS, "ABC", WHEN, raw)
    b = r["scenarios"]["base"]
    assert r["net_debt"] == pytest.approx(100.0)                 # 150 debt - 50 cash
    assert b["equity_value"] == pytest.approx(b["enterprise_value"] - 100.0)
    assert b["per_share"] == pytest.approx(b["equity_value"] / 100.0)
    assert b["upside"] == pytest.approx(b["per_share"] / 20.0 - 1)
    # The market's EV (2,000 + 100) valued with the base case's own margins at the implied growth:
    g = r["market_implied_growth"]
    a = b["assumptions"]
    assert D.enterprise_value(r["revenue0"], replace(a, revenue_growth=(g,) * 5))[0] == pytest.approx(2100.0, rel=1e-6)
    assert r["sensitivity"].loc[0.09, 0.03] == pytest.approx(b["per_share"])


def test_checks_name_assumptions_that_need_a_reason():
    raw = {"wacc": 0.06, "terminal_growth": 0.045, "base": {"revenue_growth": [0.25] * 5, "ebit_margin": 0.40}}
    w = " | ".join(D.run(panel(), px(), NO_SPLITS, "ABC", WHEN, raw)["warnings"])
    assert "terminal value is" in w and "within 2 points" in w and "long-run growth" in w
    assert "above anything in the last 5 years" in w and "5-year high" in w


def test_point_in_time():
    """A year earlier, the TTM revenue and averages are those known then."""
    early = D.history(panel(), datetime(2025, 3, 15, 12, tzinfo=ET))
    late = D.history(panel(), WHEN)
    assert early["quarter_end"] == pd.Timestamp("2024-12-31") and late["quarter_end"] == pd.Timestamp("2025-12-31")
    assert early["revenue_ttm"] < late["revenue_ttm"]


def test_report_prints_every_scenario_and_the_market_comparison():
    from scripts.dcf import report
    raw = {"base": {"revenue_growth": [0.08] * 5}, "bear": {"revenue_growth": [0.02] * 5}}
    text = report(D.run(panel(), px(), NO_SPLITS, "ABC", WHEN, raw))
    assert "[base]" in text and "[bear]" in text and "3-year average (history, not a forecast)" in text
    assert "What the market implies" in text and "a share" in text and "nothing here is a recommendation" in text


# ---------- per-year capex and D&A, and the checks they need (found on Microsoft) ----------

def test_capex_and_da_can_change_year_by_year_and_the_last_year_carries_on():
    a = A(revenue_growth=(0.0, 0.0), capex_pct_revenue=(0.20, 0.10), da_pct_revenue=(0.05, 0.08))
    ev, d = D.enterprise_value(100.0, a)
    p = d["projection"]
    assert list(p["capex"]) == [20.0, 10.0] and list(p["d_and_a"]) == [5.0, 8.0]
    # terminal on year 2's cash flow: 30 x 0.8 + 8 - 10 = 22
    assert p["fcf"].iloc[-1] == pytest.approx(22.0)
    assert d["terminal_value"] == pytest.approx(22.0 * 1.03 / 0.06)


def test_file_takes_capex_per_year_and_rejects_mismatches(tmp_path):
    h = D.history(panel(), WHEN)
    s = D.build(D.load_file(_file(tmp_path, "[base]\nrevenue_growth = [0.1, 0.1, 0.1]\n"
                                   "capex_pct_revenue = [0.25, 0.2, 0.15]\n")), h)
    assert s["base"].capex_pct_revenue == (0.25, 0.2, 0.15)
    assert s["base"].da_pct_revenue == pytest.approx((0.05,) * 3)          # history, every year
    with pytest.raises(D.DCFError, match="capex_pct_revenue has 2 values"):
        D.build(D.load_file(_file(tmp_path, "[base]\nrevenue_growth = [0.1, 0.1, 0.1]\n"
                                         "capex_pct_revenue = [0.25, 0.2]\n")), h)
    with pytest.raises(D.DCFError, match="tax_rate must be one number"):
        D.build(D.load_file(_file(tmp_path, "[base]\nrevenue_growth = [0.1]\ntax_rate = [0.2]\n")), h)


def test_an_investment_peak_kept_forever_is_flagged_and_a_fading_one_is_not():
    """Microsoft, October 2026: capex 25% of revenue against D&A of 10%, held into the terminal value,
    gave $240 a share against a $525 price and an exit multiple of 6.4x against 21x today, with no
    warning. Both now warn; letting capex fade toward D&A clears the capex one."""
    hist = {"growth_max_5y": 0.30, "margin_max_5y": 0.50, "margin_min_5y": 0.40}
    val = {"ev_ebitda_ttm": 21.0}
    peak = A(revenue_growth=(0.15, 0.14, 0.12, 0.11, 0.10), ebit_margin=(0.457,) * 5, tax_rate=0.184,
             da_pct_revenue=0.099, capex_pct_revenue=0.253, nwc_pct_revenue=0.14)
    w = " | ".join(D.checks(peak, D.enterprise_value(331.8e9, peak)[1], hist, val))
    assert "under half of today's" in w and "heavy investment for slow growth" in w
    fade = replace(peak, capex_pct_revenue=(0.25, 0.22, 0.19, 0.16, 0.14), da_pct_revenue=(0.10, 0.11, 0.12, 0.12, 0.12))
    w2 = " | ".join(D.checks(fade, D.enterprise_value(331.8e9, fade)[1], hist, val))
    assert "heavy investment" not in w2
    assert D.enterprise_value(331.8e9, fade)[0] > D.enterprise_value(331.8e9, peak)[0] * 1.3


def test_deferred_revenue_is_a_source_of_working_capital():
    base = D.history(panel(), WHEN)["averages"]["nwc_pct_revenue"]
    with_def = D.history(panel(deferred=20.0), WHEN)["averages"]["nwc_pct_revenue"]
    assert with_def < base
    assert base - with_def == pytest.approx(20.0 / D.history(panel(), WHEN)["revenue_ttm"], rel=0.2)
