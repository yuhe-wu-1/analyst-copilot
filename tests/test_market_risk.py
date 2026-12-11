"""Bank market-risk extraction: VaR tables, rate sensitivities, backtesting, methodology, flags."""
import pandas as pd
import pytest
from bs4 import BeautifulSoup

from copilot.analysis import market_risk as MR
from copilot.data.sections import serialize_table
from copilot.store import db


def _t(html, title):
    return serialize_table(BeautifulSoup(html, "lxml").find("table"), title)


def _var(q, prior, total, fx):
    rows = [("Fixed income", ["$", "40", "33", "48", "$", "38", "30", "45"]),
            ("Foreign exchange", [fx, "8", "16", "7", "5", "9"]),
            ("Diversification benefit to CIB trading VaR", ["(25", ")", "", "", "(22", ")", "", ""]),
            ("Total VaR", ["$", total, "50", "70", "$", "45", "40", "52"])]
    body = "".join(f"<tr><td>{n}</td>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>" for n, cells in rows)
    return _t(f"<table><tr><td></td><td colspan=3>Three months ended {q}</td><td colspan=3>Three months ended {prior}</td></tr>"
              f"<tr><td>(in millions)</td><td>Avg.</td><td>Min</td><td>Max</td><td>Avg.</td><td>Min</td><td>Max</td></tr>"
              f"{body}</table>", "Total VaR")


def _sens(q, prior, down):
    return _t(f"""<table><tr><td>(in millions)</td><td>{q}</td><td>{prior}</td></tr>
        <tr><td>+200 bps</td><td>1,200</td><td>900</td></tr><tr><td>-100 bps</td><td>{down}</td><td>200</td></tr></table>""",
              "Earnings-at-risk: net interest income sensitivity")


def _filing(q, prior, total, fx, down, exceptions, conf):
    return {"mdna_tables": [_var(q, prior, total, fx), _sens(q, prior, down)],
            "market_risk": [f"There were {exceptions} VaR backtesting exceptions during the period.",
                            f"VaR is calculated using a one-day holding period and a {conf}% confidence level."]}


def _rows():
    return (MR.extract_filing(_filing("June 30, 2025", "June 30, 2024", "45", "10", "150", "two", "95"),
                              "2025-06-30", "q2", "10-Q", "JPM")
            + MR.extract_filing(_filing("September 30, 2025", "September 30, 2024", "59", "16", "(700)", "6", "99"),
                                "2025-09-30", "q3", "10-Q", "JPM"))


def _get(s, metric, rt, stat, d):
    m = s[(s.metric == metric) & (s.risk_type == rt) & (s.stat == stat) & (s.period_end == pd.Timestamp(d))]
    return m["value"].tolist()


def test_var_by_risk_type_stat_and_period():
    s = MR.series(pd.DataFrame(_rows()))
    assert _get(s, "var", "total", "avg", "2025-09-30") == [59.0]
    assert _get(s, "var", "total", "high", "2025-09-30") == [70.0]
    assert _get(s, "var", "interest_rate", "avg", "2025-09-30") == [40.0]       # "Fixed income"
    assert _get(s, "var", "total", "avg", "2024-09-30") == [45.0]               # the comparative column


def test_partial_rows_are_dated_by_their_average_columns():
    """Regression: a diversification row with only averages lost its headings, so couldn't be dated."""
    s = MR.series(pd.DataFrame(_rows()))
    got = s[(s.metric == "var") & (s.risk_type == "diversification")]
    assert sorted(zip(got.period_end.dt.strftime("%Y-%m-%d"), got.value)) == [
        ("2024-06-30", -22.0), ("2024-09-30", -22.0), ("2025-06-30", -25.0), ("2025-09-30", -25.0)]


def test_sensitivities_with_signed_labels_and_negative_values():
    """Regression: rows labelled "+200 bps" weren't read, and a value starting "-$" ended a row early."""
    s = MR.series(pd.DataFrame(_rows()))
    assert _get(s, "nii_sensitivity", "+200bp", "value", "2025-09-30") == [1200.0]
    assert _get(s, "nii_sensitivity", "-100bp", "value", "2025-09-30") == [-700.0]


def test_every_var_value_is_read():
    rows = _rows()
    assert sum(r["metric"] == "var" and r["accession_no"] == "q3" for r in rows) == 20   # 3 full rows x 6 + 2 averages


@pytest.mark.parametrize("text, metric, value", [
    ("There were 6 VaR backtesting exceptions during the period.", "backtest_exceptions", 6),
    ("There were no backtesting exceptions in 2025.", "backtest_exceptions", 0),
    ("Actual losses exceeded VaR on two days during the year.", "backtest_exceptions", 2),
    ("The Firm had trading losses on 12 days during the quarter.", "loss_days", 12),
    ("VaR uses a 95% confidence level and a one-day horizon.", "var_confidence", 95),
    ("VaR uses a 99% confidence level and a ten-day holding period.", "var_horizon_days", 10),
])
def test_text_metrics(text, metric, value):
    got = [r for r in MR.extract_text([text], pd.Timestamp("2025-09-30"), "market_risk") if r["metric"] == metric]
    assert [r["value"] for r in got] == [value]


@pytest.mark.parametrize("label, want", [("+200 bps", "+200bp"), ("-100 basis points", "-100bp"),
                                          ("Up 100 basis points", "+100bp"), ("Down 25 bp", "-25bp")])
def test_rate_shocks(label, want):
    assert MR._shock(label) == want


def test_flags():
    flags = {f["flag"]: f["message"] for f in MR.flag_changes(MR.series(pd.DataFrame(_rows())))}
    assert flags["total_var_up"] == "total VaR (avg) rose 31%, from $45m to $59m"
    assert "fx VaR (avg) rose 60%" in flags["risk_type_var_up"]
    assert flags["backtest_exceptions_up"] == "backtesting exceptions rose from 2 to 6"
    assert "Basel yellow zone" in flags["backtest_yellow_zone"]
    assert "changed sign, from +150 to -700" in flags["sensitivity_sign_change"]
    assert "confidence level changed from 95 to 99" in flags["methodology_change"]


def test_no_flags_when_nothing_moves():
    rows = (MR.extract_filing(_filing("June 30, 2025", "June 30, 2024", "45", "10", "150", "two", "99"), "2025-06-30", "a", "10-Q", "X")
            + MR.extract_filing(_filing("September 30, 2025", "September 30, 2024", "46", "10", "160", "two", "99"),
                                "2025-09-30", "b", "10-Q", "X"))
    assert MR.flag_changes(MR.series(pd.DataFrame(rows))) == []


def test_script_end_to_end(tmp_path):
    from scripts import market_risk as S
    con = db.connect(tmp_path / "t.duckdb")
    for a, d, f in [("q2", "2025-06-30", _filing("June 30, 2025", "June 30, 2024", "45", "10", "150", "two", "95")),
                    ("q3", "2025-09-30", _filing("September 30, 2025", "September 30, 2024", "59", "16", "(700)", "6", "99"))]:
        con.execute("INSERT INTO filings (accession_no, ticker, form, report_date, accepted_at_utc) VALUES (?,?,?,?,?)",
                    [a, "JPM", "10-Q", d, pd.Timestamp(d) + pd.Timedelta(days=30)])
        for sec, paras in f.items():
            con.executemany("INSERT INTO sections VALUES (?,?,?,?)", [(a, sec, i, p) for i, p in enumerate(paras)])
    rows = S.extract_company(con, "JPM")
    assert db.save_risk_metrics(con, "JPM", rows) == len(rows) > 0
    assert con.execute("SELECT count(*) FROM risk_metrics WHERE metric = 'var'").fetchone()[0] > 0
    text, flags = S.report({"JPM": rows})
    assert "| JPM | 2 | 2 | 2 | 2 |" in text and "| 2025-09-30 | 59 | 70 | 50 |" in text and len(flags) == 6


def test_tables_are_found_in_any_section():
    """Citi's VaR tables sit in risk_factors_tables, not market_risk or mdna."""
    f = _filing("September 30, 2025", "September 30, 2024", "59", "16", "(700)", "6", "99")
    moved = {"risk_factors_tables": f["mdna_tables"], "financial_statements": f["market_risk"]}
    rows = MR.extract_filing(moved, "2025-09-30", "q3", "10-Q", "C")
    assert any(r["metric"] == "var" and r["value"] == 59.0 for r in rows)
    assert any(r["metric"] == "backtest_exceptions" and r["value"] == 6 for r in rows)


def _bac(period, v99, v95, fvo):
    """BAC-style: one table, VaR at 99 and 95 percent, a covered-positions total and a separate
    fair-value-option portfolio, as in the real filings' extracted labels."""
    html = (f"<table><tr><td></td><td colspan=2>Three Months Ended {period}</td></tr>"
            f"<tr><td>(Dollars in millions)</td><td>99 percent</td><td>95 percent</td></tr>"
            f"<tr><td>Interest rate</td><td>30</td><td>20</td></tr>"
            f"<tr><td>Total covered positions portfolio</td><td>{v99}</td><td>{v95}</td></tr>"
            f"<tr><td>Fair value option loans</td><td>{fvo}</td><td>5</td></tr></table>")
    return {"mdna_tables": [_t(html, "Market Risk VaR for Trading Activities")]}


def test_confidence_levels_and_portfolios_are_kept_apart():
    """Regression: BAC reports 99% and 95% VaR and several portfolios. They collapsed into one
    series, so one was kept arbitrarily and flags compared unlike numbers."""
    rows = (MR.extract_filing(_bac("June 30, 2025", 60, 40, 14), "2025-06-30", "a", "10-Q", "BAC")
            + MR.extract_filing(_bac("September 30, 2025", 62, 41, 20), "2025-09-30", "b", "10-Q", "BAC"))
    s = MR.series(pd.DataFrame(rows))
    tot = s[(s.metric == "var") & (s.risk_type == "total") & (s.period_end == "2025-09-30")]
    assert sorted(tot.basis) == ["95%", "99%"] or len(set(tot.basis)) == 2
    assert {b.split(" | ")[0] for b in tot.basis} == {"95%", "99%"}
    other = s[(s.risk_type == "other") & (s.period_end == "2025-09-30")]
    assert any("fair value option loans" in b for b in other.basis)
    flags = MR.flag_changes(s)
    assert not any("total VaR" in f["message"] and "rose" in f["message"] for f in flags)   # 60->62, 40->41: small
    big = (MR.extract_filing(_bac("June 30, 2025", 60, 40, 14), "2025-06-30", "a", "10-Q", "BAC")
           + MR.extract_filing(_bac("September 30, 2025", 90, 41, 14), "2025-09-30", "b", "10-Q", "BAC"))
    msgs = [f["message"] for f in MR.flag_changes(MR.series(pd.DataFrame(big)))]
    assert any("total VaR [99% | total covered positions portfolio] (value) rose 50%" in m for m in msgs)


def test_old_database_gets_the_basis_column(tmp_path):
    import duckdb
    path = tmp_path / "old.duckdb"
    c = duckdb.connect(str(path))
    c.execute("CREATE TABLE risk_metrics (ticker VARCHAR, accession_no VARCHAR, form VARCHAR, period_end DATE, "
              "metric VARCHAR, risk_type VARCHAR, stat VARCHAR, value DOUBLE, unit VARCHAR, label VARCHAR, source VARCHAR)")
    c.close()
    con = db.connect(path)
    n = db.save_risk_metrics(con, "BAC", [{"ticker": "BAC", "metric": "var", "value": 1.0, "basis": "99%"}])
    assert n == 1 and con.execute("SELECT basis FROM risk_metrics").fetchone()[0] == "99%"
