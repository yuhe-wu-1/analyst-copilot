"""The health check must catch the failures found on JPM, INTC and NVDA, which its first version
passed: a parse broken the same way in every filing, revenue that stops, and a bank's metrics."""
import pytest

from copilot.store import db
from scripts.check_company import run


def _filing(con, accn, t, form, rd, sections, acc="2026-02-10 21:00"):
    con.execute("INSERT INTO filings (accession_no, cik, ticker, form, filing_date, report_date, accepted_at_utc) "
                "VALUES (?, 1, ?, ?, ?, ?, ?)", [accn, t, form, acc[:10], rd, acc])
    for sec, paras in sections.items():
        for i, p in enumerate(paras):
            con.execute("INSERT INTO sections VALUES (?, ?, ?, ?)", [accn, sec, i, p])


def _rows(report):
    return {(area, check): (status, detail) for area, status, check, detail in report.rows}


@pytest.fixture
def con(tmp_path):
    return db.connect(tmp_path / "check.duckdb")


def test_a_parse_that_fails_identically_in_every_filing_is_caught(con):
    # Intel: MD&A captured as one short line in every filing; nothing looks unusual vs its own median.
    for i, rd in enumerate(["2024-12-28", "2025-12-27"]):
        _filing(con, f"k{i}", "INTC", "10-K", rd, {"mdna": ["See Management's Discussion on page 40."],
                                                   "risk_factors": ["Risk " * 3000]}, acc=f"{rd[:4]}-02-01 21:00")
    rows = _rows(run(con, ["INTC"])[0])
    status, detail = rows[("parsing", "required sections have real content (MD&A, and risk factors in 10-Ks)")]
    assert status == "FAIL" and "mdna" in detail


def test_a_cross_referenced_optional_section_is_a_warning(con):
    # NVIDIA 10-K: Item 8 just points to the statements later in the document.
    big = ["Management discussion " * 1000]
    _filing(con, "k1", "NVDA", "10-K", "2026-01-25", {"mdna": big, "risk_factors": big,
                                                      "financial_statements": ["See Item 15."]})
    rows = _rows(run(con, ["NVDA"])[0])
    assert rows[("parsing", "other key sections have real content")][0] == "WARN"


def test_revenue_that_stops_before_the_latest_filing_fails(con):
    _filing(con, "q1", "JPM", "10-Q", "2026-06-30", {"mdna": ["x " * 4000]}, acc="2026-08-06 21:00")
    con.execute("INSERT INTO financials VALUES ('JPM', 'revenue', 'Q', '2021-01-01', '2021-03-31', 30e9, '2021-05-01', 'a', 'c', false)")
    con.execute("INSERT INTO financials VALUES ('JPM', 'net_income', 'Q', '2026-04-01', '2026-06-30', 15e9, '2026-08-06', 'b', 'c', false)")
    rows = _rows(run(con, ["JPM"])[0])
    assert rows[("financials", "quarterly revenue reaches the latest filing")][0] == "FAIL"
    assert rows[("financials", "treated as a financial company (bank, insurer or broker)")][0] == "INFO"


def test_serious_parser_warnings_fail(con):
    _filing(con, "k1", "ABC", "10-K", "2025-12-31", {"mdna": ["m " * 9000], "risk_factors": ["r " * 9000]})
    con.execute("INSERT INTO parse_warnings VALUES ('k1', 'short section: mdna (1 paragraphs, 300 chars; expected >10,000)')")
    rows = _rows(run(con, ["ABC"])[0])
    assert rows[("parsing", "no parser warnings")][0] == "FAIL"


def test_a_section_that_ran_into_the_next_one_fails(con):
    # JPM 10-K before the fix: the financial statements swallowed the whole MD&A. Every size check
    # passed, because a run-on section is big, not small.
    mdna = [f"MD&A paragraph {i} about net interest income and credit costs in the quarter." * 2 for i in range(200)]
    notes = [f"Note paragraph {i} on loans measured at amortized cost net of the allowance." * 2 for i in range(300)]
    for i, rd in enumerate(["2023-12-31", "2024-12-31"]):
        _filing(con, f"k{i}", "JPM", "10-K", rd, {"mdna": mdna, "risk_factors": ["Risk " * 3000],
                                                 "financial_statements": mdna + notes}, acc=f"{rd[:4]}-02-20 21:00")
    status, detail = _rows(run(con, ["JPM"])[0])[("parsing", "sections don't overlap (no section ran on into the next)")]
    assert status == "FAIL" and "financial_statements + mdna: 200" in detail


def test_a_few_repeated_paragraphs_are_not_an_overlap(con):
    # Microsoft repeats its segment descriptions in Item 1 and the segment note: normal.
    seg = [f"Our segment {i} consists of products and services in our portfolio of cloud offerings." for i in range(12)]
    _filing(con, "k1", "MSFT", "10-K", "2025-06-30", {"business": seg + ["b " * 3000], "mdna": ["m " * 6000],
                                                      "risk_factors": ["r " * 6000], "financial_statements": seg + ["f " * 9000]})
    rows = _rows(run(con, ["MSFT"])[0])
    assert rows[("parsing", "sections don't overlap (no section ran on into the next)")][0] == "PASS"


def test_a_section_far_longer_than_usual_warns(con):
    # JPM 2018-2021 10-Qs: "risk factors" ran on through the statements (200k chars vs a few hundred).
    for i, rd in enumerate(["2022-03-31", "2023-03-31", "2024-03-31"]):
        _filing(con, f"q{i}", "JPM", "10-Q", rd, {"mdna": ["m " * 4000], "risk_factors": ["See the 10-K. " * 200]},
                acc=f"{rd[:4]}-05-01 21:00")
    _filing(con, "q9", "JPM", "10-Q", "2019-03-31", {"mdna": ["m " * 4000], "risk_factors": ["Note text. " * 20000]},
            acc="2019-05-01 21:00")
    status, detail = _rows(run(con, ["JPM"])[0])[("parsing", "no section much longer than usual (possible run-on parse)")]
    assert status == "WARN" and "2019-03-31 risk_factors" in detail


def test_10q_repeating_the_full_10k_risk_factors_is_normal(con):
    # Apple's 10-Qs repeated all the 10-K's risk factors until 2019, then listed only changes.
    _filing(con, "k1", "AAPL", "10-K", "2018-09-29", {"mdna": ["m " * 9000], "risk_factors": ["r " * 40000]})
    for i, rd in enumerate(["2018-03-31", "2020-03-28", "2021-03-27", "2022-03-26"]):
        risk = ["r " * 39000] if i == 0 else ["No material changes except as below. " * 100]
        _filing(con, f"q{i}", "AAPL", "10-Q", rd, {"mdna": ["m " * 4000], "risk_factors": risk}, acc=f"{rd[:4]}-05-01 21:00")
    rows = _rows(run(con, ["AAPL"])[0])
    assert rows[("parsing", "no section much longer than usual (possible run-on parse)")][0] == "PASS"
