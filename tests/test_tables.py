"""Number tables kept as readable rows; earnings releases in search."""
import pandas as pd
from bs4 import BeautifulSoup

from copilot.analysis import periods, rag
from copilot.analysis.rag import Chunk
from copilot.data.sections import parse_filing, parse_press_release, serialize_table
from copilot.store import db

SEGMENT = """<table>
<tr><td></td><td colspan=2>Three Months Ended December 31,</td><td colspan=2>Six Months Ended December 31,</td></tr>
<tr><td>(In millions)</td><td>2024</td><td>2023</td><td>2024</td><td>2023</td></tr>
<tr><td>Revenue</td></tr>
<tr><td>Intelligent Cloud</td><td>$</td><td>25,544</td><td>$</td><td>21,508</td><td>$</td><td>49,630</td><td>$</td><td>41,763</td></tr>
<tr><td>Total revenue</td><td>$</td><td>69,632</td><td>$</td><td>62,020</td><td>$</td><td>135,215</td><td>$</td><td>118,537</td></tr>
<tr><td>Operating margin</td><td></td><td>45</td><td>%</td><td>44</td><td>%</td><td>46</td><td>%</td><td>45</td><td>%</td></tr>
<tr><td>Other income (expense)</td><td></td><td>(2,288</td><td>)</td><td>(506</td><td>)</td><td>—</td><td></td><td>12</td></tr>
</table>"""


def _t(html):
    return serialize_table(BeautifulSoup(html, "lxml").find("table"), "Segment Results")


def test_values_carry_their_period_and_unit():
    t = _t(SEGMENT)
    assert t.startswith("Table: Segment Results (in millions):")
    assert "Revenue Intelligent Cloud: Three Months Ended December 31, 2024 $25,544 million;" in t
    assert "Six Months Ended December 31, 2023 $41,763 million" in t


def test_groups_end_at_totals_and_other_measures():
    t = _t(SEGMENT)
    assert "Total revenue: Three Months" in t and "Revenue Total revenue" not in t
    assert "Operating margin: Three Months Ended December 31, 2024 45%" in t     # not "$45 million"


def test_negatives_and_dashes():
    t = _t(SEGMENT)
    assert "-$2,288 million" in t and "Six Months Ended December 31, 2024 nil" in t


def test_long_tables_split_into_parts():
    rows = "".join(f"<tr><td>Line item {i}</td><td>$</td><td>{i},000</td><td>{i},100</td></tr>" for i in range(80))
    t = serialize_table(BeautifulSoup(f"<table><tr><td></td><td>2025</td><td>2024</td></tr>{rows}</table>",
                                      "lxml").find("table"))
    parts = t.split("\n")
    assert len(parts) > 1 and all(len(p) < 1700 for p in parts) and "(continued)" in parts[1]


FILING = """<html><body>
<p>Item 7. Management's Discussion and Analysis of Financial Condition and Results of Operations</p>
<p>Revenue increased 18% to $412 million, driven by Security subscriptions and higher pricing across the portfolio.</p>
<p>SEGMENT RESULTS</p>
<table><tr><td></td><td>2025</td><td>2024</td></tr>
<tr><td>Security revenue (in millions)</td><td>$</td><td>412</td><td>$</td><td>349</td></tr></table>
<p>Gross margin decreased to 61% due to higher datacenter costs incurred during the fiscal year.</p>
<p>Item 8. Financial Statements and Supplementary Data</p>
<p>Revenue is recognized ratably over the subscription term for all of our cloud contracts.</p>
</body></html>"""


def test_ordinary_sections_are_identical_with_tables_kept():
    a, b = parse_filing(FILING, "10-K", keep_tables=False), parse_filing(FILING, "10-K")
    for name, body in a.sections.items():
        assert b.sections[name] == body
    assert set(b.sections) - set(a.sections) == {"mdna_tables"}


def test_table_goes_to_the_section_it_appeared_in_with_its_title():
    t = parse_filing(FILING, "10-K").sections["mdna_tables"]
    assert t == ["Table: SEGMENT RESULTS (in millions): Security revenue (in millions): 2025 $412 million; "
                 "2024 $349 million."]


def test_press_release_sections():
    pr = parse_press_release("""<p>Fourth quarter revenue was $69.6 billion, up 12% from the fourth quarter
        a year ago, driven by growth in the cloud business across all regions.</p>
        <table><tr><td></td><td>Q4 2025</td><td>Q4 2024</td></tr>
        <tr><td>Revenue</td><td>$</td><td>69,632</td><td>$</td><td>62,020</td></tr></table>""")
    assert pr.sections["press_release"][0].startswith("Fourth quarter revenue was $69.6 billion")
    assert pr.sections["press_release_tables"] == ["Table: Revenue: Q4 2025 $69,632; Q4 2024 $62,020."]


def _db(tmp_path):
    con = db.connect(tmp_path / "t.duckdb")
    rows = [("k25", "MSFT", "10-K", "2025-06-30", "2025-07-30"), ("q1", "MSFT", "10-Q", "2025-09-30", "2025-10-29"),
            ("e1", "MSFT", "8-K", "2025-10-29", "2025-10-29"), ("e4", "MSFT", "8-K", "2025-07-30", "2025-07-30")]
    for a, t, f, d, acc in rows:
        con.execute("INSERT INTO filings (accession_no, ticker, form, report_date, accepted_at_utc) VALUES (?,?,?,?,?)",
                    [a, t, f, d, pd.Timestamp(acc) + pd.Timedelta(hours=21)])
    con.executemany("INSERT INTO sections VALUES (?,?,?,?)", [
        ("k25", "mdna", 0, "Annual MD&A text."), ("k25", "mdna_tables", 0, "Table: Revenue: 2025 $1 million."),
        ("q1", "mdna", 0, "Quarter MD&A text."), ("e1", "press_release", 0, "First quarter results."),
        ("e4", "press_release", 0, "Fourth quarter results.")])
    return con


def test_change_detection_and_briefs_dont_see_search_only_sections(tmp_path):
    con = _db(tmp_path)
    assert db.load_sections(con, "k25") == {"mdna": ["Annual MD&A text."]}
    assert "mdna_tables" in db.load_sections(con, "k25", include_search_only=True)
    assert db.load_sections(con, "e1") == {}


def test_releases_are_relabelled_with_the_quarter_they_report(tmp_path):
    df = db.sections_for_rag(_db(tmp_path), ["MSFT"])
    got = dict(zip(df["accession_no"], df["report_date"].dt.strftime("%Y-%m-%d")))
    assert got["e1"] == "2025-09-30" and got["e4"] == "2025-06-30"     # Q1 FY26 and Q4 FY25


def test_release_quarter_from_fiscal_calendar_when_10q_missing(tmp_path):
    con = _db(tmp_path)
    con.execute("INSERT INTO filings (accession_no, ticker, form, report_date, accepted_at_utc) "
                "VALUES ('e2', 'MSFT', '8-K', '2026-01-28', '2026-01-28 21:00')")
    con.execute("INSERT INTO sections VALUES ('e2', 'press_release', 0, 'Second quarter results.')")
    df = db.sections_for_rag(con, ["MSFT"])
    assert df.loc[df.accession_no == "e2", "report_date"].dt.strftime("%Y-%m-%d").iloc[0] == "2025-12-31"


def test_a_period_means_its_10q_and_its_release(tmp_path):
    chunks = rag.build_chunks(db.sections_for_rag(_db(tmp_path), ["MSFT"]))
    pf = periods.resolve(chunks, "What did they say last quarter?", pd.Timestamp("2025-11-15"))
    assert {c.accession_no for c in pf.kept} == {"q1", "e1"}
    pf = periods.resolve(chunks, "in the latest 10-Q", pd.Timestamp("2025-11-15"))
    assert {c.accession_no for c in pf.kept} == {"q1"}
    pf = periods.resolve(chunks, "in Q4 fiscal 2025", pd.Timestamp("2025-11-15"))
    assert {c.accession_no for c in pf.kept} == {"k25", "e4"}


def test_table_parts_are_one_chunk_each(tmp_path):
    chunks = rag.build_chunks(db.sections_for_rag(_db(tmp_path), ["MSFT"]))
    assert [c.text for c in chunks if c.section == "mdna_tables"] == ["Table: Revenue: 2025 $1 million."]
