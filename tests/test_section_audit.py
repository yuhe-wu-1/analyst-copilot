"""The section audit: a repeatable sample across companies and forms, and an honest score."""
import pandas as pd
import pytest

from copilot.store import db
from scripts import section_audit as A


def _filing(con, accn, t, form, rd, sections):
    con.execute("INSERT INTO filings (accession_no, cik, ticker, form, filing_date, report_date, accepted_at_utc, url) "
                "VALUES (?, 1, ?, ?, ?, ?, ?, ?)", [accn, t, form, rd, rd, f"{rd} 21:00", f"https://sec.test/{accn}"])
    for sec, paras in sections.items():
        for i, p in enumerate(paras):
            con.execute("INSERT INTO sections VALUES (?, ?, ?, ?)", [accn, sec, i, p])


@pytest.fixture
def con(tmp_path):
    c = db.connect(tmp_path / "a.duckdb")
    for t in ("AAA", "BBB"):
        for y in (2023, 2024, 2025):
            _filing(c, f"{t}k{y}", t, "10-K", f"{y}-12-31",
                    {"business": ["Overview", "We make widgets."], "risk_factors": ["Risk one.", "Risk two."],
                     "mdna": ["MD&A starts.", "MD&A ends."], "mdna_tables": ["Revenue: 2025 $1"]})
            _filing(c, f"{t}q{y}", t, "10-Q", f"{y}-03-31", {"mdna": ["Quarter MD&A."]})
    return c


def test_export_samples_every_company_and_form_and_flags_missing_sections(con, tmp_path):
    out = tmp_path / "audit.csv"
    A.export(con, str(out), n=4, seed=1)
    df = pd.read_csv(out)
    assert set(zip(df.ticker, df.form)) == {("AAA", "10-K"), ("AAA", "10-Q"), ("BBB", "10-K"), ("BBB", "10-Q")}
    k = df[(df.form == "10-K") & (df.section == "mdna")].iloc[0]
    assert k.first_paragraph == "MD&A starts." and k.last_paragraph == "MD&A ends." and k.paragraphs == 2
    assert "mdna_tables" not in set(df.section)                       # tables aren't sections to audit
    fs = df[(df.form == "10-K") & (df.section == "financial_statements")].iloc[0]
    assert fs.first_paragraph == "(section not found)"
    again = tmp_path / "again.csv"
    A.export(con, str(again), n=4, seed=1)
    assert pd.read_csv(again).accession_no.tolist() == df.accession_no.tolist()   # repeatable


def test_score_counts_only_checked_rows_and_lists_wrong_boundaries(tmp_path, capsys):
    rows = [{"ticker": "AAA", "form": "10-K", "period": "2025-12-31", "section": s, "accession_no": "a1",
             "start_ok": st, "end_ok": en, "notes": ""}
            for s, st, en in [("mdna", "y", "y"), ("risk_factors", "y", "n"), ("business", "Y", "yes"),
                              ("financial_statements", "", "")]]
    path = tmp_path / "scored.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    done = A.score(str(path))
    out = capsys.readouterr().out
    assert len(done) == 3                                             # the unfilled row is ignored
    assert "Both correct:   67%" in out and "risk_factors: end wrong" in out
