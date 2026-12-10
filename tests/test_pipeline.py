"""End to end through the database: two filings -> diff -> fundamentals -> classification."""
from datetime import date, datetime, timezone

from copilot.data.edgar import Filing
from copilot.data.sections import ParsedFiling
from copilot.data.xbrl import build_panel, facts_frame
from copilot.store import db
from scripts import analyze
from tests.test_classify import FakeLLM, ids_in, item
from tests.test_diff import ADDED, MOD_NEW, MOD_OLD, UNCHANGED
from tests.test_xbrl import COMPANYFACTS


def filing(acc, rd, accepted):
    return Filing(cik=1, ticker="TEST", accession_no=acc, form="10-K", filing_date=accepted.date(),
                  report_date=rd, accepted_at=accepted, primary_document="x.htm", items="", is_xbrl=True)


def test_pipeline(tmp_path, capsys):
    con = db.connect(tmp_path / "p.duckdb")
    old = filing("old", date(2022, 9, 30), datetime(2022, 11, 4, 20, tzinfo=timezone.utc))
    new = filing("new", date(2023, 9, 30), datetime(2023, 11, 3, 20, tzinfo=timezone.utc))
    db.upsert_filings(con, [old, new])
    db.save_sections(con, "old", ParsedFiling("10-K", {"risk_factors": [UNCHANGED, MOD_OLD]}))
    db.save_sections(con, "new", ParsedFiling("10-K", {"risk_factors": [UNCHANGED, MOD_NEW, ADDED]}))
    db.save_financials(con, "TEST", build_panel(facts_frame(COMPANYFACTS)))

    analyze.run_diffs(con, "TEST")
    types = sorted(r[0] for r in con.execute("SELECT change_type FROM filing_changes").fetchall())
    assert types == ["added", "modified"]

    analyze.run_fundamentals(con, "TEST")
    rev = con.execute("SELECT value FROM fundamentals WHERE accession_no='new' AND metric='revenue'").fetchone()
    assert rev == (115.0,)   # derived Q4 from the XBRL test data, visible the day after filing

    llm = FakeLLM(lambda u: {"items": [item(i, mat=3) for i in ids_in(u)]})
    analyze.run_classify(con, "TEST", limit=10, yes=True, llm=llm)
    assert con.execute("SELECT count(*) FROM change_labels").fetchone()[0] == 2
    analyze.run_classify(con, "TEST", limit=10, yes=True, llm=llm)   # nothing left: no new calls
    assert len(llm.calls) == 1

    analyze.print_material(con, "TEST")
    assert "Material changes" in capsys.readouterr().out


def test_risk_factors_classified_before_business(tmp_path):
    con = db.connect(tmp_path / "o.duckdb")
    old = filing("old", date(2022, 9, 30), datetime(2022, 11, 4, 20, tzinfo=timezone.utc))
    new = filing("new", date(2023, 9, 30), datetime(2023, 11, 3, 20, tzinfo=timezone.utc))
    db.upsert_filings(con, [old, new])
    db.save_sections(con, "old", ParsedFiling("10-K", {"business": [MOD_OLD], "risk_factors": [UNCHANGED]}))
    db.save_sections(con, "new", ParsedFiling("10-K", {"business": [MOD_NEW], "risk_factors": [UNCHANGED, ADDED]}))
    analyze.run_diffs(con, "TEST")
    from copilot.analysis import classify as clf
    first = db.unlabeled_changes(con, "TEST", clf.PROMPT_VERSION, limit=1)
    assert first.iloc[0]["section"] == "risk_factors"
