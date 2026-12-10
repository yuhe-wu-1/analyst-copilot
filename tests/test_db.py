from copilot.data.sections import parse_filing
from copilot.data.xbrl import build_panel, facts_frame
from copilot.store import db
from tests.test_plumbing import _filing
from tests.test_sections import TEN_K
from tests.test_xbrl import COMPANYFACTS


def test_db_roundtrip(tmp_path):
    con = db.connect(tmp_path / "t.duckdb")
    f = _filing(form="10-K", items="")
    db.upsert_filings(con, [f, f])  # idempotent
    assert con.execute("SELECT count(*) FROM filings").fetchone()[0] == 1

    db.save_sections(con, f.accession_no, parse_filing(TEN_K, "10-K"))
    n = con.execute("SELECT count(*) FROM sections WHERE section='risk_factors'").fetchone()[0]
    assert n == 2

    panel = build_panel(facts_frame(COMPANYFACTS))
    db.save_financials(con, "AAPL", panel)
    db.save_financials(con, "AAPL", panel)  # re-run replaces, doesn't duplicate
    back = db.load_panel(con, "AAPL")
    assert len(back) == len(panel)


def test_old_change_labels_table_is_migrated_without_losing_rows(tmp_path):
    import duckdb
    path = tmp_path / "old.duckdb"
    old = duckdb.connect(str(path))
    old.execute("""CREATE TABLE change_labels (change_id VARCHAR PRIMARY KEY, model VARCHAR,
                   prompt_version VARCHAR, category VARCHAR, direction VARCHAR, materiality INTEGER,
                   rationale VARCHAR, labeled_at TIMESTAMP DEFAULT current_timestamp)""")
    old.execute("INSERT INTO change_labels VALUES ('c1','m','classify-v2','risk','neutral',1,'r',now())")
    old.close()
    con = db.connect(path)
    pk = con.execute("""SELECT constraint_column_names FROM duckdb_constraints()
                        WHERE table_name = 'change_labels' AND constraint_type = 'PRIMARY KEY'""").fetchone()[0]
    assert list(pk) == ["change_id", "prompt_version"]
    con.execute("INSERT INTO change_labels VALUES ('c1','m','classify-v4','risk','neutral',2,'r',now())")
    assert con.execute("SELECT count(*) FROM change_labels").fetchone()[0] == 2      # both versions kept
    assert con.execute("SELECT materiality FROM change_labels_latest").fetchall() == [(2,)]
    con.close()
    assert db.connect(path).execute("SELECT count(*) FROM change_labels").fetchone()[0] == 2  # idempotent


def test_counterpart_column_is_added_to_old_databases_and_saved(tmp_path):
    import duckdb
    from copilot.analysis.diff import Change, SectionDiff
    path = tmp_path / "old.duckdb"
    old = duckdb.connect(str(path))
    old.execute("""CREATE TABLE filing_changes (change_id VARCHAR PRIMARY KEY, accession_no VARCHAR,
        prior_accession_no VARCHAR, section VARCHAR, change_type VARCHAR, old_idx INTEGER, new_idx INTEGER,
        similarity DOUBLE, text_before VARCHAR, text_after VARCHAR, llm_eligible BOOLEAN)""")
    old.close()
    con = db.connect(path)
    ch = Change("mdna", "deleted", 0, None, "An old paragraph that is long enough to classify.", "", 0.0, "Its rewrite.")
    db.save_diff(con, "new1", "old1", [SectionDiff("mdna", 0.9, 1, 0, [ch])])
    assert con.execute("SELECT counterpart FROM filing_changes").fetchall() == [("Its rewrite.",)]


def test_briefs_use_the_current_version_and_never_evaluation_runs(tmp_path):
    from copilot.analysis.classify import PROMPT_VERSION
    con = db.connect(tmp_path / "v.duckdb")
    rows = [("c1", "classify-v3", 3, "2026-10-05 12:00"),        # older version, labeled LAST
            ("c1", PROMPT_VERSION, 2, "2026-10-01 12:00"),
            ("c1", f"{PROMPT_VERSION}#s2", 0, "2026-10-06 12:00"),   # repeat sample: evaluation only
            ("c1", "classify-v4@big-model", 1, "2026-10-07 12:00"),   # model test: evaluation only
            ("c2", "classify-v3", 1, "2026-09-01 12:00")]             # no current label: falls back
    for cid, v, m, t in rows:
        con.execute("INSERT INTO change_labels VALUES (?, 'm', ?, 'risk', 'neutral', ?, 'r', ?)", [cid, v, m, t])
    got = dict(con.execute("SELECT change_id, prompt_version FROM change_labels_latest").fetchall())
    assert got == {"c1": PROMPT_VERSION, "c2": "classify-v3"}
