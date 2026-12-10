from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import pytest

from copilot.analysis import classify as clf
from copilot.analysis.classify import ChangeLabel
from copilot.data.sections import ParsedFiling
from copilot.store import db
from scripts import analyze, labels
from tests.test_pipeline import filing


def test_weighted_kappa():
    a = np.array([0, 1, 2, 3, 0, 1])
    assert labels.weighted_kappa(a, a) == pytest.approx(1.0)
    assert labels.weighted_kappa(a, 3 - a) < 0          # systematic opposite = worse than chance


@pytest.fixture
def con_with_labels(tmp_path):
    con = db.connect(tmp_path / "l.duckdb")
    old = filing("old", date(2022, 9, 30), datetime(2022, 11, 4, 20, tzinfo=timezone.utc))
    new = filing("new", date(2023, 9, 30), datetime(2023, 11, 3, 20, tzinfo=timezone.utc))
    db.upsert_filings(con, [old, new])
    base = [f"Paragraph number {i} describes a distinct risk about topic {i} in some detail here." for i in range(12)]
    edited = [p.replace("some detail", "much greater detail and new consequences") for p in base]
    db.save_sections(con, "old", ParsedFiling("10-K", {"risk_factors": base}))
    db.save_sections(con, "new", ParsedFiling("10-K", {"risk_factors": edited}))
    analyze.run_diffs(con, "TEST")
    ids = [r[0] for r in con.execute("SELECT change_id FROM filing_changes ORDER BY new_idx").fetchall()]
    lab = {cid: ChangeLabel(id=cid, category="risk", direction="deterioration", materiality=i % 4,
                            rationale="x") for i, cid in enumerate(ids)}
    db.save_labels(con, lab, "fake", clf.PROMPT_VERSION)
    return con, ids


def test_export_is_blind_and_stratified(con_with_labels, tmp_path):
    con, _ = con_with_labels
    out = tmp_path / "s.csv"
    labels.export(con, n=8, out=str(out))
    df = pd.read_csv(out, encoding="utf-8-sig")
    assert len(df) == 8
    assert not any(c.startswith("ai_") or c in ("materiality", "rationale", "direction") for c in df.columns)
    ai = dict(con.execute("SELECT change_id, materiality FROM change_labels").fetchall())
    assert sorted(ai[c] for c in df["change_id"]) == [0, 0, 1, 1, 2, 2, 3, 3]   # 2 per level


def test_score_reports_agreement_and_skips_blanks(con_with_labels, tmp_path, capsys):
    con, _ = con_with_labels
    out = tmp_path / "s.csv"
    df = labels.export(con, n=8, out=str(out))
    ai = dict(con.execute("SELECT change_id, materiality FROM change_labels").fetchall())
    df["my_materiality"] = [str(ai[c]) for c in df["change_id"]]
    df["my_direction"] = "d"                                   # shorthand accepted
    df.loc[df.index[0], ["my_materiality", "my_direction"]] = ["", ""]   # unscored row skipped
    df.loc[df.index[1], "my_materiality"] = "high"              # unreadable row reported, not fatal
    df.to_csv(out, index=False, encoding="utf-8-sig")
    res = labels.score(con, str(out))
    assert res["n"] == 6 and res["exact"] == 1.0 and res["direction"] == 1.0
    assert "couldn't read" in capsys.readouterr().out


def test_parse_answer():
    assert labels.parse_answer("2d") == (2, "deterioration")
    assert labels.parse_answer(" 0 N ") == (0, "neutral")
    assert labels.parse_answer("3i") == (3, "improvement")
    assert labels.parse_answer("5d") is None and labels.parse_answer("high") is None


def test_word_diff_marks_changes():
    out = labels.word_diff("Demand may decline sharply", "Demand will decline sharply", color=False)
    assert out == "Demand [-may-] {+will+} decline sharply"


def test_review_saves_as_it_goes_and_can_resume(con_with_labels, tmp_path):
    con, _ = con_with_labels
    out = tmp_path / "s.csv"
    labels.export(con, n=4, out=str(out))
    answers = iter(["?", "nonsense", "2d", "s", "0n", "q"])
    labels.review(str(out), input_fn=lambda _: next(answers), color=False)
    df = pd.read_csv(out, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    assert list(df["my_materiality"]) == ["2", "", "0", ""]          # skipped row left blank
    answers = iter(["1i", "3d"])                                      # resume: only blanks shown
    labels.review(str(out), input_fn=lambda _: next(answers), color=False)
    df = pd.read_csv(out, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    assert list(df["my_materiality"]) == ["2", "1", "0", "3"]
    assert labels.score(con, str(out))["n"] == 4


# --- Comparing prompt versions -------------------------------------------------------------------

def _score_all(con, ids, materiality=2):
    con.executemany("INSERT INTO human_labels (change_id, materiality, direction) VALUES (?, ?, 'deterioration')",
                    [(cid, materiality) for cid in ids])


def test_relabel_only_labels_scored_changes_missing_that_version(con_with_labels):
    from tests.test_classify import FakeLLM, ids_in, item
    con, ids = con_with_labels
    _score_all(con, ids[:5])
    llm = FakeLLM(lambda u: {"items": [item(i, mat=3) for i in ids_in(u)]})
    seen = []
    llm.call_tool = (lambda f: (lambda system, user, tool: (seen.append(system), f(system, user, tool))[1]))(llm.call_tool)
    n = labels.relabel(con, version="classify-v3", yes=True, llm=llm)
    assert n == 5 and set(seen) == {clf.PROMPTS["classify-v3"]}   # ran the requested prompt, not the current one
    rows = con.execute("SELECT change_id FROM change_labels WHERE prompt_version = 'classify-v3'").fetchall()
    assert {r[0] for r in rows} == set(ids[:5])                     # unscored changes untouched
    assert labels.relabel(con, version="classify-v3", yes=True, llm=llm) == 0   # nothing left to do
    # The current-version labels from the fixture are still there: versions don't overwrite each other.
    assert con.execute("SELECT count(*) FROM change_labels WHERE prompt_version = ?",
                       [clf.PROMPT_VERSION]).fetchone()[0] == len(ids)


def test_compare_uses_only_changes_every_version_labeled(con_with_labels):
    from tests.test_classify import FakeLLM, ids_in, item
    con, ids = con_with_labels
    _score_all(con, ids, materiality=3)
    labels.relabel(con, version="classify-v3", yes=True,
                   llm=FakeLLM(lambda u: {"items": [item(i, mat=3) for i in ids_in(u)]}))
    con.execute("DELETE FROM change_labels WHERE prompt_version = 'classify-v3' AND change_id IN (?, ?)", ids[:2])
    table = labels.compare(con)
    assert set(table.index) == {"classify-v3", clf.PROMPT_VERSION}
    assert (table["n"] == len(ids) - 2).all()                       # same changes for both versions
    assert table.loc["classify-v3", "exact"] == 1.0                 # v3 said 3 everywhere, like the human


def test_latest_view_and_brief_readers_see_one_label_per_change(con_with_labels):
    from tests.test_classify import FakeLLM, ids_in, item
    con, ids = con_with_labels
    _score_all(con, ids[:3])
    labels.relabel(con, version="classify-v3", yes=True,
                   llm=FakeLLM(lambda u: {"items": [item(i, mat=0) for i in ids_in(u)]}))
    assert con.execute("SELECT count(*) FROM change_labels").fetchone()[0] == len(ids) + 3
    latest = con.execute("SELECT count(*), count(DISTINCT change_id) FROM change_labels_latest").fetchone()
    assert latest == (len(ids), len(ids))


def test_score_since_excludes_older_human_scores(con_with_labels):
    con, ids = con_with_labels
    _score_all(con, ids)
    con.execute("UPDATE human_labels SET labeled_at = TIMESTAMP '2026-01-01' WHERE change_id IN (?, ?, ?)", ids[:3])
    res = labels.score(con, None, since="2026-06-01")
    assert res["n"] == len(ids) - 3


def test_empty_database_gives_a_clear_message(tmp_path):
    con = db.connect(tmp_path / "empty.duckdb")
    con.execute("INSERT INTO human_labels (change_id, materiality, direction) VALUES ('x', 2, 'neutral')")
    with pytest.raises(SystemExit, match="no filings"):
        labels.relabel(con, yes=True)
    with pytest.raises(SystemExit, match="no filings"):
        labels.score(con, None)


def test_relabel_with_another_model_keeps_labels_separate(con_with_labels):
    from tests.test_classify import FakeLLM, ids_in, item
    con, ids = con_with_labels
    _score_all(con, ids[:4])
    llm = FakeLLM(lambda u: {"items": [item(i, mat=3) for i in ids_in(u)]})
    assert labels.relabel(con, version="classify-v4", model="big-model", yes=True, llm=llm) == 4
    names = dict(con.execute("SELECT prompt_version, count(*) FROM change_labels GROUP BY 1").fetchall())
    assert names["classify-v4@big-model"] == 4 and names[clf.PROMPT_VERSION] == len(ids)   # nothing overwritten
    assert "classify-v4@big-model" in labels.compare(con).index


def test_sign_test_matches_known_values():
    assert labels.sign_test(2, 0) == 0.5          # two coin flips both heads, either way
    assert labels.sign_test(6, 6) == 1.0
    assert round(labels.sign_test(8, 1), 3) == 0.039
    assert labels.sign_test(0, 0) == 1.0


def test_paired_bootstrap_brackets_the_difference_and_is_reproducible():
    import pandas as pd
    base = pd.DataFrame({"human": [2, 2, 2, 2, 0, 0, 3, 1], "ai": [0, 0, 2, 2, 0, 0, 3, 1]})
    other = base.assign(ai=[2, 0, 2, 2, 0, 0, 3, 1])   # catches one more material change
    d, lo, hi = labels.paired_bootstrap(base, other, labels._recall, reps=500)
    assert abs(d - 0.2) < 1e-9 and lo <= d <= hi
    assert labels.paired_bootstrap(base, other, labels._recall, reps=500) == (d, lo, hi)   # fixed seed


def test_relabel_overwrite_replaces_existing_labels(con_with_labels):
    from tests.test_classify import FakeLLM, ids_in, item
    con, ids = con_with_labels
    _score_all(con, ids[:3])
    llm = FakeLLM(lambda u: {"items": [item(i, mat=3) for i in ids_in(u)]})
    assert labels.relabel(con, yes=True, llm=llm) == 0                       # already labeled: skipped
    assert labels.relabel(con, yes=True, llm=llm, overwrite=True) == 3       # redone on request
    mats = con.execute("SELECT materiality FROM change_labels WHERE prompt_version = ? AND change_id IN (?, ?, ?)",
                       [clf.PROMPT_VERSION, *ids[:3]]).fetchall()
    assert mats == [(3,), (3,), (3,)]
