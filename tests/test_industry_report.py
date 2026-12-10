"""The industry report: themes, change kinds, quotes, revenue recognition, all from the data."""
import pandas as pd

from scripts import industry_report as IR
from copilot.store import db


def _db(tmp_path):
    con = db.connect(tmp_path / "t.duckdb")
    for t, a, d in [("NVDA", "n24", "2024-01-28"), ("NVDA", "n25", "2025-01-26")]:
        con.execute("INSERT INTO filings (accession_no, ticker, form, report_date, accepted_at_utc) VALUES (?,?,?,?,?)",
                    [a, t, "10-K", d, pd.Timestamp(d) + pd.Timedelta(days=30)])
    con.execute("INSERT INTO section_similarity VALUES ('n25','n24','risk_factors',0.912,50,58,6,1,9,0,0)")
    con.executemany("INSERT INTO filing_changes (change_id, accession_no, prior_accession_no, section, change_type, "
                    "similarity, text_before, text_after, llm_eligible, counterpart) VALUES (?,?,?,?,?,?,?,?,?,?)", [
        ("c1", "n25", "n24", "risk_factors", "added", 0, "",
         "Changes to U.S. export controls require a license to ship products to China.", True, ""),
        ("c2", "n25", "n24", "risk_factors", "added", 0, "", "We rely on TSMC for wafers.", True,
         "We rely on a foundry for wafers."),
        ("c3", "n25", "n24", "financial_statements", "modified", 0.7, "Revenue is recognized at a point in time.",
         "Revenue is recognized over time as the performance obligation is satisfied.", True, ""),
    ])
    con.execute("INSERT INTO fundamentals VALUES ('NVDA','x',?, '2025-01-26','gross_margin',0.75)", [pd.Timestamp("2025-03-01")])
    return con


def test_report_sections_and_sources(tmp_path):
    report, hits, facts = IR.build(_db(tmp_path), ["NVDA"], "t")
    assert "| NVDA | AI accelerators (GPUs) | 2025-01-26 | - | 75.0% |" in report
    assert "| NVDA | FY2025 (2025-01-26) | FY2024 | 0.912 |" in report
    assert "| Export controls & China | 1 / 0 |" in report
    assert "| Supply chain & foundry | 0 / 1 |" in report             # added, but with a counterpart: rewritten
    assert '"Changes to U.S. export controls require a license to ship products to China."' in report
    assert "_source: NVDA 10-K FY2025 vs FY2024, change c1_" in report
    assert 'a year earlier: "Revenue is recognized at a point in time."' in report
    assert {h["change_id"] for h in hits} == {"c1", "c2"} and facts["metrics"]


def test_change_kinds():
    assert IR.kind_of({"change_type": "added", "counterpart": ""}) == "new"
    assert IR.kind_of({"change_type": "added", "counterpart": "similar"}) == "rewritten"
    assert IR.kind_of({"change_type": "deleted", "counterpart": ""}) == "removed"
    assert IR.kind_of({"change_type": "modified", "counterpart": ""}) == "rewritten"


def test_companies_not_compared_yet_are_reported(tmp_path):
    report, _, _ = IR.build(_db(tmp_path), ["NVDA", "AMD"], "t")
    assert "| AMD | not compared yet: run with --prepare |" in report
