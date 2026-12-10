"""Companies that re-registered under a new CIK (Exxon, July 2026): earlier filings and figures
come from the predecessor CIK, but only up to the cut-off date."""
from datetime import date

import pandas as pd

from copilot.data import edgar as E
from scripts.ingest import company_facts

NEW, OLD = 2115436, 34088


def _sub(rows):
    keys = ["accessionNumber", "form", "filingDate", "reportDate", "acceptanceDateTime", "primaryDocument"]
    return {"filings": {"recent": {k: [r[i] for r in rows] for i, k in enumerate(keys)}, "files": []}}


def _facts(rows):
    return {"facts": {"us-gaap": {"Revenues": {"units": {"USD": [
        {"end": e, "start": s, "val": v, "accn": a, "form": "10-Q", "filed": f} for s, e, v, a, f in rows]}}}}}


class FakeSEC:
    def __init__(self):
        self.json = {
            E.TICKER_MAP_URL: {"0": {"ticker": "XOM", "cik_str": NEW, "title": "ExxonMobil Holdings Corp"}},
            E.SUBMISSIONS_URL.format(cik=NEW): _sub([
                ("0002115436-26-000010", "10-Q", "2026-08-03", "2026-06-30", "2026-08-03T18:55:00.000Z", "q2.htm")]),
            E.SUBMISSIONS_URL.format(cik=OLD): _sub([
                ("0000034088-25-000005", "10-Q", "2025-08-04", "2025-06-30", "2025-08-04T18:00:00.000Z", "a.htm"),
                ("0000034088-26-000002", "10-K", "2026-02-18", "2025-12-31", "2026-02-18T16:00:00.000Z", "b.htm"),
                # after the cut-off: the old company, now a subsidiary, keeps filing for its notes
                ("0000034088-26-000020", "10-Q", "2026-08-05", "2026-06-30", "2026-08-05T20:00:00.000Z", "c.htm")]),
            "https://data.sec.gov/api/xbrl/companyfacts/CIK0002115436.json": _facts([
                ("2026-04-01", "2026-06-30", 116, "0002115436-26-000010", "2026-08-03")]),
            "https://data.sec.gov/api/xbrl/companyfacts/CIK0000034088.json": _facts([
                ("2025-04-01", "2025-06-30", 81, "0000034088-25-000005", "2025-08-04"),
                ("2026-04-01", "2026-06-30", 999, "0000034088-26-000020", "2026-08-05")]),
        }

    def get_json(self, url, ttl_seconds=None, snapshot=False):
        return self.json[url]


def _edgar():
    return E.Edgar(FakeSEC(), predecessors={"XOM": [(OLD, date(2026, 7, 1))]})


def test_filings_include_predecessor_until_cutoff():
    fs = _edgar().filings("XOM")
    assert [(f.cik, f.report_date.isoformat()) for f in fs] == \
        [(OLD, "2025-06-30"), (OLD, "2025-12-31"), (NEW, "2026-06-30")]


def test_each_filing_keeps_the_cik_it_was_filed_under():
    """Download links contain the CIK, so a predecessor filing must keep the old one."""
    old = _edgar().filings("XOM")[0]
    assert f"/data/{OLD}/" in old.url


def test_financial_facts_include_predecessor_until_cutoff():
    facts = company_facts(_edgar(), _edgar().client, "XOM")
    assert sorted(facts["val"]) == [81, 116]                  # the old company's August 2026 report is left out
    assert set(facts["accn"].str[:10]) == {"0000034088", "0002115436"}


def test_without_predecessors_nothing_changes():
    ed = E.Edgar(FakeSEC(), predecessors={})
    assert [f.cik for f in ed.filings("XOM")] == [NEW]


def test_predecessors_file_has_exxon():
    p = E.load_predecessors()
    assert p["XOM"] == [(OLD, date(2026, 7, 1))]
