import re
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from copilot.analysis import brief as B
from copilot.analysis.llm import Usage
from copilot.store import db
from tests.test_valuation import QE, _r

ET = ZoneInfo("America/New_York")
WHEN = datetime(2026, 3, 15, 23, tzinfo=ET)


def panel(scale=1.0, growth=0.0):
    rows = []
    for i, e in enumerate(QE):
        rev = 100e9 * scale * (1 + growth) ** i
        rows += [_r("revenue", "Q", e, rev), _r("cogs", "Q", e, 0.4 * rev), _r("net_income", "Q", e, 0.2 * rev),
                 _r("operating_income", "Q", e, 0.3 * rev), _r("d_and_a", "Q", e, 0.05 * rev),
                 _r("ocf", "Q", e, 0.28 * rev), _r("capex", "Q", e, 0.03 * rev),
                 _r("cash", "I", e, 50e9 * scale), _r("debt_noncurrent", "I", e, 150e9 * scale),
                 _r("total_equity", "I", e, 500e9 * scale),
                 _r("shares_outstanding", "I", e + pd.Timedelta(days=25), 10e9 * scale, filed_lag=5)]
    return pd.DataFrame(rows)


def prices(tickers):
    d = pd.bdate_range("2021-01-01", "2026-03-31")
    return pd.concat([pd.DataFrame({"ticker": t, "date": d, "open": 100.0 + i, "high": 100.0 + i, "low": 100.0 + i,
                                    "close": 100.0 + i, "adj_close": 100.0 + i, "volume": 1e6})
                      for i, t in enumerate(tickers)], ignore_index=True)


def inputs():
    tickers = ["ABC", "P1", "P2", "P3"]
    return B.Inputs(ticker="ABC", name="Abc Corp", when=WHEN,
                    panels={"ABC": panel(growth=0.03), "P1": panel(1.2), "P2": panel(0.8, 0.01), "P3": panel(2.0)},
                    prices=prices(tickers + ["SPY"]), splits=pd.DataFrame(columns=["ticker", "date", "ratio"]),
                    peers=["P1", "P2", "P3"])


def fid(prompt, label):
    return re.search(rf"\[(F\d+)\] {re.escape(label)}: (.+)", prompt).groups()


class FakeWriter:
    usage = Usage()

    def call_text(self, system, user):
        rev_id, rev = fid(user, "Revenue, trailing twelve months")
        pe_id, pe = fid(user, "P/E (TTM)")
        return (f"# Abc Corp (ABC): initiation brief\n\n## Summary\n"
                f"Revenue over the last year was {rev} [{rev_id}]. Revenue tripled to 99.9% growth [{rev_id}]. "
                f"The business looks healthy.\n\n## Valuation\n- The P/E is {pe} [{pe_id}].\n"
                f"- Margins will reach 45.5% next year.\n")


def test_fact_sheet_covers_every_agent():
    sheet, notes = B.build_fact_sheet(inputs())
    text = sheet.to_prompt()
    for section in ["Growth and profitability", "Cash flow and balance sheet", "Valuation",
                    "Reverse DCF", "Peers", "What the market is saying", "Material changes"]:
        assert section in text
    assert "Implied annual revenue growth" in text
    assert "rank" in text and "peer median" in text


def test_brief_verified_end_to_end():
    sheet, _ = B.build_fact_sheet(inputs())
    text, rep = B.write_brief(sheet, "Abc Corp", FakeWriter())
    assert "Revenue over the last year was" in text and "The P/E is" in text
    assert "The business looks healthy." in text            # no numbers: kept
    removed = [s for s, _ in rep.removed]
    assert any("99.9%" in s for s in removed)                 # wrong number for the cited fact
    assert any("45.5%" in s for s in removed)                 # no citation
    assert "## Sources" in text and "## Removed by the verifier" in text


def test_load_inputs_from_database(tmp_path):
    con = db.connect(tmp_path / "b.duckdb")
    inp = inputs()
    for t, p in inp.panels.items():
        db.upsert_company(con, t, 1, f"{t} Corp")
        db.save_financials(con, t, p)
    db.save_prices(con, inp.prices)
    loaded = B.load_inputs(con, "ABC", WHEN, ["P1", "P2", "P3"])
    assert loaded.name == "ABC Corp" and set(loaded.panels) == {"ABC", "P1", "P2", "P3"}
    sheet, _ = B.build_fact_sheet(loaded)
    assert len(sheet.facts) > 40


def test_change_summaries_with_unsupported_figures_are_left_out():
    inp = inputs()
    inp.changes = pd.DataFrame([
        {"form": "10-K", "report_date": pd.Timestamp("2025-12-31"), "section": "mdna", "change_type": "added",
         "change_id": "good", "materiality": 2, "direction": "improvement",
         "rationale": "Backlog rose 84% to $678 billion.",
         "text_before": "", "text_after": "Commercial remaining performance obligation increased 84% to $678.0 billion."},
        {"form": "10-K", "report_date": pd.Timestamp("2025-12-31"), "section": "mdna", "change_type": "added",
         "change_id": "bad", "materiality": 2, "direction": "improvement",
         "rationale": "Backlog rose 48% to $687 billion.",          # misread by the AI
         "text_before": "", "text_after": "Commercial remaining performance obligation increased 84% to $678.0 billion."},
    ])
    sheet, notes = B.build_fact_sheet(inp)
    text = sheet.to_prompt()
    assert "84% to $678 billion" in text and "48%" not in text
    assert any("bad" in n and "not found in the filing text" in n for n in notes)


def test_percentiles_stated_both_ways_and_inflated_peers_named():
    inp = inputs()
    inp.panels["P3"] = inp.panels["P3"].copy()
    ni = inp.panels["P3"]["metric"] == "net_income"
    inp.panels["P3"].loc[ni, "value"] *= 3          # net income now above operating income
    sheet, _ = B.build_fact_sheet(inp)
    text = sheet.to_prompt()
    assert "with a HIGHER value than today" in text and "at or BELOW today" in text
    assert re.search(r"exceeds operating income.*: P3", text)


def test_possible_rewrites_are_marked_in_the_fact_sheet():
    inp = inputs()
    inp.changes = pd.DataFrame([
        {"form": "10-K", "report_date": pd.Timestamp("2025-12-31"), "section": "mdna", "change_type": "deleted",
         "change_id": "rw", "materiality": 2, "direction": "deterioration",
         "rationale": "Partnership disclosure no longer included.",
         "text_before": "Microsoft and OpenAI maintain a long-term strategic partnership.", "text_after": "",
         "counterpart": "We have a long-term strategic partnership with OpenAI, extended this year."},
        {"form": "10-K", "report_date": pd.Timestamp("2025-12-31"), "section": "mdna", "change_type": "deleted",
         "change_id": "gone", "materiality": 2, "direction": "neutral",
         "rationale": "Legacy paragraph removed.", "text_before": "A legacy paragraph about old products.",
         "text_after": "", "counterpart": ""},
    ])
    sheet, _ = B.build_fact_sheet(inp)
    rw = next(f for f in sheet.facts if f.source == "filing change rw")
    gone = next(f for f in sheet.facts if f.source == "filing change gone")
    assert "POSSIBLE REWRITE" in rw.label and "extended this year" in rw.display and rw.rewrite_evidence
    assert "POSSIBLE REWRITE" not in gone.label and not gone.rewrite_evidence
