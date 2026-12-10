"""Build an initiation brief: gather facts from every agent, have the LLM write, verify the result.

    facts  = build_fact_sheet(...)          # deterministic: every number computed, every fact sourced
    draft  = llm.call_text(SYSTEM, ...)     # the only creative step
    brief  = verify(draft, facts)           # every number checked against the facts it cites
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

from copilot.analysis import peers as P
from copilot.analysis import valuation as V
from copilot.analysis.facts import FactSheet, fmt_days, fmt_money, fmt_pct, fmt_pp, fmt_price, fmt_x
from copilot.analysis.financials import FLAG_RULES, snapshot
from copilot.analysis.market import market_snapshot
from copilot.analysis.verify import _short, _matches, appendix, parse_numbers, verify
from copilot.store import db

FIN_SRC = "SEC XBRL, as first reported"
CALC = "computed from SEC XBRL"
MKT = "daily prices (Yahoo Finance)"


@dataclass
class Inputs:
    """Everything the builder needs, already loaded; keeps the builder free of I/O and testable."""
    ticker: str
    name: str
    when: datetime
    panels: dict[str, pd.DataFrame]          # ticker -> XBRL panel (subject + peers)
    prices: pd.DataFrame
    splits: pd.DataFrame
    peers: list[str]
    changes: pd.DataFrame = field(default_factory=pd.DataFrame)   # labeled material filing changes


def build_fact_sheet(inp: Inputs) -> tuple[FactSheet, list[str]]:
    t, when = inp.ticker, inp.when
    sheet = FactSheet(t, f"{pd.Timestamp(when):%Y-%m-%d}")
    notes: list[str] = []
    panel = inp.panels[t]
    fin = snapshot(panel, when)
    if not fin:
        raise ValueError(f"No financials for {t} as of {sheet.as_of}")
    m = fin["metrics"]
    qe = f"{fin['quarter_end']:%Y-%m-%d}"

    g = "Growth and profitability"
    sheet.add_text(g, "Latest reported quarter ended", qe, FIN_SRC)
    sheet.add(g, "Revenue, latest quarter", m.get("revenue"), fmt_money, FIN_SRC)
    sheet.add(g, "Revenue growth, latest quarter vs same quarter last year", m.get("revenue_growth_yoy"), fmt_pct, CALC)
    sheet.add(g, "Change in YoY revenue growth vs the previous quarter", m.get("revenue_growth_change"), fmt_pp, CALC)
    sheet.add(g, "Revenue, trailing twelve months", m.get("revenue_ttm"), fmt_money, CALC)
    for k, label in [("gross_margin", "Gross margin"), ("operating_margin", "Operating margin"), ("net_margin", "Net margin")]:
        sheet.add(g, f"{label}, latest quarter", m.get(k), fmt_pct, CALC)
        sheet.add(g, f"{label} change vs same quarter last year", m.get(f"{k}_change_yoy"), fmt_pp, CALC)
    sheet.add(g, "Net income, trailing twelve months", m.get("net_income_ttm"), fmt_money, CALC)
    sheet.add(g, "Return on equity, trailing twelve months", m.get("roe_ttm"), fmt_pct, CALC)

    g = "Cash flow and balance sheet"
    sheet.add(g, "Free cash flow, trailing twelve months", m.get("fcf_ttm"), fmt_money, CALC)
    sheet.add(g, "Free cash flow margin, trailing twelve months", m.get("fcf_margin_ttm"), fmt_pct, CALC)
    sheet.add(g, "Operating cash flow as a multiple of net income (TTM)", m.get("cash_conversion_ttm"), fmt_x, CALC)
    sheet.add(g, "Accrual ratio (net income minus operating cash flow, share of average assets)", m.get("accrual_ratio"), fmt_pct, CALC)
    sheet.add(g, "Stock-based compensation as a share of revenue (TTM)", m.get("sbc_pct_revenue_ttm"), fmt_pct, CALC)
    sheet.add(g, "Total debt", m.get("total_debt"), fmt_money, FIN_SRC)
    nd = m.get("net_debt")
    if nd is not None and nd < 0:
        sheet.add(g, "Net cash (cash and short-term investments minus debt)", -nd, fmt_money, CALC)
    else:
        sheet.add(g, "Net debt (debt minus cash and short-term investments)", nd, fmt_money, CALC)
        sheet.add(g, "Net debt / EBITDA (TTM)", m.get("net_debt_to_ebitda"), fmt_x, CALC)
    sheet.add(g, "Days sales outstanding", m.get("dso"), fmt_days, CALC)
    sheet.add(g, "Days sales outstanding change vs same quarter last year", m.get("dso_change_yoy"), fmt_pct, CALC)
    if (m.get("dio") or 0) >= 10:     # inventory days are noise for businesses with little inventory
        sheet.add(g, "Inventory days", m.get("dio"), fmt_days, CALC)
        sheet.add(g, "Inventory days change vs same quarter last year", m.get("dio_change_yoy"), fmt_pct, CALC)

    g = "Flags raised by fixed rules"
    rules = {r.name: r for r in FLAG_RULES}
    if fin["flags"]:
        for f in fin["flags"]:
            r = rules[f["flag"]]
            shown = fmt_days(f["value"]) if f["metric"] in ("dso", "dio") else (
                fmt_x(f["value"]) if any(k in f["metric"] for k in ("ebitda", "coverage", "conversion", "ni_to_oi"))
                else fmt_money(f["value"]) if f["metric"] == "fcf_ttm" else fmt_pct(f["value"]))
            sheet.add_text(g, r.message, f"value {shown}", CALC)
    else:
        sheet.add_text(g, "Rule-based flags", "none triggered", CALC)

    # ---- valuation ----
    val = V.valuation_snapshot(panel, inp.prices, inp.splits, t, when, fin=fin)
    if val:
        g = "Valuation"
        sheet.add(g, f"Share price (close {val['price_date']:%Y-%m-%d})", val["price"], fmt_price, MKT)
        sheet.add(g, "Market capitalisation", val["market_cap"], fmt_money, f"price x {val['share_source']}")
        sheet.add(g, "Enterprise value", val["enterprise_value"], fmt_money, "market cap + net debt")
        hist = V.multiple_history(panel, inp.prices, inp.splits, t, when)
        for k, label, f, reading in [
                ("pe_ttm", "P/E (TTM)", fmt_x, "a higher multiple means more expensive"),
                ("ev_ebitda_ttm", "EV/EBITDA (TTM)", fmt_x, "a higher multiple means more expensive"),
                ("ev_sales_ttm", "EV/Sales (TTM)", fmt_x, "a higher multiple means more expensive"),
                ("fcf_yield_ttm", "Free cash flow yield (TTM)", fmt_pct, "a LOWER yield means more expensive")]:
            if sheet.add(g, label, val.get(k), f, CALC) and not hist.empty:
                sheet.add(g, f"{label}: median of past 5 years (monthly)", hist[k].median(), f, CALC)
                below = V.percentile_vs_history(val.get(k), hist[k])
                if below is not None:   # both directions, so the writer never has to subtract
                    sheet.add(g, f"{label}: share of past 5 years' months with a HIGHER value than today ({reading})",
                              1 - below, fmt_pct, CALC)
                    sheet.add(g, f"{label}: share of past 5 years' months with a value at or BELOW today ({reading})",
                              below, fmt_pct, CALC)
        notes += val["notes"]

        dcf = V.reverse_dcf(panel, val, fin, when)
        if dcf:
            g = "Reverse DCF (what growth today's price implies)"
            a = dcf["assumptions"]
            sheet.add_text(g, "Method", f"10-year DCF of free cash flow at a constant FCF margin, "
                           f"discount rate {a['wacc'] * 100:.0f}%, terminal growth {a['terminal_growth'] * 100:.0f}%", "assumption")
            sheet.add(g, "FCF margin assumed (current TTM)", dcf["fcf_margin_current"], fmt_pct, CALC)
            sheet.add(g, f"Implied annual revenue growth, next 10 years, at a {a['wacc'] * 100:.0f}% discount rate",
                      dcf["implied_growth"], fmt_pct, CALC)
            sheet.add(g, "Implied growth at an 8% discount rate", dcf["implied_growth_wacc_8"], fmt_pct, CALC)
            sheet.add(g, "Implied growth at a 10% discount rate", dcf["implied_growth_wacc_10"], fmt_pct, CALC)
            sheet.add(g, "FCF margin, average of up to 5 years", dcf["fcf_margin_avg"], fmt_pct, CALC)
            sheet.add(g, "Implied growth using the 5-year average FCF margin", dcf["implied_growth_avg_margin"], fmt_pct, CALC)
            sheet.add(g, "Actual revenue growth, 3-year annualised", dcf["revenue_cagr_3y"], fmt_pct, CALC)
            sheet.add(g, "Actual revenue growth, 5-year annualised", dcf["revenue_cagr_5y"], fmt_pct, CALC)

    # ---- peers ----
    rows = {}
    for pt in [t] + inp.peers:
        pp = inp.panels.get(pt)
        if pp is None or pp.empty:
            notes.append(f"peer {pt}: no financials loaded")
            continue
        pf = fin if pt == t else snapshot(pp, when)
        pv = val if pt == t else V.valuation_snapshot(pp, inp.prices, inp.splits, pt, when, fin=pf)
        if pf:
            rows[pt] = {**pf["metrics"], **({k: pv[k] for k in V.MULTIPLES} if pv else {})}
    if len(rows) >= 3:
        g = "Peers"
        sheet.add_text(g, "Peer group (chosen in peers.json)", ", ".join(p for p in rows if p != t), "peers.json")
        names = {"revenue_growth_yoy": ("Revenue growth YoY", fmt_pct), "gross_margin": ("Gross margin", fmt_pct),
                 "operating_margin": ("Operating margin", fmt_pct), "fcf_margin_ttm": ("FCF margin (TTM)", fmt_pct),
                 "roe_ttm": ("Return on equity", fmt_pct), "net_debt_to_ebitda": ("Net debt / EBITDA", fmt_x),
                 "pe_ttm": ("P/E (TTM)", fmt_x), "ev_ebitda_ttm": ("EV/EBITDA (TTM)", fmt_x),
                 "fcf_yield_ttm": ("FCF yield (TTM)", fmt_pct)}
        inflated = [pt for pt, r in rows.items() if pt != t and (r.get("ni_to_oi_ttm") or 0) > 1.0]
        sheet.add_text(g, "Peers whose TTM net income exceeds operating income (their P/E is flattered by "
                       "non-operating gains; EV/EBITDA is the cleaner comparison)",
                       ", ".join(inflated) if inflated else "none", CALC)
        for metric, pos in P.subject_position(P.peer_table(rows), t).items():
            label, f = names[metric]
            order = "1 = highest" if pos["higher_is_better"] is None else "1 = best"
            sheet.add(g, f"{label}: {t}", pos["value"], f, CALC)
            sheet.add(g, f"{label}: peer median", pos["peer_median"], f, CALC)
            sheet.add_text(g, f"{label}: {t}'s rank", f"{pos['rank']} of {pos['of']} ({order})", CALC)

    # ---- market ----
    mk = market_snapshot(inp.prices, t, when)
    if mk:
        g = "What the market is saying"
        for k, label in [("1m", "1 month"), ("3m", "3 months"), ("6m", "6 months"), ("12m", "12 months")]:
            sheet.add(g, f"Share price return, {label}", mk.get(f"return_{k}"), fmt_pct, MKT)
        sheet.add(g, "Return vs S&P 500 (SPY), 12 months", mk.get("relative_12m"), fmt_pp, MKT)
        sheet.add(g, "Volatility, annualised (3 months)", mk.get("volatility_3m"), fmt_pct, MKT)
        sheet.add(g, "Largest peak-to-trough fall, past 12 months", mk.get("max_drawdown_12m"), fmt_pct, MKT)
        sheet.add(g, "Distance from 52-week high", mk.get("from_52w_high"), fmt_pct, MKT)

    # ---- filing changes ----
    g = "Material changes in recent filings (AI-labeled, materiality 2-3)"
    if inp.changes.empty:
        sheet.add_text(g, "Status", "no material changes labeled for recent filings "
                       "(run scripts.analyze --classify to label them)", "filing diffs")
    else:
        for r in inp.changes.itertuples():
            # The rationale is the AI's summary. Any figure in it must appear in the filing paragraph
            # itself, otherwise an AI-misread number could reach the brief looking verified.
            source_nums = parse_numbers(f"{r.text_before or ''} {r.text_after or ''}")
            unsupported = [n.text for n in parse_numbers(r.rationale) if not _matches(n, source_nums)]
            if unsupported:
                notes.append(f"filing change {r.change_id}: summary figures {', '.join(unsupported)} "
                             "not found in the filing text; left out")
                continue
            evidence = (getattr(r, "counterpart", "") or "") if r.change_type in ("added", "deleted") else ""
            label = (f"{r.form} period ending {r.report_date:%Y-%m-%d}, {r.section}, {r.change_type}, "
                     f"materiality {r.materiality}, {r.direction}")
            text = r.rationale
            if evidence:
                other = "current" if r.change_type == "deleted" else "prior"
                label += ", POSSIBLE REWRITE"
                text += (f" (The {other} filing has a similar paragraph, so this may be a rewrite rather than "
                         f"{'a removal' if r.change_type == 'deleted' else 'a new disclosure'}: "
                         f"\"{_short(evidence, 300)}\")")
            sheet.add_text(g, label, text, f"filing change {r.change_id}", r.change_type, evidence)
    return sheet, notes


SYSTEM = """You are an equity research analyst writing a short initiation brief for a portfolio \
manager. You are given a FACT SHEET. It is your only source.

Hard rules:
1. Use only information in the fact sheet. No outside knowledge about the company, its products, \
management, news or markets, even if you know it.
2. Every sentence that contains a number must end with the ID(s) of the facts it uses, like [F12] or \
[F3, F7]. Copy numbers as written in the fact sheet, or round them (17.7% may become 18%). Never \
calculate new numbers: no sums, differences, ratios or averages of facts.
3. When you mention a filing change or other text fact, cite its ID, like [C4].
4. No buy, sell or hold recommendation, no price target, no forecast of your own.
5. If the facts don't support a point, leave it out. Say what the data shows and, where useful, what \
it doesn't show.
6. Describe rule-based flags and AI-labeled filing changes as what they are: signals to investigate, \
not conclusions.
7. A filing change marked POSSIBLE REWRITE comes with a similar paragraph from the other filing. \
Read it. If it covers the same topic, describe the change as a rewrite (what changed between the two \
versions), not as a removal or a new disclosure. If it is about something else, ignore it. Removal or \
"new disclosure" claims about such changes are flagged to the reader by the checker.

Format: markdown, 500-700 words, these sections in this order:
# {name} ({ticker}): initiation brief
_As of {as_of}. Built from SEC filings and market data; every figure is cited._
## Summary
(3-4 sentences: the most important takeaways across all sections)
## Growth and profitability
## Cash flow and balance sheet
## Valuation
(multiples vs the company's own history and vs peers; what the reverse DCF implies, compared with \
growth actually achieved)
## What changed in the filings
## What the market is saying
## Flags and open questions
(the rule-based flags, then 2-4 specific questions an analyst should investigate next)"""


def write_brief(sheet: FactSheet, name: str, llm) -> tuple[str, object]:
    system = SYSTEM.format(name=name, ticker=sheet.ticker, as_of=sheet.as_of)
    draft = llm.call_text(system, sheet.to_prompt())
    cleaned, rep = verify(draft, sheet)
    return cleaned + appendix(sheet, rep), rep


def _fill_counterparts(con, changes: pd.DataFrame) -> pd.DataFrame:
    """Databases diffed before counterparts existed have none stored. Re-run the (deterministic,
    cheap) diff for just those sections and take the counterpart it finds, so a brief built on an
    old database is still checked for removal claims."""
    from copilot.analysis.diff import diff_section
    need = changes[changes["change_type"].isin(["added", "deleted"]) & (changes["counterpart"] == "")]
    cache: dict[str, dict] = {}
    for idx, r in need.iterrows():
        for accn in (r.accession_no, r.prior_accession_no):
            if accn not in cache:
                cache[accn] = db.load_sections(con, accn)
        old, new = cache[r.prior_accession_no].get(r.section, []), cache[r.accession_no].get(r.section, [])
        for c in diff_section(old, new, r.section):
            if c.change_type == r.change_type and c.old_idx == (None if pd.isna(r.old_idx) else int(r.old_idx)) \
                    and c.new_idx == (None if pd.isna(r.new_idx) else int(r.new_idx)):
                changes.at[idx, "counterpart"] = c.counterpart
                break
    return changes


def load_inputs(con, ticker: str, when: datetime, peers: list[str]) -> Inputs:
    tickers = [ticker] + peers
    changes = con.execute("""
        SELECT f.form, f.report_date, c.section, c.change_type, c.change_id,
               l.materiality, l.direction, l.rationale, c.text_before, c.text_after,
               c.accession_no, c.prior_accession_no, c.old_idx, c.new_idx, coalesce(c.counterpart, '') AS counterpart
        FROM change_labels_latest l JOIN filing_changes c USING (change_id)
        JOIN filings f ON f.accession_no = c.accession_no
        WHERE f.ticker = ? AND l.materiality >= 2 AND f.accepted_at_utc <= ?
          AND f.accepted_at_utc >= (? - INTERVAL 400 DAY)
        ORDER BY l.materiality DESC, f.accepted_at_utc DESC LIMIT 12""",
        [ticker, pd.Timestamp(when).tz_convert("UTC").tz_localize(None),
         pd.Timestamp(when).tz_convert("UTC").tz_localize(None)]).df()
    if not changes.empty:
        changes["report_date"] = pd.to_datetime(changes["report_date"])
        changes = _fill_counterparts(con, changes)
    return Inputs(
        ticker=ticker, name=db.company_name(con, ticker), when=when,
        panels={t: db.load_panel(con, t) for t in tickers},
        prices=db.load_prices(con, tickers + ["SPY"]),
        splits=db.load_splits(con, tickers), peers=peers, changes=changes,
    )
