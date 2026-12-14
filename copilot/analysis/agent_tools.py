"""The agent's tools. Each one reads the database, registers everything it returns as a citable
fact on a shared FactSheet, and returns text listing those facts with their IDs.

Why every result becomes a fact: the final answer is checked by the same verifier as briefs
(verify.py), so a number in the answer must match a fact the agent actually received, cited
next to it. The agent can't introduce a figure it wasn't given.

Point-in-time: every tool sees only data public at `ctx.when` (filings accepted, numbers
filed, labels on filings accepted by then), so `--as-of 2025-01-15` answers as of that day.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from copilot.analysis import rag
from copilot.analysis.facts import FactSheet, fmt_days, fmt_money, fmt_pct, fmt_pp, fmt_x

ET = ZoneInfo("America/New_York")
PASSAGE_CHARS = 900            # how much of each passage the agent reads (the verifier sees all of it)

# Computed per quarter by financials.py (stored in `fundamentals`), and how to display each.
COMPUTED = {
    "revenue": fmt_money, "revenue_ttm": fmt_money, "revenue_growth_yoy": fmt_pct,
    "revenue_growth_change": fmt_pp, "gross_margin": fmt_pct, "gross_margin_change_yoy": fmt_pp,
    "operating_margin": fmt_pct, "operating_margin_change_yoy": fmt_pp, "net_margin": fmt_pct,
    "net_income_ttm": fmt_money, "ebitda_ttm": fmt_money, "fcf_ttm": fmt_money, "fcf_margin_ttm": fmt_pct,
    "cash_conversion_ttm": fmt_x, "accrual_ratio": fmt_pct, "sbc_pct_revenue_ttm": fmt_pct,
    "roe_ttm": fmt_pct, "total_debt": fmt_money, "net_debt": fmt_money, "net_debt_to_ebitda": fmt_x,
    "interest_coverage": fmt_x, "dso": fmt_days, "dso_change_yoy": fmt_pct, "dio": fmt_days,
    "dio_change_yoy": fmt_pct,
}
# Reported quarterly figures straight from XBRL (`financials`, period Q), for any loaded company.
RAW_QUARTERLY = {"capex", "cogs", "gross_profit", "operating_income", "net_income", "ocf", "sbc",
                 "depreciation", "d_and_a", "interest_expense", "amortization_intangibles"}
TOPICS = {
    "profitability": ["Growth and profitability"],
    "cash_and_balance_sheet": ["Cash flow and balance sheet"],
    "flags": ["Flags raised by fixed rules"],
    "valuation": ["Valuation", "Reverse DCF (what growth today's price implies)"],
    "peers": ["Peers"],
    "market": ["What the market is saying"],
}


@dataclass
class Context:
    con: object
    when: datetime
    sheet: FactSheet = field(default_factory=lambda: FactSheet("(agent)", "agent"))
    _retrievers: dict = field(default_factory=dict)
    _snapshots: dict = field(default_factory=dict)
    _passage_ids: dict = field(default_factory=dict)      # chunk id -> R id, so a passage is cited once

    @property
    def when_date_et(self):
        """The as-of DATE in New York, for comparing with SEC filing dates. A filing dated D was
        public by 5:30 pm New York on D, so `filed <= when_date_et` lets nothing in early. (The
        UTC date was used before: at 11 pm New York it is already the next day in UTC, which let
        in figures filed the day AFTER the as-of date.)"""
        return pd.Timestamp(self.when).tz_convert("America/New_York").date()

    @property
    def when_utc(self) -> pd.Timestamp:
        return pd.Timestamp(self.when).tz_convert("UTC").tz_localize(None)

    def tickers(self) -> list[str]:
        return [t for (t,) in self.con.execute(
            "SELECT DISTINCT ticker FROM financials ORDER BY 1").fetchall()]

    def check_tickers(self, tickers) -> list[str]:
        tickers = [t.upper() for t in _as_list(tickers)]
        if not tickers:
            raise ValueError("Give at least one ticker.")
        known = set(self.tickers())
        unknown = [t for t in tickers if t not in known]
        if unknown:
            raise ValueError(f"No data loaded for {', '.join(unknown)}. Loaded: {', '.join(sorted(known))}.")
        return tickers


def _as_list(value) -> list[str]:
    """Models sometimes send a list as one string ("net_income, net_margin"). Accept both, so a
    valid request isn't rejected as one unknown name (Intel: three failed retries)."""
    if value is None:
        return []
    items = re.split(r"[,;]", value) if isinstance(value, str) else list(value)
    return [str(x).strip() for x in items if str(x).strip()]


def _lines(sheet: FactSheet, ids: list[str]) -> str:
    return "\n".join(f"[{i}] {sheet.get(i).label}: {sheet.get(i).display}" for i in ids)


# ---- tool 1: search the filings ------------------------------------------------------------------

def _retriever(ctx: Context, tickers: list[str], forms=("10-K", "10-Q", "8-K", "TRANSCRIPT")) -> "rag.Retriever":
    """The search index for these companies and forms, built once per session and reused."""
    from copilot.store import db
    key = (tuple(tickers), tuple(forms))
    if key not in ctx._retrievers:
        sections = db.sections_for_rag(ctx.con, tickers, forms, ctx.when_utc)
        from copilot.analysis.embed import make_embedder
        mode, kind = rag.default_search()          # hybrid with the neural model when installed
        ctx._retrievers[key] = rag.Retriever(rag.build_chunks(sections), mode=mode,
                                             embedder=make_embedder(kind) if kind else None, anchor=ctx.when)
    return ctx._retrievers[key]


def search_filings(ctx: Context, query: str, tickers, forms=("10-K", "10-Q", "8-K", "TRANSCRIPT"), top_k: int = 6) -> str:
    tickers = ctx.check_tickers(tickers)
    forms = tuple(_as_list(forms) or ("10-K", "10-Q", "8-K", "TRANSCRIPT"))
    problem = rag.span_problem(query)
    if problem:      # change questions must name their period: the agent re-asks with one
        return f"ERROR: {problem} Put the period in the query."
    hits, pf = _retriever(ctx, tickers, forms).search_with_period(query, top_k=max(1, min(int(top_k), 10)))
    if not hits:
        return "No passages matched. Try other words, closer to how a filing would phrase it."
    out = []
    if pf is not None:   # always say which time window was searched, or that nothing fit it
        out.append(f"WARNING: {pf.note}" if not pf.matched else
                   f"(Time window: {pf.label}. {pf.coverage}.{(' ' + pf.note) if pf.note else ''})")
    if any(c.form == "TRANSCRIPT" for c, _ in hits):
        out.append(f"(Note: {rag.TRANSCRIPT_NOTE})")
    for c, _ in hits:
        if c.id not in ctx._passage_ids:
            source = f"transcript {c.accession_no}" if c.form == "TRANSCRIPT" else f"filing {c.accession_no}"
            ctx._passage_ids[c.id] = ctx.sheet.add_passage(rag.chunk_label(c), c.text, source)
        fid = ctx._passage_ids[c.id]
        f = ctx.sheet.get(fid)
        shown = f.display if len(f.display) <= PASSAGE_CHARS else f.display[:PASSAGE_CHARS] + " [...]"
        out.append(f"[{fid}] {f.label}: {shown}")
    return "\n\n".join(out)


def search_changes(ctx: Context, query: str, tickers, limit: int = 5) -> str:
    """Detected changes between a filing and the same filing a year earlier (every added, deleted
    or reworded paragraph), searched by topic within the query's time window. Unlike
    get_filing_changes, this doesn't depend on the AI labels, so it misses nothing change
    detection found."""
    from copilot.analysis import change_evidence as CE
    from copilot.analysis.periods import resolve
    tickers = ctx.check_tickers(tickers)
    r = _retriever(ctx, tickers)
    if not r.chunks:
        return "No filings loaded for these companies."
    pf = resolve(r.chunks, query, ctx.when, temporal=True)
    window = pf.kept if pf.matched else r.chunks
    dates = [pd.Timestamp(c.report_date) for c in window]
    found = CE.search_change_records(ctx.con, tickers, query, min(dates), max(dates), ctx.when,
                                     max(1, min(int(limit), 10)))
    if not found:
        return f"No detected changes matched, within {pf.label}. Try other words, or a wider period."
    out = [f"(Time window: {pf.label}.)"]
    for ch in found:
        label, text = CE.describe_change(ch)
        fid = ctx.sheet.add_text("Filing changes", label, text, f"change {ch['change_id']}",
                                 ch["change_type"], ch["counterpart"])
        out.append(f"[{fid}] {label}: {text}")
    return "\n\n".join(out)


# ---- tool 2: the company snapshot (the same facts a brief uses) ---------------------------------

def get_company_facts(ctx: Context, ticker: str, topics) -> str:
    from copilot.analysis import brief as B
    from copilot.analysis.peers import load_peers
    from copilot.store import db
    ticker = ctx.check_tickers([ticker])[0]
    topics = _as_list(topics)
    bad = [t for t in topics if t not in TOPICS]
    if bad or not topics:
        raise ValueError(f"topics must be some of: {', '.join(TOPICS)}")
    if ticker not in ctx._snapshots:
        peers = [p for p in load_peers(ticker) if db.has_financials(ctx.con, p)]
        sheet, _notes = B.build_fact_sheet(B.load_inputs(ctx.con, ticker, ctx.when, peers))
        ctx._snapshots[ticker] = sheet
    snap = ctx._snapshots[ticker]
    out = []
    for topic in topics:
        groups = TOPICS[topic]
        facts = [f for f in snap.facts if f.group in groups]
        if not facts:
            out.append(f"## {topic}\n(no data)")
            continue
        ids = [ctx.sheet.copy_in(f, group=f"{ticker}: {f.group}") for f in facts]
        for i in ids:                       # make every fact say which company it is about
            f = ctx.sheet.get(i)
            if not f.label.startswith(ticker):
                f.label = f"{ticker} {f.label}"
        out.append(f"## {topic}\n" + _lines(ctx.sheet, ids))
    return "\n\n".join(out)


# ---- tool 3: a metric over time -----------------------------------------------------------------

def get_metric_history(ctx: Context, ticker: str, metrics, quarters: int = 8) -> str:
    ticker = ctx.check_tickers([ticker])[0]
    metrics = _as_list(metrics)
    quarters = max(1, min(int(quarters), 20))
    unknown = [m for m in metrics if m not in COMPUTED and m not in RAW_QUARTERLY]
    if unknown or not metrics:
        listed = "; ".join(repr(m) for m in unknown) or "(none given)"
        raise ValueError(f"Not a metric name: {listed}. Use these exact names, as a list. Computed: "
                         f"{', '.join(sorted(COMPUTED))}. Reported quarterly: {', '.join(sorted(RAW_QUARTERLY))}")
    out = []
    for m in metrics:
        if m in COMPUTED:
            rows = ctx.con.execute("""
                SELECT quarter_end AS period_end, value FROM fundamentals
                WHERE ticker = ? AND metric = ? AND as_of <= ?
                QUALIFY row_number() OVER (PARTITION BY quarter_end ORDER BY as_of DESC) = 1
                ORDER BY quarter_end DESC LIMIT ?""", [ticker, m, ctx.when_utc, quarters]).fetchall()
            fmt, source = COMPUTED[m], "computed from SEC XBRL"
        else:
            rows = ctx.con.execute("""
                SELECT "end" AS period_end, value FROM financials
                WHERE ticker = ? AND metric = ? AND period = 'Q' AND filed <= ?
                QUALIFY row_number() OVER (PARTITION BY "end" ORDER BY filed DESC) = 1
                ORDER BY "end" DESC LIMIT ?""", [ticker, m, ctx.when_date_et, quarters]).fetchall()
            fmt, source = fmt_money, "SEC XBRL (quarterly figure as reported)"
        if not rows:
            out.append(f"{ticker} {m}: no data available as of {ctx.when:%Y-%m-%d}")
            continue
        ids = [ctx.sheet.add(f"{ticker} history", f"{ticker} {m}, quarter ended {pd.Timestamp(d):%Y-%m-%d}",
                             v, fmt, source) for d, v in reversed(rows)]
        out.append(_lines(ctx.sheet, [i for i in ids if i]))
    return "\n\n".join(out)


# ---- tool 4: AI-labeled filing changes ----------------------------------------------------------

def get_filing_changes(ctx: Context, ticker: str, min_materiality: int = 2, contains: str | None = None,
                       since_days: int = 400, limit: int = 10) -> str:
    from copilot.analysis import brief as B
    from copilot.analysis.verify import _matches, _short, parse_numbers
    ticker = ctx.check_tickers([ticker])[0]
    params = [ticker, int(min_materiality), ctx.when_utc, ctx.when_utc - timedelta(days=int(since_days))]
    text_clause = ""
    if contains:
        text_clause = "AND (c.text_before ILIKE ? OR c.text_after ILIKE ? OR l.rationale ILIKE ?)"
        params += [f"%{contains}%"] * 3
    df = ctx.con.execute(f"""
        SELECT f.form, f.report_date, c.section, c.change_type, c.change_id, l.materiality, l.direction,
               l.rationale, c.text_before, c.text_after, c.accession_no, c.prior_accession_no,
               c.old_idx, c.new_idx, coalesce(c.counterpart, '') AS counterpart
        FROM change_labels_latest l JOIN filing_changes c USING (change_id)
        JOIN filings f ON f.accession_no = c.accession_no
        WHERE f.ticker = ? AND l.materiality >= ? AND f.accepted_at_utc <= ? AND f.accepted_at_utc >= ?
        {text_clause}
        ORDER BY l.materiality DESC, f.accepted_at_utc DESC LIMIT {max(1, min(int(limit), 25))}""", params).df()
    if df.empty:
        return ("No AI-labeled changes match. The labels miss many material changes (recall is about "
                "half), so search_filings may still find the topic.")
    df["report_date"] = pd.to_datetime(df["report_date"])
    df = B._fill_counterparts(ctx.con, df)
    ids = []
    for r in df.itertuples():
        source_nums = parse_numbers(f"{r.text_before or ''} {r.text_after or ''}")
        if any(not _matches(n, source_nums) for n in parse_numbers(r.rationale)):
            continue                          # the AI's summary misquotes the filing: leave it out
        label = (f"{ticker} {r.form} period ending {r.report_date:%Y-%m-%d}, {r.section}, {r.change_type}, "
                 f"materiality {r.materiality}, {r.direction}")
        text, evidence = r.rationale, (r.counterpart if r.change_type in ("added", "deleted") else "")
        if evidence:
            label += ", POSSIBLE REWRITE"
            other = "current" if r.change_type == "deleted" else "prior"
            text += f' (The {other} filing has a similar paragraph: "{_short(evidence, 300)}")'
        ids.append(ctx.sheet.add_text(f"{ticker} filing changes", label, text, f"filing change {r.change_id}",
                                      r.change_type, evidence))
    if not ids:
        return "Matching changes were found, but their AI summaries didn't match the filing text, so none are shown."
    return ("AI-labeled changes vs the same filing a year earlier (labels catch only about half of material "
            "changes):\n" + _lines(ctx.sheet, ids))


# ---- the tool definitions the model sees --------------------------------------------------------

TOOLS = [
    {"name": "market_move",
     "description": "How markets moved over a window, as of the session date: returns for stocks, ETFs, indices, "
                    "FX, commodities and crypto; basis-point changes for Treasury yields and credit spreads; point "
                    "changes for the VIX; plus volatility, the distance from the 1-year high, and correlations "
                    "between listed pairs. Each number has an ID like [F12]. Symbols from the watchlist, e.g. "
                    "^GSPC, ^IXIC, TLT, HYG, DX-Y.NYB, EURUSD=X, GC=F, CL=F, BTC-USD, ETH-USD, IBIT, COIN, DGS10, "
                    "DGS2, BAMLH0A0HYM2, VIXCLS. Prices only show what moved, not why: combine with "
                    "search_filings for explanations.",
     "input_schema": {"type": "object", "properties": {
         "symbols": {"type": "array", "items": {"type": "string"}},
         "window": {"type": "string", "enum": ["1W", "1M", "3M", "YTD", "1Y"]}},
         "required": ["symbols"]}},
    {"name": "search_changes",
     "description": "What changed in the filings on a topic: every paragraph added, deleted or reworded "
                    "between a filing and the same filing a year earlier, with the text before and after, "
                    "each with an ID like [C3]. Found by change detection, not AI labels, so nothing is "
                    "missed. Put the topic and the period in the query ('AI risk since fiscal 2023'). Use "
                    "it for 'how has the disclosure about X changed?'.",
     "input_schema": {"type": "object", "properties": {
         "query": {"type": "string"},
         "tickers": {"type": "array", "items": {"type": "string"}},
         "limit": {"type": "integer", "minimum": 1, "maximum": 10}},
         "required": ["query", "tickers"]}},
    {"name": "search_filings",
     "description": "Search the text of 10-K and 10-Q filings, earnings releases (8-K) and earnings call "
                    "transcripts (TRANSCRIPT, where loaded) and return the most relevant passages, "
                    "each with an ID like [R3]. Use for what management said, risks, strategy, "
                    "contracts, partnerships, explanations of why numbers moved, and anything the other "
                    "tools don't cover. Phrase queries the way a filing would (e.g. 'capital "
                    "expenditures' rather than 'capex' works best). Run several searches for different "
                    "angles rather than one broad one. A query about change must name its period ('gross margin "
                    "over the last 8 quarters', 'risk factors since fiscal 2023'). Put the time window in the query: a period ('fiscal "
                    "2024', 'Q3 2025', 'March 31, 2025', 'H1 2024'), or a relative one ('last quarter', "
                    "'past 4 quarters', 'a year ago'). Each company's own fiscal year is used. With no "
                    "period, only the latest annual report and later quarterlies are searched; with a "
                    "change word but no span ('how has X changed'), all filings are.",
     "input_schema": {"type": "object", "properties": {
         "query": {"type": "string"},
         "tickers": {"type": "array", "items": {"type": "string"}},
         "forms": {"type": "array", "items": {"type": "string", "enum": ["10-K", "10-Q", "8-K", "TRANSCRIPT"]}},
         "top_k": {"type": "integer", "minimum": 1, "maximum": 10}},
         "required": ["query", "tickers"]}},
    {"name": "get_company_facts",
     "description": "Latest computed facts for one company, by topic: profitability (growth, margins, "
                    "latest quarter), cash_and_balance_sheet (free cash flow, debt, working capital), "
                    "flags (rule-based warning signs), valuation (multiples vs own 5-year history, "
                    "reverse DCF), peers (multiples vs the peer group), market (share price returns, "
                    "volatility, drawdown). Each fact has an ID like [F12].",
     "input_schema": {"type": "object", "properties": {
         "ticker": {"type": "string"},
         "topics": {"type": "array", "items": {"type": "string", "enum": list(TOPICS)}}},
         "required": ["ticker", "topics"]}},
    {"name": "get_metric_history",
     "description": "One or more metrics for a company over recent quarters, oldest first, each value "
                    "with an ID. Computed metrics (companies loaded with their filings; peers loaded for "
                    "financials only have just the reported figures): " + ", ".join(sorted(COMPUTED)) +
                    ". Reported quarterly figures (any loaded company): " + ", ".join(sorted(RAW_QUARTERLY)) +
                    ". Banks have no gross margin, operating income, free cash flow or EBITDA.",
     "input_schema": {"type": "object", "properties": {
         "ticker": {"type": "string"},
         "metrics": {"type": "array", "items": {"type": "string"}},
         "quarters": {"type": "integer", "minimum": 1, "maximum": 20}},
         "required": ["ticker", "metrics"]}},
    {"name": "get_filing_changes",
     "description": "Material changes between a filing and the same filing a year earlier, as labeled by "
                    "an AI classifier (topic, good or bad for shareholders, materiality 0-3), each with an "
                    "ID like [C4]. When it flags something it is usually right, but it misses about half "
                    "of material changes, so for any specific topic also use search_filings. `contains` "
                    "filters to changes mentioning a word.",
     "input_schema": {"type": "object", "properties": {
         "ticker": {"type": "string"},
         "min_materiality": {"type": "integer", "minimum": 0, "maximum": 3},
         "contains": {"type": "string"},
         "since_days": {"type": "integer", "minimum": 30, "maximum": 2000},
         "limit": {"type": "integer", "minimum": 1, "maximum": 25}},
         "required": ["ticker"]}},
]
def market_move(ctx: Context, symbols, window: str = "1M") -> str:
    """How markets moved: returns (prices), basis-point changes (rates, spreads) or point changes
    (the VIX) over a window, plus volatility and the distance from the 1-year high, as known at the
    session's as-of date. Symbols come from copilot/data/watchlist.json."""
    from copilot.analysis import markets as M
    watch = M.load_watchlist()
    syms = [str(x).strip() for x in _as_list(symbols)]
    known = {p["symbol"].upper(): p["symbol"] for p in watch["prices"]} | {f["id"].upper(): f["id"] for f in watch["fred"]}
    unknown = [x for x in syms if x.upper() not in known]
    if unknown:
        return f"ERROR: not on the watchlist: {', '.join(unknown)}. Available: {', '.join(known.values())}."
    window = window.upper()
    if window not in {w for w, _ in M.WINDOWS}:
        return f"ERROR: window must be one of {', '.join(w for w, _ in M.WINDOWS)}."
    keep = {known[x.upper()] for x in syms}
    sub = {"prices": [p for p in watch["prices"] if p["symbol"] in keep],
           "fred": [f for f in watch["fred"] if f["id"] in keep],
           "pairs": [pr for pr in watch.get("pairs", []) if set(pr) <= keep],
           "spreads": [sp for sp in watch.get("spreads", []) if {sp["long"], sp["short"]} <= keep]}
    data = M.load_series(ctx.con, sub, ctx.when)
    if not data:
        return f"No market data stored for {', '.join(syms)} as of {ctx.when:%Y-%m-%d}. Run scripts.market_snapshot --fetch."
    before = len(ctx.sheet.facts)
    M.add_facts(ctx.sheet, data, sub, windows=(window,))
    new = ctx.sheet.facts[before:]
    missing = [x for x in keep if x not in data]
    lines = [f"[{f.id}] {f.label}: {f.display} ({f.source})" for f in new]
    if missing:
        lines.append(f"(No data as of {ctx.when:%Y-%m-%d} for: {', '.join(missing)}.)")
    return "\n".join(lines)


FUNCTIONS = {"search_filings": search_filings, "get_company_facts": get_company_facts,
             "get_metric_history": get_metric_history, "get_filing_changes": get_filing_changes,
             "search_changes": search_changes, "market_move": market_move}


def run_tool(ctx: Context, name: str, args: dict) -> str:
    if name not in FUNCTIONS:
        raise ValueError(f"Unknown tool {name!r}. Tools: {', '.join(FUNCTIONS)}")
    return FUNCTIONS[name](ctx, **args)


def default_when(as_of: str | None) -> datetime:
    """End of the as-of day in New York (when filings are accepted), or now."""
    if as_of:
        d = datetime.fromisoformat(as_of)
        return d.replace(hour=23, minute=0, tzinfo=ET) if d.tzinfo is None else d
    return datetime.now(ET)


def describe_args(args: dict) -> str:
    return json.dumps(args, ensure_ascii=False)[:160]
