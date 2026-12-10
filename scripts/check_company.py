"""Health check for each company's data, before trusting anything built on it. Free: no AI.

    python -m scripts.check_company AAPL MSFT JPM
    python -m scripts.check_company --all

Everything was first built and tuned on AAPL and MSFT. Other companies break other assumptions
(banks have no gross margin, retailers' years end in January, splits change per-share math), so
each new company should pass this before its briefs, searches or agent answers are trusted.

Each check is PASS, WARN (look at it; may be fine) or FAIL (something is wrong or missing that
later steps depend on). INFO lines are facts worth knowing, not problems. These are internal
consistency checks: a PASS means nothing looks broken, not that every number is right. Compare
headline figures with the company's own annual report too (the last section prints them).
"""
from __future__ import annotations

import argparse
import re
import warnings

import pandas as pd

from copilot.data.sections import EXPECTED
from copilot.store import db

CORE_FLOWS = ["revenue", "net_income", "ocf"]
STANDARD = ["revenue", "cogs", "gross_profit", "operating_income", "net_income", "ocf", "capex", "sbc",
            "d_and_a", "cash", "total_assets", "total_equity", "diluted_shares"]
PAGE_HEADER_RE = re.compile(r"Form\s+10-[KQ]\s*\|\s*\d+|\|\s*20\d\d\s+Form\s+10-[KQ]", re.I)
LOW_SIMILARITY = 0.60          # mdna / risk_factors this different from a year earlier: check the parse
# Absolute minimum sizes (characters). A section below these is almost always a cross-reference
# ("see pages 40-80") or a failed parse, not a real section. Comparing with the company's own
# other filings can't catch this: if every filing fails the same way (Intel: a 120-character
# MD&A in all 12), the broken size looks normal. Required sections below the minimum FAIL.
MIN_CHARS = {
    "10-K": {"mdna": 10_000, "risk_factors": 10_000, "business": 5_000, "financial_statements": 20_000},
    "10-Q": {"mdna": 5_000, "financial_statements": 10_000},
}


class Report:
    def __init__(self, ticker: str):
        self.ticker, self.rows = ticker, []

    def add(self, area: str, status: str, check: str, detail: str = "") -> None:
        self.rows.append((area, status, check, detail))

    def print(self) -> None:
        print(f"\n=== {self.ticker} ===")
        for area, status, check, detail in self.rows:
            print(f"  {status:4}  {area:11} {check}" + (f"\n{'':19}{detail}" if detail else ""))

    def counts(self) -> dict:
        out = {"PASS": 0, "WARN": 0, "FAIL": 0}
        for _, s, _, _ in self.rows:
            if s in out:
                out[s] += 1
        return out


# ---- filing text ---------------------------------------------------------------------------------

def check_parsing(con, t: str, r: Report) -> None:
    filings = con.execute("""SELECT accession_no, form, report_date FROM filings
                             WHERE ticker = ? AND form IN ('10-K','10-Q') ORDER BY report_date""", [t]).df()
    if filings.empty:
        r.add("filings", "INFO", "no 10-K/10-Q text loaded (financials only, e.g. a peer)")
        return
    sec = con.execute("""SELECT s.accession_no, s.section, count(*) n, sum(length(s.text)) chars,
                                sum(CASE WHEN length(s.text) > 5000 THEN 1 ELSE 0 END) huge
                         FROM sections s JOIN filings f USING (accession_no)
                         WHERE f.ticker = ? AND f.form IN ('10-K','10-Q')
                           AND NOT (s.section LIKE '%\\_tables' ESCAPE '\\') GROUP BY 1, 2""", [t]).df()
    with_text = filings[filings.accession_no.isin(sec.accession_no)]
    r.add("filings", "INFO", f"{(filings.form == '10-K').sum()} 10-Ks and {(filings.form == '10-Q').sum()} 10-Qs; "
          f"{len(with_text)} with parsed text")
    no_text = filings[~filings.accession_no.isin(sec.accession_no)]
    if len(no_text):
        r.add("parsing", "FAIL", f"{len(no_text)} filing(s) produced no text at all",
              ", ".join(f"{x.form} {x.report_date:%Y-%m-%d}" for x in no_text.itertuples()))

    missing = []
    for f in with_text.itertuples():
        have = set(sec.loc[sec.accession_no == f.accession_no, "section"])
        missing += [f"{f.form} {f.report_date:%Y-%m-%d}: {s}" for s in EXPECTED.get(f.form, []) if s not in have]
    r.add("parsing", "FAIL" if missing else "PASS",
          "required sections found in every filing (10-K: risk factors, MD&A; 10-Q: MD&A)",
          "; ".join(missing[:6]) + (" ..." if len(missing) > 6 else ""))

    # A section far shorter than the same section in this company's other filings: probably cut off.
    sec = sec.merge(filings[["accession_no", "form", "report_date"]], on="accession_no")
    med = sec.groupby(["form", "section"])["chars"].transform("median")
    short = sec[(sec["chars"] < 0.25 * med) & (med > 2000)]
    # A 10-Q's risk factors are often just "no material changes since the 10-K": short on purpose.
    texts = {(a, b): t for a, b, t in con.execute("""SELECT s.accession_no, s.section, string_agg(s.text, ' ')
        FROM sections s JOIN filings f USING (accession_no) WHERE f.ticker = ? AND f.form IN ('10-K','10-Q')
        AND NOT (s.section LIKE '%\\_tables' ESCAPE '\\') GROUP BY 1, 2""", [t]).fetchall()}
    short = short[[not re.search(r"no material changes", texts.get((x.accession_no, x.section), ""), re.I)
                   for x in short.itertuples()]]
    r.add("parsing", "WARN" if len(short) else "PASS", "no section much shorter than usual (possible cut-off parse)",
          "; ".join(f"{x.form} {x.report_date:%Y-%m-%d} {x.section}: {x.chars:,} chars vs usual {m:,.0f}"
                    for x, m in zip(short.itertuples(), med[short.index])))

    paras = con.execute("""SELECT s.text FROM sections s JOIN filings f USING (accession_no) WHERE f.ticker = ?
                           AND f.form IN ('10-K','10-Q') AND NOT (s.section LIKE '%\\_tables' ESCAPE '\\')""",
                        [t]).fetchall()
    n = len(paras)
    # Only headers glued to real text matter; header-only paragraphs are kept on purpose (see
    # sections.strip_page_headers) so paragraph positions, and with them change IDs, never move.
    from copilot.data.sections import strip_page_headers
    glued = sum(1 for (x,) in paras if PAGE_HEADER_RE.search(x) and strip_page_headers([x])[0] != x)
    r.add("parsing", "WARN" if glued > max(3, 0.01 * n) else "PASS",
          "page headers not stuck into the text",
          f"{glued} of {n:,} paragraphs start with a page header (re-run ingest to strip them)" if glued else "")
    huge = int(sec["huge"].sum())
    r.add("parsing", "WARN" if huge > max(3, 0.01 * n) else "PASS",
          "paragraphs split properly (few over 5,000 characters)", f"{huge} very long paragraphs" if huge else "")
    # Absolute sizes: catches a parse that failed identically in every filing.
    tiny_req, tiny_other = [], []
    for x in sec.itertuples():
        floor = MIN_CHARS.get(x.form, {}).get(x.section)
        if floor and x.chars < floor:
            item = f"{x.form} {x.report_date:%Y-%m-%d} {x.section}: {x.chars:,} chars"
            (tiny_req if x.section in EXPECTED.get(x.form, []) else tiny_other).append(item)
    r.add("parsing", "FAIL" if tiny_req else "PASS",
          "required sections have real content (MD&A, and risk factors in 10-Ks)",
          (f"{len(tiny_req)} too small to be the real section, e.g. " + "; ".join(tiny_req[:3])
           + ". Probably a non-standard layout or a cross-reference: search and diffs for this company "
             "are unreliable until the parser handles it.") if tiny_req else "")
    if tiny_other:
        r.add("parsing", "WARN", "other key sections have real content",
              f"{len(tiny_other)} probably just point elsewhere in the document, e.g. " + "; ".join(tiny_other[:3]))
    check_boundaries(con, t, r, sec, filings)
    pw = con.execute("""SELECT w.warning FROM parse_warnings w JOIN filings f USING (accession_no) WHERE f.ticker = ?""",
                     [t]).fetchall()
    fallback = [w for (w,) in pw if w.startswith("used fallback")]
    pw = [(w,) for (w,) in pw if not w.startswith("used fallback")]
    serious = [w for (w,) in pw if w.startswith(("missing section", "short section"))]
    r.add("parsing", "FAIL" if serious else ("WARN" if pw else "PASS"), "no parser warnings",
          (f"{len(pw)} warnings, {len(serious)} about missing or short sections" if pw else ""))
    if fallback:
        r.add("parsing", "INFO", f"{len(fallback)} sections found by title instead of Item heading "
              "(non-standard layout, handled)")


# Overlap: long paragraphs stored under two sections of the same filing. A few are normal (companies
# repeat segment descriptions and accounting policies in MD&A and the notes); hundreds mean a
# section ran past its end into another. JPM's 10-Qs had 450+ before the fix, its 10-Ks up to 1,600.
OVERLAP_MIN, OVERLAP_SHARE = 50, 0.20
LONG_FACTOR = 2.0              # a section this many times its usual size probably ran on too far


def check_boundaries(con, t: str, r: Report, sec: pd.DataFrame, filings: pd.DataFrame) -> None:
    """Sections that ran too far: the mirror image of the too-short checks above. Every JPM 10-K
    and its 2018-2021 10-Qs passed those, because a section that swallows the next one is big,
    not small."""
    rows = con.execute("""SELECT s.accession_no, s.section, s.text FROM sections s JOIN filings f USING (accession_no)
                          WHERE f.ticker = ? AND f.form IN ('10-K','10-Q')
                            AND NOT (s.section LIKE '%\\_tables' ESCAPE '\\') AND length(s.text) > 80""",
                       [t]).fetchall()
    where: dict = {}
    for accn, section, text in rows:
        where.setdefault((accn, " ".join(text.split())), set()).add(section)
    pairs: dict = {}
    for (accn, _), names in where.items():
        if len(names) > 1:
            key = (accn, tuple(sorted(names))[:2])
            pairs[key] = pairs.get(key, 0) + 1
    size = {(x.accession_no, x.section): x.n for x in sec.itertuples()}
    label = {x.accession_no: f"{x.form} {x.report_date:%Y-%m-%d}" for x in filings.itertuples()}
    bad, some = [], []
    for (accn, (a, b)), n in sorted(pairs.items(), key=lambda kv: -kv[1]):
        if n < OVERLAP_MIN:
            continue
        item = f"{label.get(accn, accn)} {a} + {b}: {n} paragraphs in both"
        smaller = min(size.get((accn, a), n), size.get((accn, b), n))
        (bad if n >= OVERLAP_SHARE * smaller else some).append(item)
    r.add("parsing", "FAIL" if bad else ("WARN" if some else "PASS"),
          "sections don't overlap (no section ran on into the next)",
          (f"{len(bad) + len(some)} filing(s), e.g. " + "; ".join((bad + some)[:3])
           + ". Inspect with: python check_sections.py <accession>") if bad or some else "")

    med = sec.groupby(["form", "section"])["chars"].transform("median")
    long = sec[(sec["chars"] > LONG_FACTOR * med) & (med > 2000)]
    # Some companies repeat the 10-K's full risk factors in some 10-Qs and not others (Apple did
    # until 2019): no longer than the 10-K's own is normal. JPM's run-on was twice the 10-K's.
    k_risk = sec[(sec.form == "10-K") & (sec.section == "risk_factors")]["chars"].median()
    if pd.notna(k_risk):
        long = long[~((long.form == "10-Q") & (long.section == "risk_factors") & (long.chars <= 1.2 * k_risk))]
    r.add("parsing", "WARN" if len(long) else "PASS", "no section much longer than usual (possible run-on parse)",
          "; ".join(f"{x.form} {x.report_date:%Y-%m-%d} {x.section}: {x.chars:,} chars vs usual {m:,.0f}"
                    for x, m in zip(long.head(6).itertuples(), med[long.head(6).index]))
          + (f" (+{len(long) - 6} more)" if len(long) > 6 else ""))


def check_diffs(con, t: str, r: Report) -> None:
    sim = con.execute("""SELECT f.form, f.report_date, s.section, s.cosine, s.n_old, s.n_new, s.n_added, s.n_deleted, s.n_modified
                         FROM section_similarity s JOIN filings f USING (accession_no)
                         WHERE f.ticker = ? AND s.section IN ('mdna', 'risk_factors')""", [t]).df()
    if sim.empty:
        if con.execute("SELECT count(*) FROM filings WHERE ticker = ? AND form IN ('10-K','10-Q')", [t]).fetchone()[0]:
            r.add("diff", "WARN", "filings have not been compared yet", "run: python -m scripts.analyze " + t)
        return
    low = sim[sim.cosine < LOW_SIMILARITY]
    r.add("diff", "WARN" if len(low) else "PASS",
          f"MD&A and risk factors broadly similar to a year earlier (similarity >= {LOW_SIMILARITY})",
          "; ".join(f"{x.form} {x.report_date:%Y-%m-%d} {x.section}: {x.cosine:.2f} ({x.n_old} paragraphs a year "
                    f"earlier, {x.n_new} now)" for x in low.itertuples())
          + (". A real rewrite, or a parsing problem in one of the two filings: read both." if len(low) else ""))
    tot = sim.assign(unpaired=sim.n_added + sim.n_deleted, paired=sim.n_modified)
    share = tot.unpaired.sum() / max(1, tot.unpaired.sum() + tot.paired.sum())
    r.add("diff", "WARN" if share > 0.6 else "PASS", "most edited paragraphs matched to their earlier version",
          f"{share:.0%} of changed paragraphs are unmatched additions or deletions")


# ---- numbers ---------------------------------------------------------------------------------------

def check_financials(con, t: str, r: Report) -> None:
    q = con.execute("""SELECT metric, "end", value, derived FROM financials
                       WHERE ticker = ? AND period = 'Q'
                       QUALIFY row_number() OVER (PARTITION BY metric, "end" ORDER BY filed DESC) = 1""", [t]).df()
    have = {m for (m,) in con.execute("SELECT DISTINCT metric FROM financials WHERE ticker = ?", [t]).fetchall()}
    if not have:
        r.add("financials", "FAIL", "no financial data loaded", "run: python -m scripts.ingest " + t)
        return
    absent = [m for m in STANDARD if m not in have]
    if "revenue" not in have:
        r.add("financials", "FAIL", "revenue found", "no revenue concept matched: margins, growth and valuation will be empty")
    r.add("financials", "INFO", f"{len(have)} metrics loaded" + (f"; not reported: {', '.join(absent)}" if absent else ""),
          "normal for some industries (a bank has no cost of goods or gross profit)" if absent else "")

    q["end"] = pd.to_datetime(q["end"])
    rev = q[q.metric == "revenue"].sort_values("end")
    # Quarterly revenue must reach the latest filing: gaps BETWEEN quarters miss revenue that stops.
    last_filed = con.execute("""SELECT max(report_date) FROM filings WHERE ticker = ? AND form IN ('10-K','10-Q')""",
                             [t]).fetchone()[0]
    reference = pd.Timestamp(last_filed) if last_filed else q["end"].max()
    if "revenue" in have:
        if rev.empty:
            r.add("financials", "FAIL", "quarterly revenue available",
                  "revenue is only reported annually: quarterly growth and margins will be empty")
        elif reference is not None and pd.notna(reference) and (reference - rev["end"].max()).days > 100:
            r.add("financials", "FAIL", "quarterly revenue reaches the latest filing",
                  f"stops at {rev['end'].max():%Y-%m-%d}, filings run to {reference:%Y-%m-%d}: the latest quarters "
                  "probably use a revenue concept the system doesn't recognize")
    if not {"cogs", "gross_profit", "capex", "operating_income"} & have:
        r.add("financials", "INFO", "treated as a financial company (bank, insurer or broker)",
              "free cash flow, net debt, EBITDA, cash conversion, DSO and the flags built on them are left out; "
              "revenue, margins, growth and ROE are kept")
    if len(rev):
        # Quarter gaps in the last 3 years: consecutive quarter ends should be ~3 months apart.
        # The 3 years run back from the latest filing, not the last revenue quarter found: otherwise
        # revenue that stopped in 2014 (JPM, before bank revenue was handled) looked gap-free.
        recent = rev[rev["end"] >= reference - pd.DateOffset(years=3)]
        gaps = [f"{a:%Y-%m-%d} -> {b:%Y-%m-%d}" for a, b in zip(recent["end"], recent["end"].iloc[1:])
                if (b - a).days > 100]
        r.add("financials", "WARN" if gaps else "PASS", "no missing quarters of revenue in the last 3 years",
              "gaps: " + "; ".join(gaps) if gaps else "")
        latest_end = rev["end"].max()
        for m in CORE_FLOWS[1:]:
            mq = q[(q.metric == m) & (q["end"] >= latest_end - pd.DateOffset(years=3))]
            if m in have and len(mq) < len(recent) - 1:
                r.add("financials", "WARN", f"{m} reported for as many recent quarters as revenue",
                      f"{len(mq)} quarters vs {len(recent)} for revenue")
        bad = rev[rev.value <= 0]
        r.add("financials", "FAIL" if len(bad) else "PASS", "quarterly revenue always positive",
              ", ".join(f"{x:%Y-%m-%d}" for x in bad["end"]))
        # Q4 is usually derived (full year minus nine months). A derived quarter far from its
        # neighbours suggests the full year and the nine months came from different periods.
        odd = []
        for x in rev[rev.derived].itertuples():
            nb = rev[(rev["end"] < x.end) & (rev["end"] >= x.end - pd.DateOffset(months=10))]
            if len(nb) >= 2 and not (0.5 * nb.value.mean() <= x.value <= 2.0 * nb.value.mean()):
                odd.append(f"{x.end:%Y-%m-%d}: {x.value / 1e9:.1f}bn vs ~{nb.value.mean() / 1e9:.1f}bn")
        r.add("financials", "WARN" if odd else "PASS", "derived fourth quarters in line with the quarters before",
              "; ".join(odd))
    # Within the last 5 years: the window trends and valuation history use. (GE's 2015-16 quarters,
    # from the GE Capital era, have mismatched revenue tags but nothing reads them.)
    gp = q[q.metric == "gross_profit"].merge(q[q.metric == "revenue"], on="end", suffixes=("_gp", "_rev"))
    gp = gp[gp["end"] >= reference - pd.DateOffset(years=5)] if pd.notna(reference) else gp
    over = gp[gp.value_gp > gp.value_rev * 1.001]
    r.add("financials", "FAIL" if len(over) else "PASS", "gross profit never above revenue (last 5 years)",
          ", ".join(f"{x:%Y-%m-%d}" for x in over["end"]))
    recent_cut = q["end"].max() - pd.DateOffset(years=3)      # old filings followed other conventions
    for m in ("capex", "sbc", "interest_expense"):
        neg = q[(q.metric == m) & (q.value < 0) & (q["end"] >= recent_cut)]
        if len(neg):
            r.add("financials", "WARN", f"{m} recorded as a positive amount",
                  f"{len(neg)} negative quarters (sign convention may differ for this company)")


def check_computed(con, t: str, r: Report) -> None:
    f = con.execute("""SELECT metric, value, quarter_end, as_of FROM fundamentals WHERE ticker = ?
                       QUALIFY rank() OVER (ORDER BY as_of DESC) = 1""", [t]).df()
    if f.empty:
        r.add("computed", "INFO", "no computed metrics (financials-only companies get them when ingested in full)")
        return
    vals = dict(zip(f.metric, f.value))
    r.add("computed", "INFO", f"latest snapshot: quarter ended {pd.Timestamp(f.quarter_end.iloc[0]):%Y-%m-%d}, "
          f"as of {pd.Timestamp(f.as_of.iloc[0]):%Y-%m-%d}")
    empty = [m for m, v in vals.items() if v is None or pd.isna(v)]
    if empty:
        r.add("computed", "INFO", f"{len(empty)} metrics not computable", ", ".join(sorted(empty)))
    odd = [f"{m} = {vals[m]:.1%}" for m in ("gross_margin", "operating_margin", "net_margin", "fcf_margin_ttm")
           if m in vals and pd.notna(vals[m]) and not -1.0 <= vals[m] <= 1.0]
    odd += [f"{m} = {vals[m]:.0f} days" for m in ("dso", "dio") if m in vals and pd.notna(vals[m]) and not 0 <= vals[m] <= 365]
    r.add("computed", "WARN" if odd else "PASS", "margins within -100%..100% and day counts within a year",
          "; ".join(odd))


def check_market(con, t: str, r: Report) -> None:
    px = con.execute("SELECT max(date), count(*) FROM prices WHERE ticker = ?", [t]).fetchone()
    if not px[1]:
        r.add("market", "WARN", "share prices loaded", "none: valuation and market facts will be empty")
        return
    r.add("market", "INFO", f"{px[1]:,} days of prices, latest {pd.Timestamp(px[0]):%Y-%m-%d}")
    splits = con.execute("SELECT date, ratio FROM splits WHERE ticker = ? AND date >= '2015-01-01' ORDER BY date",
                         [t]).fetchall()
    if splits:
        r.add("market", "INFO", "stock splits: " + ", ".join(f"{pd.Timestamp(d):%Y-%m-%d} ({x:g}-for-1)" for d, x in splits),
              "per-share figures and P/E across a split are the riskiest numbers: check them against a public source")


def check_point_in_time(con, t: str, r: Report) -> None:
    early = con.execute("""SELECT form, report_date, accepted_at_utc FROM filings
                           WHERE ticker = ? AND form IN ('10-K','10-Q') AND accepted_at_utc < report_date""", [t]).df()
    r.add("timing", "FAIL" if len(early) else "PASS", "every filing accepted after its period ended",
          "; ".join(f"{x.form} {x.report_date:%Y-%m-%d}" for x in early.itertuples()))
    pre = con.execute("""SELECT count(*) FROM financials WHERE ticker = ? AND period IN ('Q','FY') AND filed < "end" """,
                      [t]).fetchone()[0]
    r.add("timing", "FAIL" if pre else "PASS", "every figure filed after the period it describes",
          f"{pre} figures dated before their period ended" if pre else "")


def headline(con, t: str, r: Report) -> None:
    rows = con.execute("""SELECT metric, "end", value, filed FROM financials WHERE ticker = ? AND period = 'FY'
                          AND metric IN ('revenue', 'net_income')
                          QUALIFY row_number() OVER (PARTITION BY metric, "end" ORDER BY filed DESC) = 1
                          ORDER BY "end" DESC, metric DESC LIMIT 4""", [t]).df()
    for x in rows.itertuples():
        r.add("headline", "INFO", f"fiscal year ended {pd.Timestamp(x.end):%Y-%m-%d}: {x.metric} ${x.value / 1e9:,.2f}bn "
              f"(filed {pd.Timestamp(x.filed):%Y-%m-%d})")
    if len(rows):
        r.add("headline", "INFO", "compare these with the company's annual report or earnings release")


def run(con, tickers: list[str]) -> list[Report]:
    out = []
    for t in tickers:
        r = Report(t)
        for check in (check_parsing, check_diffs, check_financials, check_computed, check_market,
                      check_point_in_time, headline):
            try:
                check(con, t, r)
            except Exception as e:                  # a broken check is itself a finding
                r.add(check.__name__.replace("check_", ""), "FAIL", "check could not run", f"{type(e).__name__}: {e}")
        out.append(r)
    return out


def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    p = argparse.ArgumentParser()
    p.add_argument("tickers", nargs="*")
    p.add_argument("--all", action="store_true", help="every company in the database")
    args = p.parse_args()
    con = db.connect()
    tickers = [t.upper() for t in args.tickers]
    if args.all or not tickers:
        tickers = [x for (x,) in con.execute("SELECT DISTINCT ticker FROM financials ORDER BY 1").fetchall()]
    reports = run(con, tickers)
    for r in reports:
        r.print()
    print("\nSummary:")
    for r in reports:
        c = r.counts()
        print(f"  {r.ticker:6} {c['PASS']:3} pass  {c['WARN']:2} warn  {c['FAIL']:2} fail")


if __name__ == "__main__":
    main()
