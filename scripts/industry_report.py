"""An industry research report from the filings: what changed, on which themes, at which companies.

    python -m scripts.industry_report --prepare          # first time: load and diff the 8 companies
    python -m scripts.industry_report                    # the report, from what's loaded (no AI)
    python -m scripts.industry_report --summarize        # plus a verified AI summary (one call)
    python -m scripts.industry_report --tickers NVDA AMD INTC --name ai_chips

Default industry: eight US semiconductor companies across the AI value chain, whose fiscal years
end in seven different months (each is read on its own calendar):

    NVDA  accelerators (GPUs)      AMD   CPUs and accelerators     INTC  CPUs and foundry
    AVGO  custom AI chips, network  QCOM  mobile and edge           MU    memory (HBM)
    AMAT  equipment                 LRCX  equipment

For each company, its latest 10-K is compared with the 10-K a year earlier (and its latest 10-Q
with the same quarter a year earlier), paragraph by paragraph, using the change detection that
`analyze` already ran. The report shows:
  1. Key metrics, latest quarter: growth, margins, inventory days, cash generation, leverage.
  2. How much each company's risk factors and MD&A changed (similarity, paragraphs added/removed).
  3. A theme matrix: new, rewritten and removed paragraphs per company on export controls and
     China, AI demand, customer concentration, supply chain, tariffs, Taiwan, CHIPS funding...
  4. The most informative changes, quoted, with their filing and section.
  5. Changes to revenue recognition and related accounting language.
Every line comes from the data, with its source. A CSV of all theme matches is written for review.
Themes are matched by keyword patterns (listed below), so read the quotes: a match is a lead to
check, not a conclusion.
"""
from __future__ import annotations

import argparse
import csv
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

import pandas as pd

from copilot import config
from copilot.store import db

SEMIS = ["NVDA", "AMD", "INTC", "AVGO", "QCOM", "MU", "AMAT", "LRCX"]
ROLES = {"NVDA": "AI accelerators (GPUs)", "AMD": "CPUs and AI accelerators", "INTC": "CPUs and foundry",
         "AVGO": "custom AI chips and networking", "QCOM": "mobile and edge chips", "MU": "memory (incl. HBM)",
         "AMAT": "chip-making equipment", "LRCX": "chip-making equipment"}

THEMES = {
    "Export controls & China": r"export control|entity list|license requirement|Bureau of Industry and Security|"
                               r"\bBIS\b|\bChina\b|\bPRC\b|Chinese",
    "AI & data center demand": r"\bAI\b|artificial intelligence|data cent(?:er|re)|generative|large language|"
                               r"accelerated computing|hyperscal",
    "Customer concentration": r"significant customer|largest customer|limited number of customers|"
                              r"customer concentration|\d+% of (?:our )?(?:total )?(?:net )?revenue",
    "Supply chain & foundry": r"\bTSMC\b|Taiwan Semiconductor|foundr(?:y|ies)|wafer|advanced packaging|CoWoS|"
                              r"sole source|single source|supply constrain|capacity constrain",
    "Tariffs & trade policy": r"tariff|Section 232|trade (?:war|polic|restriction|tension)|retaliat",
    "Taiwan & geopolitics": r"\bTaiwan\b|geopolitic|cross-strait|military conflict|\bwar\b",
    "Government funding (CHIPS)": r"CHIPS Act|CHIPS and Science|government (?:grant|incentive|funding)|subsid",
    "Inventory & demand cycle": r"inventor(?:y|ies)|excess|obsolesc|write-down|cyclical|demand (?:fluctuat|volatil)",
    "Energy & power": r"\bpower (?:supply|availability|constraint)|energy (?:cost|consumption|availability)|electricity",
}
THEME_SECTIONS = ("risk_factors", "mdna", "business", "legal", "market_risk")
REVREC = re.compile(r"revenue recogni|performance obligation|transaction price|standalone selling price|"
                    r"recogni[sz]ed (?:over time|at a point in time|ratably)|principal (?:versus|vs\.?) agent|"
                    r"bill-and-hold|variable consideration|price protection|right of return|"
                    r"deferred revenue|contract liabilit|rebate", re.I)
REVREC_SECTIONS = ("financial_statements", "mdna")
METRICS = [("revenue_growth_yoy", "Revenue growth y/y"), ("gross_margin", "Gross margin"),
           ("gross_margin_change_yoy", "Gross margin change y/y"), ("operating_margin", "Operating margin"),
           ("dio", "Inventory days"), ("fcf_margin_ttm", "FCF margin (TTM)"),
           ("net_debt_to_ebitda", "Net debt / EBITDA")]
QUOTE_CHARS = 320


# ---- preparing the data ---------------------------------------------------------------------------

def prepare(tickers: list[str], start: str) -> None:
    """Load missing companies (filings since `start`) and run change detection for all of them."""
    from scripts.rag_testbed import covers, loaded_since, run_ingest
    con = db.connect()
    todo = [t for t in tickers if not covers(loaded_since(con, t)[1], date.fromisoformat(start))]
    con.close()
    for t in todo:
        print(f"  loading {t} ...", end=" ", flush=True)
        ok, err = run_ingest(t, start)
        print("ok" if ok else f"ERROR: {err}")
    for t in tickers:
        print(f"  detecting changes for {t} ...", end=" ", flush=True)
        p = subprocess.run([sys.executable, "-m", "scripts.analyze", t], capture_output=True, text=True, cwd=config.ROOT)
        print("ok" if p.returncode == 0 else f"ERROR: {(p.stderr or p.stdout).strip().splitlines()[-1:]}")


# ---- reading the data ------------------------------------------------------------------------------

def fiscal_name(con, ticker: str, report_date) -> str:
    from copilot.analysis.periods import fiscal_label
    ends = [r[0] for r in con.execute("SELECT report_date FROM filings WHERE ticker = ? AND form = '10-K'", [ticker]).fetchall()]
    months = pd.Series([(pd.Timestamp(d) - pd.Timedelta(days=10)).month for d in ends])
    fy, q = fiscal_label(report_date, int(months.mode()[0]) if len(months) else 12, ticker)
    return f"FY{fy}" if q == 4 else f"Q{q} FY{fy}"


def latest_pair(con, ticker: str, form: str):
    """(new filing, prior filing) for the latest `form` that change detection compared."""
    row = con.execute("""
        SELECT f.accession_no, f.report_date, s.prior_accession_no, p.report_date
        FROM section_similarity s JOIN filings f ON f.accession_no = s.accession_no
        JOIN filings p ON p.accession_no = s.prior_accession_no
        WHERE f.ticker = ? AND f.form = ? ORDER BY f.report_date DESC LIMIT 1""", [ticker, form]).fetchone()
    return row


def changes_for(con, accession_no: str) -> pd.DataFrame:
    return con.execute("""
        SELECT change_id, section, change_type, similarity, coalesce(text_before, '') AS before,
               coalesce(text_after, '') AS after, coalesce(counterpart, '') AS counterpart
        FROM filing_changes WHERE accession_no = ? AND change_type IN ('added', 'deleted', 'modified')""",
        [accession_no]).df()


def kind_of(row) -> str:
    """'new' (added, nothing similar before), 'rewritten' (reworded, or added/deleted with a similar
    counterpart), 'removed' (deleted, nothing similar after)."""
    if row["change_type"] == "modified" or row["counterpart"]:
        return "rewritten"
    return "new" if row["change_type"] == "added" else "removed"


def quote(text: str, pattern: str) -> str:
    """The sentence containing the first match (abbreviations like "U.S." don't end it), at most
    QUOTE_CHARS."""
    from copilot.analysis.verify import _split_sentences
    m = re.search(pattern, text, re.I)
    if not m:
        return text[:QUOTE_CHARS]
    out, pos = "", 0
    for sent in _split_sentences(text):
        start = text.find(sent, pos)
        if start <= m.start() < start + len(sent):
            out = sent
            break
        pos = max(pos, start)
    out = out or text[max(0, m.start() - 120):m.start() + 200]
    return out if len(out) <= QUOTE_CHARS else out[:QUOTE_CHARS].rsplit(" ", 1)[0] + " ..."


def theme_hits(df: pd.DataFrame) -> list[dict]:
    hits = []
    for _, r in df[df["section"].isin(THEME_SECTIONS)].iterrows():
        text = r["after"] if r["change_type"] != "deleted" else r["before"]
        for theme, pat in THEMES.items():
            if re.search(pat, text, re.I):
                hits.append({"theme": theme, "kind": kind_of(r), "section": r["section"], "change_id": r["change_id"],
                             "similarity": r["similarity"], "quote": quote(text, pat), "len": len(text),
                             "before": quote(r["before"], pat) if r["change_type"] == "modified" else ""})
    return hits


def revrec_hits(df: pd.DataFrame) -> list[dict]:
    out = []
    for _, r in df[df["section"].isin(REVREC_SECTIONS)].iterrows():
        text = r["after"] if r["change_type"] != "deleted" else r["before"]
        if REVREC.search(text):
            out.append({"kind": kind_of(r), "section": r["section"], "change_id": r["change_id"],
                        "quote": quote(text, REVREC.pattern),
                        "before": quote(r["before"], REVREC.pattern) if r["change_type"] == "modified" else ""})
    return out


def latest_metrics(con, ticker: str) -> dict:
    from copilot.analysis.agent_tools import COMPUTED
    out = {}
    for m, _ in METRICS:
        row = con.execute("""
            SELECT quarter_end, value FROM fundamentals WHERE ticker = ? AND metric = ? AND value IS NOT NULL
            ORDER BY quarter_end DESC, as_of DESC LIMIT 1""", [ticker, m]).fetchone()
        if row:
            out[m] = (pd.Timestamp(row[0]), row[1], COMPUTED[m](row[1]))
    return out


def similarity(con, accession_no: str) -> dict:
    rows = con.execute("""SELECT section, cosine, n_added, n_deleted, n_modified FROM section_similarity
                          WHERE accession_no = ?""", [accession_no]).fetchall()
    return {r[0]: r[1:] for r in rows}


# ---- the report --------------------------------------------------------------------------------------

def build(con, tickers: list[str], name: str) -> tuple[str, list[dict], dict]:
    lines, all_hits, facts = [], [], {"metrics": [], "changes": []}
    today = date.today().isoformat()
    lines += [f"# Industry report: {name}", "",
              f"_Generated {today} from SEC filings loaded in the Analyst Copilot database. Each company's latest "
              f"10-K is compared with its 10-K a year earlier, paragraph by paragraph; themes are matched by "
              f"keyword patterns, so every count is a lead to read, not a conclusion._", ""]

    # 1. metrics
    lines += ["## 1. Key metrics (latest quarter loaded)", "",
              "| Company | Role | Quarter ended | " + " | ".join(lbl for _, lbl in METRICS) + " |",
              "|---|---|---|" + "---|" * len(METRICS)]
    for t in tickers:
        m = latest_metrics(con, t)
        q = max((v[0] for v in m.values()), default=None)
        lines.append(f"| {t} | {ROLES.get(t, '')} | {q:%Y-%m-%d} | " if q is not None else f"| {t} | {ROLES.get(t, '')} | - | ")
        lines[-1] += " | ".join(m[k][2] if k in m else "-" for k, _ in METRICS) + " |"
        for k, lbl in METRICS:
            if k in m:
                facts["metrics"].append((t, lbl, m[k][0], m[k][1], m[k][2]))
    lines += ["", "_Source: computed from SEC XBRL figures. Each company's own fiscal quarter._", ""]

    # 2. how much disclosures changed
    lines += ["## 2. How much the annual disclosures changed", "",
              "| Company | Latest 10-K | Compared with | Risk factors: similarity | new / rewritten / removed paragraphs | MD&A: similarity |",
              "|---|---|---|---|---|---|"]
    pairs, per_company = {}, {}
    for t in tickers:
        pair = latest_pair(con, t, "10-K")
        if not pair:
            lines.append(f"| {t} | not compared yet: run with --prepare | | | | |")
            continue
        accn, d_new, prior, d_old = pair
        pairs[t] = pair
        df = changes_for(con, accn)
        per_company[t] = df
        sim = similarity(con, accn)
        rf = df[df["section"] == "risk_factors"].apply(kind_of, axis=1).value_counts() if len(df) else pd.Series(dtype=int)
        rf_s = sim.get("risk_factors", (None,))[0]
        md_s = sim.get("mdna", (None,))[0]
        lines.append(f"| {t} | {fiscal_name(con, t, d_new)} ({pd.Timestamp(d_new):%Y-%m-%d}) | "
                     f"{fiscal_name(con, t, d_old)} | {rf_s:.3f} | " if rf_s is not None else
                     f"| {t} | {fiscal_name(con, t, d_new)} | {fiscal_name(con, t, d_old)} | - | ")
        lines[-1] += (f"{rf.get('new', 0)} / {rf.get('rewritten', 0)} / {rf.get('removed', 0)} | "
                      f"{md_s:.3f} |" if md_s is not None else f"{rf.get('new', 0)} / {rf.get('rewritten', 0)} / "
                      f"{rf.get('removed', 0)} | - |")
    lines += ["", "_Similarity: 1.000 = the same vocabulary as a year earlier; lower = more rewritten. A large "
              "drop in risk-factor similarity is a known signal worth reading (\"Lazy Prices\", Cohen, Malloy "
              "and Nguyen)._", ""]

    # 3. theme matrix
    lines += ["## 3. Themes: new / rewritten paragraphs in the latest 10-K", "",
              "| Theme | " + " | ".join(tickers) + " |", "|---|" + "---|" * len(tickers)]
    hits_by = {t: theme_hits(per_company[t]) if t in per_company else [] for t in tickers}
    for theme in THEMES:
        cells = []
        for t in tickers:
            h = [x for x in hits_by[t] if x["theme"] == theme]
            new, rew = sum(x["kind"] == "new" for x in h), sum(x["kind"] == "rewritten" for x in h)
            cells.append(f"{new} / {rew}" if h else "-")
        lines.append(f"| {theme} | " + " | ".join(cells) + " |")
    lines += ["", "_Each cell: genuinely new paragraphs / rewritten paragraphs mentioning the theme. A paragraph "
              "can mention several themes._", ""]

    # 4. notable changes per company
    lines += ["## 4. Notable changes, by company", ""]
    for t in tickers:
        if t not in pairs:
            continue
        accn, d_new, prior, d_old = pairs[t]
        src = f"{t} 10-K {fiscal_name(con, t, d_new)} vs {fiscal_name(con, t, d_old)}"
        hits = sorted(hits_by[t], key=lambda x: ({"new": 0, "rewritten": 1, "removed": 2}[x["kind"]], -x["len"]))
        seen, shown = set(), 0
        lines += [f"### {t}: {ROLES.get(t, '')}", ""]
        for h in hits:
            if h["change_id"] in seen or shown >= 5:
                continue
            seen.add(h["change_id"])
            shown += 1
            lines.append(f"- **{h['theme']}**, {h['kind']} ({h['section']}): \"{h['quote']}\"")
            if h["before"]:
                lines.append(f"  - a year earlier: \"{h['before']}\"")
            lines.append(f"  - _source: {src}, change {h['change_id']}_")
            facts["changes"].append((t, h["theme"], h["kind"], h["section"], h["quote"], src))
        if not shown:
            lines.append("- No theme matches among the changed paragraphs.")
        lines.append("")
        for h in hits_by[t]:
            all_hits.append({"ticker": t, "source": src, **{k: v for k, v in h.items() if k != "len"}})

    # 5. revenue recognition
    lines += ["## 5. Revenue recognition and related accounting language", ""]
    any_rev = False
    for t in tickers:
        if t not in pairs:
            continue
        accn, d_new, prior, d_old = pairs[t]
        rr = revrec_hits(per_company[t])
        if not rr:
            continue
        any_rev = True
        lines.append(f"**{t}** ({fiscal_name(con, t, d_new)} vs {fiscal_name(con, t, d_old)}):")
        for h in rr[:4]:
            lines.append(f"- {h['kind']} ({h['section']}): \"{h['quote']}\"")
            if h["before"]:
                lines.append(f"  - a year earlier: \"{h['before']}\"")
        lines.append("")
    if not any_rev:
        lines += ["No changed paragraphs mention revenue recognition terms.", ""]

    lines += ["## Method", "",
              "- Filings: SEC EDGAR 10-K and 10-Q text, parsed into sections; figures from XBRL company facts.",
              "- Comparison: each 10-K against the company's previous 10-K, paragraph by paragraph. 'New' = added "
              "with nothing similar a year earlier; 'rewritten' = reworded, or added/removed with a similar "
              "paragraph on the other side; 'removed' = deleted with nothing similar after.",
              "- Themes: keyword patterns over changed paragraphs in risk factors, MD&A, business, legal "
              "proceedings and market risk. Revenue recognition: patterns over the financial statements and MD&A.",
              "- Fiscal years follow each company's own calendar (fiscal year N ends in calendar year N).",
              f"- Patterns: " + "; ".join(f"{k}: `{v}`" for k, v in THEMES.items()), ""]
    return "\n".join(lines), all_hits, facts


SUMMARY_SYSTEM = """You are an equity research analyst covering the semiconductor industry. Write a summary of
the findings below for an investment committee: 4-6 bullet points of the most important, specific changes
across companies, then 2-3 bullets on what they imply for the investment case, then 1-2 bullets on what to
check next. Rules: use ONLY the facts below, citing their IDs like [C3] or [F2] after each statement; copy
numbers as written; never calculate; no buy/sell recommendations or price targets; say what's uncertain."""


def summarize(facts: dict, llm) -> str:
    from copilot.analysis.facts import FactSheet
    from copilot.analysis.verify import DEFAULT_EXTRA_CHECKS, appendix, verify
    sheet = FactSheet("industry", date.today().isoformat())
    for t, lbl, q, v, disp in facts["metrics"]:
        sheet.add("metrics", f"{t} {lbl}, quarter ended {q:%Y-%m-%d}", v, lambda _x, d=disp: d, "SEC XBRL (computed)")
    for t, theme, kind, section, text, src in facts["changes"]:
        sheet.add_text("changes", f"{t}: {theme}, {kind} paragraph ({section})", text, src)
    prompt = "\n".join(f"[{f.id}] {f.label}: {f.display}" for f in sheet.facts)
    draft = llm.call_text(SUMMARY_SYSTEM, prompt)
    cleaned, rep = verify(draft, sheet, DEFAULT_EXTRA_CHECKS)
    return "## Summary (AI-written, verified against the facts in this report)\n\n" + cleaned + appendix(sheet, rep)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tickers", nargs="+", default=SEMIS)
    p.add_argument("--name", default="semiconductors")
    p.add_argument("--prepare", action="store_true", help="load missing companies and run change detection first")
    p.add_argument("--start", default="2022-01-01", help="with --prepare: earliest filing date to load")
    p.add_argument("--summarize", action="store_true", help="add an AI summary, verified against the report's facts")
    p.add_argument("--out", default="reports")
    args = p.parse_args()
    tickers = [t.upper() for t in args.tickers]
    if args.prepare:
        prepare(tickers, args.start)
    con = db.connect()
    report, hits, facts = build(con, tickers, args.name)
    if args.summarize:
        from copilot.analysis.llm import WRITER_MODEL, AnthropicLLM
        report = report.replace("## 1. Key metrics", summarize(facts, AnthropicLLM(model=WRITER_MODEL, max_tokens=4000))
                                + "\n## 1. Key metrics", 1)
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    md, cs = out / f"{args.name}_{date.today():%Y%m%d}.md", out / f"{args.name}_{date.today():%Y%m%d}_themes.csv"
    md.write_text(report)
    with cs.open("w", newline="") as f:
        w = csv.DictWriter(f, ["ticker", "source", "theme", "kind", "section", "change_id", "similarity", "quote", "before"])
        w.writeheader()
        w.writerows(hits)
    print(f"Wrote {md} and {cs} ({len(hits)} theme matches).")


if __name__ == "__main__":
    main()
