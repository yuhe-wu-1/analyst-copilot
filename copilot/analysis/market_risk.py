"""Market-risk numbers from bank filings: VaR, rate sensitivities, backtesting, methodology.

Banks disclose these in Item 7A (market risk) or, often, in a "Market Risk Management" part of
MD&A that Item 7A points to. The numbers sit in tables, which XBRL company facts doesn't carry, so
this reads the tables the parser keeps as readable rows ("Table: ... (in millions): Interest rate:
Three months ended September 30, 2025 Average $45 million; ..."), plus a few standard sentences.

Extracted, per filing and period:
  var                VaR by risk type (interest rate, FX, equity, commodity, credit, diversification,
                     total), by statistic (average, high, low, period end), in $ millions
  nii_sensitivity    change in net interest income for a rate shock ("+100bp"), $ millions or %
  eve_sensitivity    the same for economic value of equity
  backtest_exceptions  days actual losses exceeded VaR
  loss_days          days with trading losses
  var_confidence     the VaR confidence level, %       var_horizon_days  its holding period, days

Then flags (`flag_changes`): total VaR up more than 20% on the prior period; any risk type up more
than 50%; backtesting exceptions rising, or reaching 5 (the Basel "yellow zone" for a 99% one-day
VaR over 250 days); a rate sensitivity changing sign; a change in confidence level or horizon,
which means the VaR is no longer comparable with earlier periods.

Every number keeps its source (section, table title or sentence), so it can be checked by hand.
Layouts vary by bank: check the extracted table against the filing before relying on it.
"""
from __future__ import annotations

import re

import pandas as pd

TEXT_SECTIONS = ("market_risk", "mdna", "risk_factors", "financial_statements")

RISK_TYPES = [        # first match wins: more specific first
    ("diversification", r"diversif|portfolio effect|correlation benefit|offset"),
    ("interest_rate", r"interest rate|fixed income|\brates?\b"),
    ("fx", r"foreign exchange|currenc|\bfx\b"),
    ("equity", r"equit"),
    ("commodity", r"commodit"),
    ("credit", r"credit"),
    ("total", r"\btotal\b|firm|aggregate|\btrading var\b|^var\b|overall|^value[- ]at[- ]risk"),
]
STATS = [("avg", r"\bavg\b|average|\bmean\b"), ("low", r"\bmin\b|minimum|\blow\b"),
         ("high", r"\bmax\b|maximum|\bhigh\b|peak"), ("end", r"\bat\b|period[- ]end|\bend\b|as of|ending")]
_MONTHS = "january february march april may june july august september october november december".split()
_DATE = re.compile(r"(" + "|".join(m.capitalize() for m in _MONTHS) + r"|" + "|".join(m[:3].capitalize() for m in _MONTHS)
                   + r")\.?\s+(\d{1,2}),?\s+((?:19|20)\d\d)")
_YEAR = re.compile(r"\b((?:19|20)\d\d)\b")
_VALUE = re.compile(r"(?P<head>[^;:]*?)\s?(?P<val>-?\$?[\d,]+(?:\.\d+)?(?:\s(?:thousand|million|billion))?%?|nil)\s*(?=;|$)")
# A row: "Label: heading value; heading value." Labels never contain "$" or ";", which is how the
# end of one row is told from a value that merely starts with a sign ("-$22 million").
_ROW = re.compile(r"(?P<label>[A-Z(+\-−–\d][^:$;]{0,140}?):\s(?P<cells>[^:]*?\d[^:]*?)\.(?=\s+[A-Z(+\-−–\d][^:;$]{0,140}?:\s|\s*$)")
_SHOCK = re.compile(r"([+\-−–]?\s?\d{2,3})\s*(?:bps?\b|basis[- ]points?)|(up|down|increase|decrease|rise|fall|"
                    r"higher|lower)\s+(?:of\s+|in\s+rates\s+of\s+)?(\d{2,3})\s*(?:bps?\b|basis[- ]points?)", re.I)
_NUMWORD = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}
_NUM = r"(\d{1,3}|no|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
_BACKTEST = [re.compile(rf"\b{_NUM}\s+(?:VaR\s+)?back-?testing\s+exceptions?", re.I),
             re.compile(rf"losses\s+exceeded\s+(?:the\s+)?(?:daily\s+|one-day\s+)?(?:VaR|value[- ]at[- ]risk)\s+"
                        rf"(?:on|in|for)\s+{_NUM}\s+(?:trading\s+)?(?:days?|occasions?|instances?)", re.I),
             re.compile(rf"there\s+(?:were|was)\s+{_NUM}\s+(?:VaR\s+)?(?:back-?testing\s+)?exceptions?", re.I)]
_LOSS_DAYS = [re.compile(rf"(?:trading\s+)?losses\s+on\s+{_NUM}\s+(?:of\s+the\s+)?(?:\d+\s+)?(?:trading\s+)?days", re.I),
              re.compile(rf"\b{_NUM}\s+(?:trading\s+)?days\s+(?:with|of)\s+(?:net\s+)?(?:trading\s+)?losses", re.I)]
_CONFIDENCE = re.compile(r"(9\d(?:\.\d)?)\s?(?:%|percent)\s+confidence", re.I)
_LEVEL = re.compile(r"\b(9\d(?:\.\d)?)\s?(?:%|percent)", re.I)   # "99 percent" in a heading or title
_HORIZON = re.compile(r"\b(one|1|ten|10)[- ]day\b", re.I)


def _count(tok: str) -> int:
    t = tok.lower()
    return 0 if t == "no" else _NUMWORD.get(t, None) if t in _NUMWORD else int(t)


def _basis(label: str, col: str, title: str, risk_type: str) -> str:
    """What makes a VaR figure comparable with another: its confidence level (99% and 95% VaR are
    different numbers, and some banks report both), and, for rows that aren't a plain risk type or
    the firm-wide total, the portfolio they describe ("fair value option loans")."""
    lvl = _LEVEL.search(col) or _LEVEL.search(title)
    parts = [f"{lvl.group(1)}%"] if lvl else []
    plain = label.strip().lower()
    if risk_type == "other" or (risk_type == "total" and len(plain.split()) > 3):
        parts.append(re.sub(r"\s+", " ", plain)[:70])
    return " | ".join(parts)


def _risk_type(label: str) -> str:
    low = label.lower()
    for name, pat in RISK_TYPES:
        if re.search(pat, low):
            return name
    return "other"


def _stat(head: str) -> str:
    low = head.lower()
    for name, pat in STATS:
        if re.search(pat, low):
            return name
    return "value"


def _period(head: str, filing_end: pd.Timestamp) -> pd.Timestamp:
    """The date a column describes: a full date in its heading, else the filing's period end, moved
    to the year in the heading for a comparative column ("2024" in a 2025 filing)."""
    m = _DATE.search(head)
    if m:
        mon = next(i for i, x in enumerate(_MONTHS, 1) if x.startswith(m.group(1)[:3].lower()))
        return pd.Timestamp(int(m.group(3)), mon, int(m.group(2)))
    y = _YEAR.search(head)
    if y and int(y.group(1)) != filing_end.year:
        try:
            return filing_end.replace(year=int(y.group(1)))
        except ValueError:                       # Feb 29
            return filing_end.replace(year=int(y.group(1)), day=28)
    return filing_end


def _value(tok: str) -> tuple[float, str] | None:
    """(value, unit) of a cell: dollar amounts in $ millions, percentages as %."""
    if tok == "nil":
        return None
    neg = tok.startswith("-")
    t = tok.lstrip("-").replace("$", "").replace(",", "").strip()
    pct = t.endswith("%")
    t = t.rstrip("%")
    scale = 1.0
    for word, k in (("thousand", 1e-3), ("million", 1.0), ("billion", 1e3)):
        if t.endswith(word):
            scale, t = k, t[: -len(word)].strip()
    try:
        v = float(t) * (1 if pct else scale)
    except ValueError:
        return None
    return (-v if neg else v), ("pct" if pct else "usd_m")


def table_rows(text: str) -> tuple[str, list[tuple[str, list[tuple[str, str]]]]]:
    """(title, [(row label, [(column heading, value text)])]) of a table written by the parser."""
    m = re.match(r"Table:?\s*(?P<title>.*?):\s(?=[A-Z(+\-−–\d])", text)
    title = m.group("title") if m else ""
    body = text[m.end():] if m else text
    rows = []
    for r in _ROW.finditer(body):
        cells = [(c.group("head").strip(), c.group("val")) for c in _VALUE.finditer(r.group("cells"))]
        if cells:
            rows.append((r.group("label").strip(), cells))
    return title, rows


def extract_tables(text: str, filing_end: pd.Timestamp, source: str) -> list[dict]:
    title, rows = table_rows(text)
    head = f"{title} {text[:200]}"
    out = []
    is_var = bool(re.search(r"\bVaR\b", text) or re.search(r"value[- ]at[- ]risk", text, re.I))
    sens = (re.search(r"net interest income|\bNII\b|economic value of equity|\bEVE\b", head, re.I)
            and re.search(r"basis[- ]points?|\bbps?\b|parallel|shock|rate (?:shift|change)", text, re.I))
    if is_var and not sens:
        for label, cells in rows:
            rt = _risk_type(label)
            for col, val in cells:
                v = _value(val)
                if v:
                    out.append({"metric": "var", "risk_type": rt, "stat": _stat(col), "value": v[0], "unit": v[1],
                                "period_end": _period(col, filing_end), "label": f"{label} | {col}",
                                "source": f"{source}: {title[:80]}", "basis": _basis(label, col, title, rt)})
    elif sens:
        metric = "eve_sensitivity" if re.search(r"economic value|\bEVE\b", head, re.I) else "nii_sensitivity"
        for label, cells in rows:
            shock = _shock(label) or None
            for col, val in cells:
                s = shock or _shock(col)
                v = _value(val)
                if s and v:
                    out.append({"metric": metric, "risk_type": s, "stat": "value", "value": v[0], "unit": v[1],
                                "period_end": _period(col, filing_end), "label": f"{label} | {col}",
                                "source": f"{source}: {title[:80]}"})
    return out


def _shock(text: str) -> str | None:
    m = _SHOCK.search(text)
    if not m:
        return None
    if m.group(1):
        n = m.group(1).replace(" ", "").replace("−", "-").replace("–", "-")
        return (n if n[0] in "+-" else "+" + n) + "bp"
    sign = "-" if m.group(2).lower() in ("down", "decrease", "fall", "lower") else "+"
    return f"{sign}{m.group(3)}bp"


def extract_text(paragraphs: list[str], filing_end: pd.Timestamp, source: str) -> list[dict]:
    out = []
    for p in paragraphs:
        for metric, patterns in (("backtest_exceptions", _BACKTEST), ("loss_days", _LOSS_DAYS)):
            for rx in patterns:
                m = rx.search(p)
                if m:
                    n = _count(m.group(1))
                    if n is not None:
                        out.append({"metric": metric, "risk_type": "total", "stat": "value", "value": float(n),
                                    "unit": "count" if metric == "backtest_exceptions" else "days",
                                    "period_end": filing_end, "label": m.group(0), "source": f"{source}: {p[:160]}"})
                    break
        if re.search(r"\bVaR\b|value[- ]at[- ]risk", p, re.I):
            c = _CONFIDENCE.search(p)
            if c:
                out.append({"metric": "var_confidence", "risk_type": "total", "stat": "value", "value": float(c.group(1)),
                            "unit": "pct", "period_end": filing_end, "label": c.group(0), "source": f"{source}: {p[:160]}"})
            h = _HORIZON.search(p)
            if h:
                out.append({"metric": "var_horizon_days", "risk_type": "total", "stat": "value",
                            "value": 1.0 if h.group(1).lower() in ("one", "1") else 10.0, "unit": "days",
                            "period_end": filing_end, "label": h.group(0), "source": f"{source}: {p[:160]}"})
    return out


def extract_filing(sections: dict[str, list[str]], filing_end, accession_no: str, form: str, ticker: str) -> list[dict]:
    """Every market-risk number in one filing. Tables are recognised by their content (VaR, or a
    rate-shock sensitivity), so they're read from every section: some banks' parsed sections don't
    line up with the Items (Citi's tables sit in risk_factors_tables). Standard sentences are read
    from the sections where market-risk text lives."""
    filing_end = pd.Timestamp(filing_end)
    rows = []
    for name, paras in sections.items():
        if name.endswith("_tables"):
            for para in paras:
                rows += extract_tables(para, filing_end, name)
        elif name in TEXT_SECTIONS:
            rows += extract_text(paras, filing_end, name)
    seen, out = set(), []
    for r in rows:                                  # the same figure can appear in two sections
        key = (r["metric"], r["risk_type"], r["stat"], r["period_end"], r.get("basis", ""), round(r["value"], 6))
        if key not in seen:
            seen.add(key)
            out.append({"ticker": ticker, "accession_no": accession_no, "form": form, "filing_end": filing_end, **r})
    return out


def series(rows: pd.DataFrame) -> pd.DataFrame:
    """One value per (metric, risk type, stat, period): from the filing whose own period it is when
    available (its current column), else the earliest filing that reported it."""
    if rows.empty:
        return rows
    df = rows.copy()
    df["own"] = df["period_end"] == df["filing_end"]
    df = df.sort_values(["own", "filing_end"], ascending=[False, True])
    df["basis"] = df.get("basis", "").fillna("") if "basis" in df else ""
    return df.drop_duplicates(["metric", "risk_type", "stat", "basis", "period_end"]).sort_values("period_end")


def flag_changes(s: pd.DataFrame) -> list[dict]:
    """Change rules on a company's series (from `series`)."""
    flags = []

    def pairs(metric, risk_type=None, stat=None):
        d = s[s["metric"] == metric]
        if risk_type is not None:
            d = d[d["risk_type"] == risk_type]
        if stat is not None:
            d = d[d["stat"] == stat]
        for key, g in d.groupby(["risk_type", "stat", "basis"]):
            g = g.sort_values("period_end")
            for (_, a), (_, b) in zip(g.iterrows(), g.iloc[1:].iterrows()):
                yield key, a, b

    # Total VaR: the average if the bank gives one, else period-end, else the single value a table
    # with no statistic headings gives (BAC). Each confidence level and portfolio is compared only
    # with itself.
    for stat in ("avg", "end", "value"):
        found = False
        for (rt, st, bs), a, b in pairs("var", "total", stat):
            if a["value"] > 0 and b["value"] / a["value"] - 1 > 0.20:
                flags.append(_flag(b, "total_var_up", f"total VaR{_b(bs)} ({st}) rose {b['value'] / a['value'] - 1:.0%}, "
                                   f"from ${a['value']:,.0f}m to ${b['value']:,.0f}m", a))
            found = found or len(s[(s["metric"] == "var") & (s["risk_type"] == "total") & (s["stat"] == stat)]) > 0
        if found:
            break
    for st_name in ("avg", "value"):
        for (rt, st, bs), a, b in pairs("var", stat=st_name):
            if rt not in ("total", "diversification", "other") and a["value"] > 0 and b["value"] / a["value"] - 1 > 0.50:
                flags.append(_flag(b, "risk_type_var_up", f"{rt.replace('_', ' ')} VaR{_b(bs)} ({st}) rose "
                                   f"{b['value'] / a['value'] - 1:.0%}, from ${a['value']:,.0f}m to ${b['value']:,.0f}m", a))
    for _, a, b in pairs("backtest_exceptions"):
        if b["value"] > a["value"]:
            flags.append(_flag(b, "backtest_exceptions_up", f"backtesting exceptions rose from {a['value']:.0f} to {b['value']:.0f}", a))
    for _, r in s[s["metric"] == "backtest_exceptions"].iterrows():
        if r["value"] >= 5:
            flags.append(_flag(r, "backtest_yellow_zone", f"{r['value']:.0f} backtesting exceptions: at or above 5, the "
                               "Basel yellow zone for a 99% one-day VaR over 250 days", None))
    for metric in ("nii_sensitivity", "eve_sensitivity"):
        for (shock, _, _), a, b in pairs(metric):
            if a["unit"] == b["unit"] and a["value"] * b["value"] < 0:
                flags.append(_flag(b, "sensitivity_sign_change", f"{metric.replace('_', ' ')} to {shock} changed sign, "
                                   f"from {a['value']:+,.0f} to {b['value']:+,.0f} ({b['unit']})", a))
    for metric, what in (("var_confidence", "confidence level"), ("var_horizon_days", "holding period")):
        for _, a, b in pairs(metric):
            if a["value"] != b["value"]:
                flags.append(_flag(b, "methodology_change", f"VaR {what} changed from {a['value']:g} to {b['value']:g}: "
                                   "VaR is not comparable with earlier periods", a))
    return flags


def _b(basis: str) -> str:
    return f" [{basis}]" if basis else ""


def _flag(row, flag: str, message: str, prior) -> dict:
    return {"ticker": row["ticker"], "period_end": row["period_end"], "flag": flag, "message": message,
            "source": row["source"], "prior_source": prior["source"] if prior is not None else ""}
