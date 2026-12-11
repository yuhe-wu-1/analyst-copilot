"""Turn a 10-K / 10-Q HTML document into clean paragraphs grouped by section.

Main path, for the standard layout (sections under "Item 7. Management's Discussion..."):
  1. Inline-XBRL noise: hidden <ix:header> blocks and display:none elements are removed.
  2. Tables: numeric tables are dropped (numbers come from XBRL, where they are exact).
     Text tables are kept, because many filers put section headings inside layout tables.
  3. Table of contents: every heading appears twice (TOC + body). For each section we keep
     the occurrence followed by the most text, which is the body, not the TOC line.

Fallbacks, only for a section too small to be real (see FALLBACK_BELOW), each found on a real
company: titles instead of Item headings (Intel), repeated running headers (JPM, Chevron, IBM),
a table of contents leading to a section with no heading (JPM's 10-Q, GE), Item 15 for the
statements (NVIDIA), run-in headings ("RISK FACTORS. The ..." at GE), the annual report exhibit
(IBM, Progressive), and an Item heading with the wrong number (Realty Income). Anything
suspicious is returned in `warnings` rather than silently dropped.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import warnings

from bs4 import BeautifulSoup, NavigableString, XMLParsedAsHTMLWarning

# Inline-XBRL filings start with an XML declaration; the HTML parser handles them fine.
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

BREAK = "\x00"
BLOCK_TAGS = ["p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "center"]

# Every item heading in each form: (item number, title regex, canonical name or None).
# All of them act as section boundaries; only those with a canonical name are kept.
TEN_K_ITEMS = [
    ("1", r"business", "business"),
    ("1A", r"risk\s+factors", "risk_factors"),
    ("1B", r"unresolved\s+staff", None),
    ("1C", r"cybersecurity", None),
    ("2", r"(?:description\s+of\s+)?propert", None),
    ("3", r"legal\s+proceedings", "legal"),
    ("4", r"(?:mine\s+safety|submission\s+of\s+matters|\(?removed|\[?reserved)", None),
    ("5", r"market\s+for", None),
    ("6", r"(?:\[?reserved|selected\s+(?:consolidated\s+)?financial)", None),
    ("7", r"management", "mdna"),
    ("7A", r"quantitative\s+and\s+qualitative", "market_risk"),
    ("8", r"financial\s+statements", "financial_statements"),
    ("9", r"changes\s+in\s+and\s+disagreements", None),
    ("9A", r"controls\s+and\s+procedures", "controls"),
    ("9B", r"other\s+information", None),
    ("9C", r"disclosure\s+regarding\s+foreign", None),
    ("10", r"directors", None),
    ("11", r"executive\s+compensation", None),
    ("12", r"security\s+ownership", None),
    ("13", r"certain\s+relationships", None),
    ("14", r"principal\s+account", None),
    ("15", r"exhibit", None),
    ("16", r"form\s+10-?k\s+summary", None),
]
TEN_Q_ITEMS = [
    ("1", r"financial\s+statements", "financial_statements"),
    ("2", r"management", "mdna"),
    ("3", r"quantitative\s+and\s+qualitative", "market_risk"),
    ("4", r"controls\s+and\s+procedures", "controls"),
    ("1", r"legal\s+proceedings", "legal"),
    ("1A", r"risk\s+factors", "risk_factors"),
    ("2", r"unregistered\s+sales", None),
    ("3", r"defaults\s+upon", None),
    ("4", r"(?:mine\s+safety|submission\s+of\s+matters|\(?removed|\[?reserved)", None),
    ("5", r"other\s+information", None),
    ("6", r"exhibits", None),
]
EXPECTED = {"10-K": ["risk_factors", "mdna"], "10-Q": ["mdna"]}
# Rough floors for a normal filer. Below these, the section was probably cut short.
# Small companies can legitimately fall under them; a warning means "look", not "wrong".
MIN_CHARS = {("10-K", "risk_factors"): 15_000, ("10-K", "mdna"): 10_000, ("10-Q", "mdna"): 5_000}

ITEM_RE = re.compile(r"^item\s*(\d{1,2}[a-c]?)\s*[\.\:\-\u2013\u2014]?\s*(.*)$", re.I)
NOISE_RE = re.compile(
    r"^(?:page\s*)?\d{1,3}$|^table\s+of\s+contents$|^index$|^\(?[ivxlc]{1,6}\)?$|^-\s*\d+\s*-$"
    r"|^part\s+[ivx]+(?:\s*,\s*[ivx]+)*\.?$"                # "PART I", "PART II, III"
    r"|^part\s+[ivx]+\.?\s+item\s*\d{1,2}[a-c]?\.?$",        # running page header "PART I Item 1A"
    re.I,
)
# Page headers with no title: "Item 7", and multi-item ones like "Item 1B, 1C" or "Item 9B, 9C, 10, 11".
BARE_ITEM_RE = re.compile(r"^items?\s*\d{1,2}[a-c]?(?:\s*(?:,|and|&)\s*\d{1,2}[a-c]?)*\s*\.?$", re.I)


@dataclass
class ParsedFiling:
    form: str
    sections: dict[str, list[str]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def text(self, section: str) -> str:
        return "\n\n".join(self.sections.get(section, []))


# ---- Number tables, kept as readable rows ---------------------------------------------------------
# Number tables used to be deleted: flattened, "Revenue $ 412 $ 349" loses its columns and units,
# crowds prose out of search, and makes every table "change" every quarter. But segment tables,
# operating statistics and press-release income statements aren't in XBRL company facts, so
# deleting them lost those numbers entirely. Now each is written out row by row with its column
# headings and units ("Intelligent Cloud revenue: 2025 $26,750 million; 2024 $24,108 million.")
# and stored in its own "<section>_tables" section, which change detection skips.
TABLE_MARK = "\u2063TABLE\u2063"
TABLE_SUFFIX = "_tables"
TABLE_PART_CHARS = 1500
_NUM_CELL = re.compile(r"^\(?[-–—]?\$?\s?\(?\d[\d,]*(\.\d+)?\)?\s?%?\)?$|^[-–—]+$")
_YEARISH = re.compile(r"^(19|20)\d{2}$")
_PERIOD_HEADING = re.compile(r"ended|months|weeks|quarter|fiscal|year|\b(19|20)\d{2}\b", re.I)
_ENDS_GROUP = re.compile(r"^total|margin|income|expense|cash|ratio|per share|earnings|tax", re.I)
_SCALE = re.compile(r"\bin\s+(thousands|millions|billions)\b", re.I)
_NOT_MONEY = re.compile(r"per\s+share|percent|%|margin|ratio|days|employees|headcount|stores|units|"
                        r"subscribers|customers|weeks|\bshares\b|basis points", re.I)


def _merge_cells(cells: list[str]) -> list[str]:
    """Join the bits filings spread over separate cells: "$" before a number, ")" or "%" after."""
    out: list[str] = []
    pending = ""
    for c in (x.strip() for x in cells):
        if not c:
            continue
        if c in ("$", "€", "£"):
            pending = c
            continue
        if out and c in (")", "%", ")%", "%)", "pts", "pp", "bps"):
            out[-1] += c if c in (")", "%", ")%", "%)") else " " + c
            continue
        out.append(pending + c)
        pending = ""
    return out


def _is_value(cell: str) -> bool:
    return bool(_NUM_CELL.match(cell.replace(" ", ""))) and not _YEARISH.match(cell)


def _fmt_value(cell: str, scale: str | None, money_row: bool) -> str:
    c = cell.replace(" ", "")
    if re.fullmatch(r"[-–—]+", c):
        return "nil"
    neg = c.startswith("(") and c.rstrip("%").endswith(")")
    core = c.strip("()").lstrip("$")
    pct = core.endswith("%")
    core = core.rstrip("%").strip("()")
    sign = "-" if neg or core.startswith(("-", "–", "—")) else ""
    core = core.lstrip("-–—")
    if pct:
        return f"{sign}{core}%"
    if money_row and scale:
        return f"{sign}${core} {scale[:-1] if scale.endswith('s') else scale}"
    return f"{sign}{'$' if '$' in c else ''}{core}"


def serialize_table(table, title: str = "") -> str | None:
    """A number table as readable rows, each value with its column heading and unit, or None if it
    has no data rows. Headings spanning several columns are spread over them ("Three Months
    Ended" over "2025" and "2024")."""
    rows = []
    for tr in table.find_all("tr"):
        cells = _merge_cells([td.get_text(" ", strip=True) for td in tr.find_all(["td", "th"])])
        if cells:
            rows.append(cells)
    if not rows:
        return None
    header_rows, data, group = [], [], ""
    for cells in rows:
        values = [c for c in cells[1:] if _is_value(c)]
        label = cells[0] if not _is_value(cells[0]) else ""
        if not values and len(cells) == 1 and not _PERIOD_HEADING.search(cells[0]):
            group = cells[0]                               # a sub-heading such as "Revenue:"
        elif not values and not data:
            header_rows.append(cells)                      # headings above the first data row
        elif values:
            if _ENDS_GROUP.search(label):
                group = ""                                 # "Operating margin" isn't revenue
            data.append((group, label, values))
            if label.lower().startswith("total"):
                group = ""                                 # "Total revenue" closes the group
    if not data:
        return None
    width = max(set(len(v) for _, _, v in data), key=[len(v) for _, _, v in data].count)
    cols = [""] * width
    for h in header_rows:
        hs = [x for x in h if x.strip()]
        if not hs:
            continue
        if len(hs) == width + 1:                           # a label-column heading first
            hs = hs[1:]
        if len(hs) == width or (len(hs) < width and width % len(hs) == 0):
            k = width // len(hs)
            for i in range(width):
                cols[i] = (cols[i] + " " + hs[i // k]).strip()
    scale_m = _SCALE.search(table.get_text(" ") + " " + title)
    scale = scale_m.group(1).lower() if scale_m else None
    lines = []
    for grp, label, values in data:
        name = " ".join(x for x in (grp.rstrip(":"), label) if x).strip() or "values"
        money = not _NOT_MONEY.search(name)
        # A row with values only in some columns (e.g. a VaR diversification row with averages but
        # blank min/max): if its values match the "average" columns, they're those.
        avg_cols = [i for i, c in enumerate(cols) if re.search(r"\bavg\b|average", c, re.I)]
        heads = (cols if len(values) == width else
                 [cols[i] for i in avg_cols] if avg_cols and len(values) == len(avg_cols) else [""] * len(values))
        parts = []
        for i, v in enumerate(values):
            head = heads[i] if i < len(heads) else ""
            parts.append(f"{head} {_fmt_value(v, scale, money)}".strip())
        lines.append(f"{name}: {'; '.join(parts)}.")
    head = f"Table{': ' + title if title else ''}{f' (in {scale})' if scale else ''}:"
    out, cur = [], head
    for ln in lines:                                       # long tables split into parts
        if len(cur) + len(ln) > TABLE_PART_CHARS and cur != head:
            out.append(cur)
            cur = f"{head.rstrip(':')} (continued):"
        cur += " " + ln
    out.append(cur)
    return "\n".join(out)


def _is_numeric_table(table) -> bool:
    text = table.get_text(" ", strip=True)
    if not text:
        return True
    digits = sum(c.isdigit() for c in text)
    letters = sum(c.isalpha() for c in text)
    # Financial tables run ~25%+ digits; prose with figures runs ~5%.
    return digits > 0.12 * (digits + letters)


def html_to_lines(html: bytes | str, tables: list[str] | None = None) -> list[str]:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "head", "title", "meta"]):
        tag.decompose()
    for tag in soup.find_all("ix:header"):
        tag.decompose()
    for tag in soup.find_all(style=re.compile(r"display\s*:\s*none", re.I)):
        tag.decompose()

    # Innermost tables first, so an outer layout table is judged on already-flattened content.
    for table in reversed(soup.find_all("table")):
        if table.parent is None:  # already removed with an ancestor
            continue
        if _is_numeric_table(table):
            text = serialize_table(table) if tables is not None else None
            if text:
                # Kept out of the line stream as a placeholder, so headings, section sizes,
                # fallbacks and paragraph merging see exactly what they saw when tables were
                # deleted. parse_filing attaches the table to its section afterwards.
                tables.append(text)
                table.replace_with(f"{BREAK}{TABLE_MARK}{len(tables) - 1}{BREAK}")
            else:
                table.decompose()
        else:
            rows = [" ".join(td.get_text(" ", strip=True) for td in tr.find_all(["td", "th"]))
                    for tr in table.find_all("tr")]
            table.replace_with(NavigableString(BREAK + BREAK.join(r for r in rows if r) + BREAK))

    # Source HTML wraps lines mid-sentence, so raw newlines mean nothing. Only block elements
    # and <br> end a paragraph; mark those with a sentinel and treat all other whitespace as spaces.
    for br in soup.find_all("br"):
        br.replace_with(BREAK)
    for tag in soup.find_all(BLOCK_TAGS):
        tag.append(BREAK)

    raw = soup.get_text().replace("\xa0", " ").replace("\u200b", "")
    lines = []
    for ln in raw.split(BREAK):
        ln = re.sub(r"\s+", " ", ln).strip()
        if ln and not NOISE_RE.match(ln):
            lines.append(ln)
    return lines


# What follows the title in a sentence that only mentions an item: JPM's 2018-2021 10-Qs break the
# forward-looking statements paragraph so that a line reads "Item 1A: Risk Factors in JPMorgan
# Chase's 2017 Annual Report on Form 10-K ...". Taken as a heading, it ran to the end of Part I and
# swallowed the financial statements; the real Part II Item 1A is two sentences.
# Only a mention of another document counts: words like "of" follow real titles too
# ("Unregistered Sales of Equity Securities").
_CROSS_REF_RE = re.compile(r"form\s+10-?[kq]\b|annual\s+report|quarterly\s+report", re.I)


def _is_cross_reference(title: str, title_re: str) -> bool:
    m = re.match(title_re, title, re.I)
    return bool(m and _CROSS_REF_RE.search(title[m.end():]))


def _find_headings(lines: list[str], items) -> tuple[list[int], dict[str, list[int]]]:
    """Return (section boundary line indexes, {canonical: [candidate line indexes]}).

    Only a RECOGNISED heading counts: "Item 7. Management's Discussion..." or "Item 7." followed by
    a line starting with that item's title. Bare "Item 7" lines are page headers and are ignored,
    wherever they fall (every page, or just above the real heading - Microsoft does both).
    A recognised heading with the same item and title as the previous one is a repeated page
    header and continues the section rather than starting a new one.
    """
    boundaries, candidates = [], {c: [] for _, _, c in items if c}
    prev = None
    for i, line in enumerate(lines):
        if len(line) > 200:
            continue
        m = ITEM_RE.match(line)
        if not m:
            continue
        num = m.group(1).upper()
        title = m.group(2) or (lines[i + 1] if i + 1 < len(lines) else "")
        match = next(((n, t, c) for n, t, c in items if n == num and re.match(t, title, re.I)), None)
        if match is None and m.group(2):
            # The wrong number for this form, but a title that names a kept section: Realty Income's
            # 2025 10-Qs head their MD&A "Item 7: Management's Discussion and Analysis" (the 10-K
            # number; a 10-Q's is Item 2), so the MD&A ran on inside the financial statements.
            by_title = [(n, t, c) for n, t, c in items if c and re.match(t, title, re.I)
                        and re.search(r"discussion|risk\s+factors|financial\s+statements|legal|controls|quantitative", title, re.I)]
            match = by_title[0] if len(by_title) == 1 else None
        if match is None:
            continue                      # bare or unrecognised "Item N": not a boundary
        if m.group(2) and _is_cross_reference(title, match[1]):
            continue                      # "Item 1A: Risk Factors in ... Form 10-K": a reference, not a heading
        key = (match[0], match[1])
        if key == prev:
            continue                      # repeated page header with title: same section continues
        prev = key
        boundaries.append(i)
        if match[2]:
            candidates[match[2]].append(i)
    return boundaries, candidates


def _is_page_header(line: str, title_re: str) -> bool:
    if BARE_ITEM_RE.match(line):
        return True
    m = ITEM_RE.match(line)
    return bool(m and len(line) < 200 and m.group(2) and re.match(title_re, m.group(2), re.I))


_TERMINAL_RE = re.compile(r"[.!?:;\"\u201d\u2019)\]]\s*$")


def _continues(prev: str, nxt: str) -> bool:
    """True if `nxt` is the second half of a paragraph that a page break split from `prev`."""
    if nxt[:1].islower():                              # "manner inconsistent with ..." 
        return True
    # A sentence cut off mid-way ends without closing punctuation, e.g. "...filed with the Securities
    # and Exchange" followed by "Commission on January 19, 2024 ...". Headings also lack a full stop,
    # so require a sentence-like line: 8+ words and not ALL CAPS.
    if _TERMINAL_RE.search(prev) or prev.isupper():
        return False
    return len(prev.split()) >= 8


# A running page header at the start of a paragraph: "Apple Inc. | 2025 Form 10-K | 12 Services ...".
# In AAPL filings 12% of paragraphs started with one, so every page renumbering looked like an edit.
PAGE_HEADER_PREFIX_RE = re.compile(
    r"^[A-Z][\w.,&' -]{1,60}?\s*\|\s*(?:Q[1-4]\s+)?(?:19|20)\d\d\s+Form\s+10-[KQ]\s*\|\s*\d{1,3}(?=\s|$)\s*")


def strip_page_headers(paras: list[str]) -> list[str]:
    """Remove a page header glued to the start of a paragraph. A paragraph that is ONLY a header is
    kept as it is: dropping it would shift the position of every later paragraph, and change IDs
    are built from positions, so stored AI labels and blind scores would stop matching. A
    header-only paragraph is harmless: when just its page number changes, the diff ignores it."""
    out = []
    for p in paras:
        rest = PAGE_HEADER_PREFIX_RE.sub("", p, count=1)
        out.append(rest if rest.strip() else p)
    return out


def merge_fragments(paras: list[str]) -> list[str]:
    """Re-join paragraphs split across page breaks. Pagination shifts every year, so unmerged
    halves would not line up between filings and would show up as fake additions."""
    out: list[str] = []
    for p in paras:
        if out and _continues(out[-1], p):
            out[-1] = out[-1] + " " + p
        else:
            out.append(p)
    return out


def _span(start: int, boundaries: list[int], n_lines: int) -> tuple[int, int]:
    later = [b for b in boundaries if b > start]
    return start, (later[0] if later else n_lines)


# ---- Fallback for filings whose "Item N" headings point elsewhere ---------------------------------
# Some companies organise the body under their own headings and use the Item headings only as a
# cross-reference index (Intel: "Item 1A. Risk Factors Pages 37-51" at the very end), or put the
# real section in an annual report later in the same document (JPM: Item 7 says the MD&A is on
# pages 50-164), or under another item (NVIDIA: Item 8 refers to the statements in Item 15).
# Item-based parsing then captures a few hundred characters. For a section that small, look for its
# title as a heading instead. Filings that parse normally are unaffected: this only runs below
# these sizes, so nothing that parses correctly today can change.
FALLBACK_BELOW = {
    "10-K": {"mdna": 10_000, "risk_factors": 15_000, "financial_statements": 20_000, "market_risk": 1_000},
    "10-Q": {"mdna": 5_000, "financial_statements": 10_000},
}
# Section titles as stand-alone heading lines. None = a boundary only (ends a section, isn't kept).
SECTION_TITLES = [
    # No optional "MD&A" prefix: "MD&A Management's Discussion and Analysis" is a glossary entry
    # in Intel's filings (abbreviation, then meaning), not a heading.
    ("mdna", r"management[\u2019']s\s+discussion\s+and\s+analysis"
             r"(?:\s+of\s+financial\s+condition\s+and\s+results\s+of\s+operations)?(?:\s*\((?:md&a|mda)\))?"
             r"|management\s+discussion"),                           # GE adds "(MD&A)"; IBM's annual report
    ("risk_factors", r"risk\s+factors(?:\s+and\s+other\s+key\s+information)?"),     # Intel's own heading
    ("market_risk", r"quantitative\s+and\s+qualitative\s+disclosures?\s+about\s+market\s+risks?"),
    ("financial_statements", r"(?:consolidated\s+)?financial\s+statements(?:\s+and\s+supplement(?:al|ary)\s+(?:details|data))?"
                             r"|report\s+of\s+independent\s+registered\s+public\s+accounting\s+firm"
                             r"|consolidated\s+statements?\s+of\s+(?:income|operations|earnings)(?:\s*\(unaudited\))?"
                             r"|consolidated\s+income\s+statements?"),
    ("legal", r"legal\s+proceedings"),
    ("controls", r"controls\s+and\s+procedures"
                 r"|management[\u2019']s\s+report\s+on\s+internal\s+control\s+over\s+financial\s+reporting"),
    (None, r"cybersecurity|properties|unresolved\s+staff\s+comments|signatures|forward[- ]looking\s+statements"
           r"|glossary(?:\s+of\s+terms(?:\s+and\s+acronyms)?)?|exhibits?(?:\s+and\s+financial\s+statement\s+schedules)?"),
]
_TITLE_RES = [(name, re.compile(rf"(?:{rx})\s*[:.]?", re.I)) for name, rx in SECTION_TITLES]
RUNNING_HEADER_MIN = 4          # a title on this many pages is a running header
# A title followed by a page number: a table-of-contents entry or a running page header
# ("Risk Factors 37", "Financial Statements Notes to Consolidated Financial Statements 72").
_TITLED_PAGE_RE = re.compile(r"^(?:md&a\s+)?(?:management|risk\s+factors|financial\s+statements|notes\s+to|consolidated|"
                             r"quantitative|legal|controls)\b.{0,80}\s\d{1,3}(?:\s*[-\u2013]\s*\d{1,3})?$", re.I)


# A navigation link glued to a running page header: Chevron prints "Management's Discussion and
# Analysis ... Operations Financial Table of Contents" at the top of every page.
_NAV_SUFFIX_RE = re.compile(r"\s+(?:financial\s+)?(?:table\s+of\s+contents|index|back\s+to\s+(?:top|contents)"
                            r"|return\s+to\s+(?:top|contents))\s*$", re.I)
# A run-in heading: an upper-case title, a full stop, then the paragraph ("RISK FACTORS. The
# following discussion ..." in GE's filings).
_RUN_IN_RE = re.compile(r"^([^.a-z]{4,140}?)\.\s+(?=\S)")


def _match_title(text: str) -> tuple[bool, str | None]:
    text = _NAV_SUFFIX_RE.sub("", text.strip().strip("\u201c\u201d\""))
    for name, rx in _TITLE_RES:
        if rx.fullmatch(text):
            return True, name
    return False, None


def _title_of(line: str) -> tuple[bool, str | None]:
    """(is a section-title heading, its section name or None for boundary-only titles)."""
    if len(line) <= 160:
        ok, name = _match_title(line)
        if ok:
            return ok, name
    m = _RUN_IN_RE.match(line)
    if m and any(c.isalpha() for c in m.group(1)):
        return _match_title(m.group(1))
    return False, None


def _run_in_rest(line: str) -> str:
    """The paragraph text after a run-in heading, '' for a stand-alone heading."""
    if len(line) <= 160 and _match_title(line)[0]:
        return ""
    m = _RUN_IN_RE.match(line)
    return line[m.end():] if m else ""


_PREFIX_RES = [(name, re.compile(rf"(?:{rx})(?=\s|$)", re.I)) for name, rx in SECTION_TITLES if name]


def _running_header_names(lines: list[str]) -> dict[int, str]:
    """Running headers that START with a section title and then add other text: IBM prints
    "Management Discussion International Business Machines Corporation and Subsidiary Companies",
    with the page number in front on even pages. Counted as headings only when the same header
    repeats on several pages, so an ordinary sentence starting "Risk factors ..." isn't one."""
    norm = [re.sub(r"^\d{1,3}\s+", "", ln).strip() if len(ln) < 160 else "" for ln in lines]
    counts: dict[str, int] = {}
    for t in norm:
        if t:
            counts[t] = counts.get(t, 0) + 1
    out = {}
    for i, t in enumerate(norm):
        if t and counts[t] >= RUNNING_HEADER_MIN and not _title_of(lines[i])[0]:
            name = next((n for n, rx in _PREFIX_RES if rx.match(t)), None)
            if name:
                out[i] = name
    return out


def _heading_positions(lines: list[str], item_boundaries=()) -> list[tuple[int, str | None]]:
    heads = [(i, name) for i, line in enumerate(lines) for ok, name in [_title_of(line)] if ok]
    heads += list(_running_header_names(lines).items())
    return sorted(heads + [(i, "__item__") for i in item_boundaries])


def _clean_body(lines: list[str]) -> list[str]:
    headers = set(_running_header_names(lines))
    lines = [ln for i, ln in enumerate(lines) if i not in headers]
    body = [ln for ln in lines
            if not (_title_of(ln)[0] and not _run_in_rest(ln)) and not _TITLED_PAGE_RE.match(ln) and not NOISE_RE.match(ln)]
    # Drop table-of-contents blocks: 3+ consecutive short lines ending in a page number
    # (JPM's MD&A opens with its own contents list: "Introduction 46", "Executive Overview 47", ...).
    toc = [len(ln) < 100 and bool(_TOC_ENTRY_RE.match(ln)) for ln in body]
    keep, i = [True] * len(body), 0
    while i < len(body):
        j = i
        while j < len(body) and toc[j]:
            j += 1
        if j - i >= 3:
            keep[i:j] = [False] * (j - i)
        i = max(j, i + 1)
    body = [ln for ln, k in zip(body, keep) if k]
    return strip_page_headers(merge_fragments(body))


_TOC_ENTRY_RE = re.compile(r"^(.{3,100}?)\s+\d{1,3}(?:\s*[-\u2013]\s*\d{1,3})?$")


def _norm_title(text: str) -> str:
    return re.sub(r"[^a-z&]+", " ", re.sub(r"\(unaudited\)", "", text.lower())).strip()


def _toc_guided(lines: list[str], item_line: int, heads) -> list[str]:
    """JPM's 10-Q has no MD&A heading in its body: the table of contents lists "Item 2. MD&A"
    followed by its subsections with page numbers ("Consolidated Financial Highlights 3", ...), and
    the body starts directly with the first of them. Find that subsection in the body; the
    section runs from there to the next section heading."""
    subs, toc_end = [], item_line + 1
    for j in range(item_line + 1, min(len(lines), item_line + 40)):
        if ITEM_RE.match(lines[j]):
            break
        m = _TOC_ENTRY_RE.match(lines[j])
        if m:
            subs.append(_norm_title(m.group(1)))
            toc_end = j + 1                    # search the body from just after the last entry
    if len(subs) < 2:
        return []
    # The table of contents continues with later items' entries; skip past them too.
    while toc_end < len(lines) and (ITEM_RE.match(lines[toc_end]) or _TOC_ENTRY_RE.match(lines[toc_end])
                                    or lines[toc_end].lower().startswith("part ")):
        toc_end += 1
    start = next((j for j in range(toc_end, len(lines)) if len(lines[j]) < 150 and _norm_title(lines[j]) == subs[0]), None)
    if start is None:
        return []
    end = next((i for i, name in heads if i > start), len(lines))
    return _clean_body(lines[start:end])


RUN_GAP_FACTOR, RUN_GAP_MIN = 10, 150


def _main_run(where: list[int]) -> list[int]:
    """The longest stretch of a running header's occurrences, split where the gap is far larger
    than between pages. JPM's 2019 10-K prints "Management's discussion and analysis" on 49 MD&A
    pages and once more 1,200 lines later, after the notes; spanning to that last one made the
    MD&A swallow the financial statements."""
    if len(where) < 3:
        return where
    gaps = sorted(b - a for a, b in zip(where, where[1:]))
    limit = max(RUN_GAP_FACTOR * gaps[len(gaps) // 2], RUN_GAP_MIN)
    runs, cur = [], [where[0]]
    for a, b in zip(where, where[1:]):
        if b - a > limit:
            runs.append(cur)
            cur = []
        cur.append(b)
    runs.append(cur)
    return max(runs, key=len)


def _title_sections(lines: list[str], item_boundaries: list[int] = ()) -> dict[str, list[str]]:
    """Each section's largest span between headings: section titles, and any real "Item N" heading
    (a section ends at whichever comes first). Repeated titles of the same section are running
    page headers (JPM prints "Management's discussion and analysis" on all 41 MD&A pages): they
    continue the section instead of starting a new one, and are dropped from the text."""
    heads = _heading_positions(lines, item_boundaries)
    runs, cur = [], None                       # (section, start, end)
    for i, name in heads:
        if cur and cur[0] == name and name != "__item__":
            continue
        if cur:
            runs.append((cur[0], cur[1], i))
        cur = (name, i)
    if cur:
        runs.append((cur[0], cur[1], len(lines)))
    out: dict[str, list[str]] = {}
    # A title printed on many pages is a running header: the section runs from its first to its
    # last occurrence, and other titles in between are subsections. (Chevron's MD&A has its own
    # "Consolidated Statement of Income" subsection, which otherwise split it in two.)
    counts: dict = {}
    for i, name in heads:
        counts[name] = counts.get(name, 0) + 1
    for name, n in counts.items():
        if name in (None, "__item__") or n < RUNNING_HEADER_MIN:
            continue
        where = _main_run([i for i, nm in heads if nm == name])
        if len(where) < RUNNING_HEADER_MIN:
            continue
        after_last = next((i for i, nm in heads if i > where[-1] and nm != name), len(lines))
        rest = _run_in_rest(lines[where[0]])
        runs.append((name, where[0], after_last, rest))
    runs = [r if len(r) == 4 else (*r, None) for r in runs]
    for name, start, end, rest in runs:
        if name is None or name == "__item__":
            continue
        rest = _run_in_rest(lines[start]) if rest is None else rest
        body = _clean_body(([rest] if rest else []) + lines[start + 1:end])
        if sum(map(len, body)) > sum(map(len, out.get(name, []))):
            out[name] = body
    return out


def _item_body(lines, start, boundaries, title_re) -> list[str]:
    s, e = _span(start, boundaries, len(lines))
    body = strip_page_headers(merge_fragments([ln for ln in lines[s + 1:e] if not _is_page_header(ln, title_re)]))
    if body and re.match(title_re, body[0], re.I) and len(body[0]) < 120:
        body = body[1:]
    return body


def _attach_tables(result: ParsedFiling, raw: list[str], tables: list[str]) -> None:
    """Put each kept number table into "<section>_tables" for the section it appeared in. Its
    section is found from the nearest real line before it (or after it), looked up in the parsed
    sections' text; the line just before it, if short, is its title ("Segment Results")."""
    joined = {name: "\n".join(body) for name, body in result.sections.items()}
    for i, ln in enumerate(raw):
        if not ln.startswith(TABLE_MARK):
            continue
        text = tables[int(ln[len(TABLE_MARK):])]
        before = [x for x in reversed(raw[:i]) if not x.startswith(TABLE_MARK)]
        after = [x for x in raw[i + 1:] if not x.startswith(TABLE_MARK)]
        title = before[0] if before and len(before[0]) <= 120 and not before[0].endswith(".") else ""
        home = None
        for probe in [x for x in before[:3] if len(x) >= 25] + [x for x in after[:3] if len(x) >= 25]:
            key = probe[:80]
            home = next((n for n, body in joined.items() if key in body), None)
            if home:
                break
        if not home:
            continue                     # a table outside any kept section (e.g. Item 6)
        for part in text.split("\n"):
            if title:
                part = part.replace("Table", f"Table: {title}", 1)
            result.sections.setdefault(home + TABLE_SUFFIX, []).append(part)


def parse_press_release(html: bytes | str) -> ParsedFiling:
    """An earnings press release (8-K Exhibit 99.1): its paragraphs as one "press_release"
    section, and its tables (often the quarter's income statement, including Q4, which no 10-Q
    reports) as "press_release_tables"."""
    tables: list[str] = []
    raw = html_to_lines(html, tables)
    result = ParsedFiling(form="8-K")
    body = strip_page_headers(merge_fragments([x for x in raw if not x.startswith(TABLE_MARK)]))
    if body:
        result.sections["press_release"] = body
    for t in tables:
        result.sections.setdefault("press_release" + TABLE_SUFFIX, []).extend(t.split("\n"))
    if not result.sections:
        result.warnings.append("empty press release")
    return result


def parse_filing(html: bytes | str, form: str, keep_tables: bool = True) -> ParsedFiling:
    base_form = form.replace("/A", "")
    items = TEN_K_ITEMS if base_form == "10-K" else TEN_Q_ITEMS
    tables: list[str] = [] if keep_tables else None
    raw = html_to_lines(html, tables)
    lines = [x for x in raw if not x.startswith(TABLE_MARK)]   # parsing sees no tables at all
    result = ParsedFiling(form=form)
    if not lines:
        result.warnings.append("empty document after cleaning")
        return result

    boundaries, candidates = _find_headings(lines, items)
    for _, title_re, name in items:
        if not name:
            continue
        best = None
        for start in candidates[name]:
            s, e = _span(start, boundaries, len(lines))
            body = strip_page_headers(merge_fragments([ln for ln in lines[s + 1:e] if not _is_page_header(ln, title_re)]))
            # If the title sat on the line after "Item 1A.", don't keep it as a paragraph.
            if body and re.match(title_re, body[0], re.I) and len(body[0]) < 120:
                body = body[1:]
            size = sum(len(x) for x in body)
            if best is None or size > best[0]:
                best = (size, body)
        if best and best[1]:
            result.sections[name] = best[1]

    # Fallback for sections too small to be real (see FALLBACK_BELOW).
    floors = FALLBACK_BELOW.get(base_form, {})
    small = [n for n, floor in floors.items() if sum(map(len, result.sections.get(n, []))) < floor]
    if small:
        alternatives: dict[str, list[list[str]]] = {n: [] for n in small}
        titled = _title_sections(lines, boundaries)
        heads = _heading_positions(lines, boundaries)
        for n in small:
            if n in titled:
                alternatives[n].append(titled[n])
            for c in candidates.get(n, []):
                alternatives[n].append(_toc_guided(lines, c, heads))
        if "financial_statements" in small and base_form == "10-K":
            # NVIDIA: "Item 8 ... see Item 15", where the statements actually are.
            for i, line in enumerate(lines):
                m = ITEM_RE.match(line) if len(line) <= 200 else None
                if m and m.group(1).upper() == "15" and re.match(r"exhibit", m.group(2) or "", re.I):
                    # Stop at another section's heading: JPM's Item 15 is the last item before its
                    # whole annual report (MD&A, statements, glossary), which isn't "under" it.
                    stop = next((h for h, nm in heads if h > i and nm in ("mdna", "risk_factors", "business")),
                                len(lines))
                    alternatives["financial_statements"].append(
                        _item_body(lines, i, [b for b in boundaries if b < stop] + [stop], r"exhibit"))
        for n, options in alternatives.items():
            best_alt = max(options, key=lambda b: sum(map(len, b)), default=[])
            if sum(map(len, best_alt)) > sum(map(len, result.sections.get(n, []))):
                result.sections[n] = best_alt
                result.warnings.append(f"used fallback for {n}: the Item heading pointed elsewhere")

    _check_expected(result, base_form)
    if not boundaries:
        result.warnings.append("no 'Item N' headings found; filing may use a non-standard layout")
    if tables:
        _attach_tables(result, raw, tables)
    return result


def _check_expected(result: ParsedFiling, base_form: str) -> None:
    result.warnings = [w for w in result.warnings if not w.startswith(("missing section", "short section"))]
    for name in EXPECTED.get(base_form, []):
        body = result.sections.get(name)
        if not body:
            result.warnings.append(f"missing section: {name}")
            continue
        chars = sum(len(x) for x in body)
        floor = MIN_CHARS.get((base_form, name), 500)
        if chars < floor:
            result.warnings.append(
                f"short section: {name} ({len(body)} paragraphs, {chars:,} chars; expected >{floor:,})")


# ---- Annual report exhibit (EX-13) -----------------------------------------------------------------
# Some 10-Ks don't contain their MD&A or financial statements at all: IBM's says "Refer to pages
# 6 through 38 of IBM's 2025 Annual Report to Stockholders, which are incorporated herein by
# reference", and Progressive's similar. That annual report is attached to the same filing as
# Exhibit 13. When a section is too small and its text points to the annual report, take the
# section from that exhibit instead.
_POINTS_TO_ANNUAL_REPORT = re.compile(r"annual\s+report", re.I)


def sections_needing_annual_report(parsed: ParsedFiling) -> list[str]:
    floors = FALLBACK_BELOW.get(parsed.form.replace("/A", ""), {})
    return [n for n, floor in floors.items()
            if sum(map(len, parsed.sections.get(n, []))) < floor
            and _POINTS_TO_ANNUAL_REPORT.search(parsed.text(n))]


def merge_annual_report(parsed: ParsedFiling, exhibit_html: bytes | str) -> ParsedFiling:
    """Fill the sections that point to the annual report from the EX-13 document, by title."""
    titled = _title_sections(html_to_lines(exhibit_html))
    for n in sections_needing_annual_report(parsed):
        body = titled.get(n, [])
        if sum(map(len, body)) > sum(map(len, parsed.sections.get(n, []))):
            parsed.sections[n] = body
            parsed.warnings.append(f"used fallback for {n}: taken from the annual report exhibit (EX-13)")
    _check_expected(parsed, parsed.form.replace("/A", ""))
    return parsed
