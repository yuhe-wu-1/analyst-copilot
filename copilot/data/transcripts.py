"""Earnings call transcripts (PDF, HTML or plain text) -> speaker-attributed paragraphs for search.

SEC filings don't contain the call. What management says there, and especially how it answers
analysts' questions, exists only in the transcript. This module turns a transcript file into
paragraphs that can sit next to filing paragraphs in the search index, each one saying who spoke.

No AI is involved, and no number is extracted: the text is kept as evidence, cited like a filing
passage, and the verifier checks quoted numbers against it as usual.

Steps, and why:

1. Read the file. A PDF must have a text layer: a scanned PDF gives nothing usable without OCR,
   which isn't supported, so it is rejected rather than half-read. Lines repeated at the top or
   bottom of most pages (running headers, "Page 3 of 20", copyright footers) are removed.
2. Find the speakers. Transcripts mark them in a few ways: a line "Amy Hood -- Executive Vice
   President and Chief Financial Officer", a prefix "Amy Hood: ...", or a name alone on a line
   (often with a participants list at the top). A participants list, when present, is the most
   reliable source of names and of who is company and who is an analyst.
3. Split prepared remarks from Q&A, at a "Question-and-Answer Session" heading, or else where
   the operator first introduces a question.
4. Label every paragraph with its speaker: "Amy Hood (Executive Vice President and Chief Financial
   Officer): ...", "Keith Weiss (analyst, Morgan Stanley): ...". A sentence in an analyst's
   question is not a company statement, and the label lets both the reader and the writer tell.
   Operator lines are dropped (they only pass the line), after being used to identify analysts.
5. Read the call date and the quarter the transcript says it covers from its header, so the
   caller can check them against the company's fiscal calendar before anything is saved.

What can't be known for sure is reported, not guessed: a speaker whose side can't be told is
labelled by name only, the caller prints every speaker found so a misread can be spotted, and
signs of a missed speaker (a name-like line not taken as one, a long operator turn) are `doubts`
that stop the load until checked.
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

REMARKS, QA = "call_remarks", "call_qa"
MIN_CHARS_PER_PAGE = 200          # a real transcript page has thousands; a scan has ~0
MAX_PARAGRAPH = 1200              # longer speaker turns are split at sentence ends
EDGE = 5                          # lines at the top and bottom of a PDF page checked for headers/footers


class DocumentError(Exception):
    """The file can't be read reliably. Nothing is saved."""


@dataclass
class Block:
    text: str
    page: int | None = None


@dataclass
class Turn:
    name: str
    role: str = ""
    side: str = "unknown"          # company, analyst, operator, unknown
    start: int = 0                 # index of the marker block, to place it before/after Q&A
    paragraphs: list[Block] = field(default_factory=list)
    section: str = REMARKS
    firm_form: bool = False        # "NAME, Firm: ..." : an outside participant


@dataclass
class Paragraph:
    section: str
    text: str                      # speaker label + text, as stored and searched
    page: int | None
    speaker: str
    side: str


@dataclass
class Transcript:
    paragraphs: list[Paragraph]
    speakers: dict[str, tuple[str, str]]        # name -> (side, role)
    header: str                                 # text before the first speaker
    call_date: date | None
    date_candidates: list[date]
    stated_period: tuple[int, int, bool] | None # (quarter, year, said "fiscal") from the header
    stated_period_text: str
    qa_found: bool
    n_pages: int | None
    text_hash: str
    warnings: list[str]
    doubts: list[str] = field(default_factory=list)   # possible misattribution: the caller stops on these


# ---- reading files --------------------------------------------------------------------------------

def read_blocks(path: Path | str) -> tuple[list[Block], int | None, list[str]]:
    """(blocks in reading order, number of pages for a PDF, warnings)."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _pdf_blocks(path)
    if suffix in (".html", ".htm"):
        from copilot.data.sections import html_to_lines
        html, warnings = _main_content(path.read_bytes())
        lines = html_to_lines(html)
        return _assemble([(ln, None, True) for ln in lines]), None, warnings
    if suffix in (".txt", ".md", ""):
        return _text_blocks(path.read_text(encoding="utf-8", errors="replace")), None, []
    raise DocumentError(f"unsupported file type {suffix!r}: use a PDF, HTML or text file")


def _main_content(html: bytes) -> tuple[bytes | str, list[str]]:
    """A saved web page is mostly site navigation. When the page marks its main content (<main>,
    a single <article>, role="main") and that holds most of the text, read only that."""
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "lxml")
    total = len(soup.get_text(" ", strip=True))
    cands = soup.find_all("main") + soup.find_all(attrs={"role": "main"})
    arts = soup.find_all("article")
    if len(arts) == 1:
        cands.append(arts[0])
    for el in cands:
        n = len(el.get_text(" ", strip=True))
        if total and n >= 0.5 * total:
            return str(el), [] if n >= 0.98 * total else ["read the page's main content only (site menus left out)"]
    return html, []


def _text_blocks(text: str) -> list[Block]:
    raw = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blank_separated = sum(1 for ln in raw if not ln.strip()) >= 3
    lines, hard = [], True
    for ln in raw:
        s = re.sub(r"\s+", " ", ln).strip()
        if not s:
            hard = True
            continue
        # Without blank lines between paragraphs, every line is one.
        lines.append((s, None, hard or not blank_separated))
        hard = False
    return _assemble(lines)


_PAGE_NO_RE = re.compile(r"^(?:page\s*)?\d{1,3}(?:\s*(?:of|/)\s*\d{1,3})?$", re.I)


def _edge_key(text: str) -> str:
    return re.sub(r"\d+", "#", re.sub(r"\s+", " ", text.lower())).strip()


def _pdf_blocks(path: Path) -> tuple[list[Block], int, list[str]]:
    import pdfplumber
    warnings = []
    pages = []
    try:
        with pdfplumber.open(path) as pdf:
            for p in pdf.pages:
                lines = p.extract_text_lines(strip=True)
                pages.append([(ln["text"], ln["top"], ln["bottom"], ln["x0"], ln["x1"])
                              for ln in lines if ln["text"].strip()])
    except Exception as e:  # damaged or encrypted file
        raise DocumentError(f"could not open the PDF: {e}") from e
    n = len(pages)
    chars = sum(len(t) for pg in pages for t, *_ in pg)
    if n == 0 or chars / n < MIN_CHARS_PER_PAGE:
        raise DocumentError(
            f"the PDF has almost no text layer ({chars} characters on {n} pages): it is probably "
            "scanned. OCR isn't supported, because OCR errors would go into search unnoticed. "
            "Use a text version of the transcript (most are published as HTML or text).")
    empty = [i + 1 for i, pg in enumerate(pages) if sum(len(t) for t, *_ in pg) < 20]
    if empty:
        warnings.append(f"pages with no text (images?), skipped: {', '.join(map(str, empty))}")

    # Running headers and footers: the same line (digits ignored) at the top or bottom of most pages.
    edge_counts = Counter()
    for pg in pages:
        keys = {_edge_key(t) for t, *_ in pg[:EDGE] + pg[-EDGE:]}
        edge_counts.update(keys)
    # On most pages (both of two; at least 3 of more). Never a line that could name a speaker: a
    # speaker heading a page several times must not be taken for a running header.
    need = 2 if n == 2 else max(3, n / 2)
    repeated = {k for k, c in edge_counts.items() if n >= 2 and c >= need}
    protected = {_edge_key(t) for pg in pages for t, *_ in pg if _is_candidate(t.strip()) or _name_line(t)}
    repeated -= protected
    removed = 0

    # Paragraph breaks from layout: a vertical gap well above normal line spacing, or a short
    # line ending a sentence. "Normal" is a low percentile, not the median: a transcript full of
    # one-line answers has more paragraph gaps than line gaps.
    gaps, heights, widths = [], [], []
    for pg in pages:
        for (t, top, bottom, x0, x1), prev in zip(pg[1:], pg[:-1]):
            gaps.append(top - prev[2])
        heights += [b - tp for _, tp, b, _, _ in pg]
        widths += [x1 - x0 for t, _, _, x0, x1 in pg if _edge_key(t) not in repeated]

    def pct(xs, q, default):
        xs = sorted(xs)
        return xs[min(len(xs) - 1, int(len(xs) * q))] if xs else default
    gap0, h0, w0 = pct(gaps, 0.2, 2.0), pct(heights, 0.5, 10.0), pct(widths, 0.9, 500.0)

    lines = []
    for pno, pg in enumerate(pages, start=1):
        kept = []
        for i, item in enumerate(pg):
            t = item[0]
            at_edge = i < EDGE or i >= len(pg) - EDGE
            if at_edge and not SEPARATOR_RE.match(t.strip()) and (_edge_key(t) in repeated or _PAGE_NO_RE.match(t.strip())):
                removed += 1
                continue
            kept.append(item)
        for i, (t, top, bottom, x0, x1) in enumerate(kept):
            if i == 0:
                prev_text = lines[-1][0] if lines else ""
                # A paragraph running onto the next page continues; anything else starts fresh.
                hard = not lines or bool(re.search(r"[.?!\"”)]$", prev_text))
            else:
                p = kept[i - 1]
                gap = top - p[2]
                short_end = (p[4] - p[3]) < 0.75 * w0 and re.search(r"[.?!:\"”]$", p[0])
                hard = gap > gap0 + 0.5 * h0 or bool(short_end)
            lines.append((t, pno, hard))
    if removed:
        warnings.append(f"removed {removed} running header/footer lines")
    return _assemble(lines), n, warnings


# ---- speakers ---------------------------------------------------------------------------------------

_TOK = r"[A-Z][A-Za-z'’.\-]*"
_PARTICLE = r"(?:de|da|di|du|del|della|van|von|der|den|la|le|bin|al|el)"
_NAME = rf"{_TOK}(?:\s+(?:{_PARTICLE}\s+)?{_TOK}){{1,3}}"
DASH_RE = re.compile(rf"^({_NAME})\s+(?:--|—|–|-)\s+(.{{2,170}})$")
COLON_RE = re.compile(rf"^(Operator|OPERATOR|{_NAME})\s*(?:\(([^()]{{1,100}})\)|,\s*([^:,()]{{2,60}}))?\s*:\s*(.*)$", re.S)
BARE_RE = re.compile(rf"^(?:Operator|OPERATOR|{_NAME})$")

# Words that start "Name:"-like lines but are never names (headings, pleasantries, company words).
NOT_NAME = {w.lower() for w in """
    Revenue Revenues Growth Total Net Income Cloud Business Segment Segments Quarter Quarterly Fiscal
    Year Annual Results Outlook Guidance Highlights Forward Looking Statements Statement Safe Harbor
    Question Questions Answer Answers Session Company Companies Corporate Conference Call Participants
    Participant Executives Executive Analysts Analyst Earnings Presentation Prepared Remarks Operating
    Gross Margin Margins Financial Financials Overview Summary Note Notes Disclaimer Copyright Page
    Date Time Event Transcript Thank Thanks Good Hello Hi Yes No Okay Sure Great The And Our We In On
    For With Inc Inc. Corp Corp. Corporation Ltd Ltd. LLC Group Holdings Key Takeaways Contents Table
    Agenda Introduction Closing Opening Moderator Speaker Speakers Unidentified Source Sources""".split()}
EXEC_RE = re.compile(r"\b(?:chief|officer|ceo|cfo|coo|cto|president|chair(?:man|woman|person)?|director|"
                     r"head of|investor relations|treasurer|controller|founder|general counsel|"
                     r"vice president|evp|svp|vp|ir\b|secretary|managing director)", re.I)
PART_HEAD_RE = re.compile(r"^(?:(?:company|corporate|other)\s+participants?|executives?|management"
                          r"|conference\s+call\s+participants?|analysts?|call\s+participants?|participants?)\s*:?$", re.I)
ANALYST_HEADS = re.compile(r"conference|analyst|other", re.I)
SECTION_HEAD_RE = re.compile(r"^(?:management\s+discussion(?:\s+section)?|presentation|prepared\s+remarks"
                             r"|opening\s+remarks|corporate\s+speakers?)\s*:?$", re.I)
END_RE = re.compile(r"^(?:disclaimer|legal\s+disclaimer|important\s+notice|end(?:\s+of\s+transcript)?"
                    r"|\[?end\]?)\s*\.?$", re.I)
STAGE_RE = re.compile(r"^[\(\[][^()\[\]]{1,80}[\)\]]\.?$")
QA_HEAD_RE = re.compile(r"^(?:questions?[- ]and[- ]answers?|questions?\s*&\s*answers?|q\s*&\s*a)"
                        r"(?:\s+(?:session|section))?\s*:?$", re.I)
INTRO_RE = re.compile(rf"\b(?i:from|of)\s+(?:(?i:the\s+line\s+of)\s+)?({_NAME})\s*(?:,\s*|\s+)(?i:with|from|of|at)\s+"
                      r"([A-Z][\w&.'\- ]{1,60}?)(?=\.\s+(?i:please|your|go|you|the|our|we)\b|\.?\s*$|[,;]"
                      r"|\s+(?i:please|your|go ahead|you)\b)")


def _tokens_ok(name: str) -> bool:
    toks = re.findall(r"[A-Za-z'’.\-]+", name)
    return 2 <= len(toks) <= 5 and not any(t.lower().strip(".") in NOT_NAME for t in toks)


def _norm(name: str) -> str:
    return re.sub(r"\s+", " ", name.replace("’", "'")).strip().lower()


def _is_candidate(text: str) -> bool:
    """Could this line start a speaker turn? Used only to break paragraphs: a false candidate
    just splits a paragraph, it doesn't make a speaker."""
    if len(text) <= 220 and (DASH_RE.match(text) or BARE_RE.match(text)):
        return True
    m = COLON_RE.match(text[:160])
    return bool(m and len(m.group(1)) <= 40)


def _standalone(text: str) -> bool:
    return len(text) <= 220 and bool(DASH_RE.match(text) or BARE_RE.match(text))


SEPARATOR_RE = re.compile(r"^[.·•_\-–—=*\s]{15,}$")
QA_MARK_RE = re.compile(r"^[QA]$")
ABBREV_END_RE = re.compile(r"(?:\b(?:Inc|LLC|L\.L\.C|Corp|Co|Ltd|Plc|PLC|AG|SA|S\.A|N\.A|L\.P|LP|U\.S|Jr|Sr|Bros))\.$")


def _role_like(text: str) -> bool:
    """A title and/or firm line under a speaker's name: "Analyst, Bank of America Merrill Lynch",
    "Executive Vice President & Chief Financial Officer, Walmart, Inc." """
    t = text.strip()
    if not 3 <= len(t) <= 160 or COLON_RE.match(t[:160]) and len(COLON_RE.match(t[:160]).group(1)) <= 40:
        return False
    if re.search(r"[.?!:;]$", t) and not ABBREV_END_RE.search(t):
        return False
    return "," in t or bool(EXEC_RE.search(t)) or bool(re.search(r"\banalyst\b", t, re.I))


def _name_line(text: str) -> bool:
    t = text.strip()
    return len(t) <= 60 and bool(re.fullmatch(_NAME, t)) and _tokens_ok(t)


def _turn_headers(lines: list[tuple[str, int | None, bool]]) -> list[tuple[str, int | None, bool]]:
    """Transcript services (FactSet CallStreet, many company PDFs) put each turn after a dotted
    rule: the name on one line, the title and firm on the next, sometimes a "Q" or "A" beside
    them. Rewrite those two lines as one "Name -- Title" line, the layout the parser reads, and
    drop the rules and Q/A marks. A name and title pair seen once is also recognised where it
    recurs without a rule (repeated at the top of a page when a turn runs on)."""
    out, pairs, after_rule = [], set(), True
    i = 0
    clean = []
    for text, page, hard in lines:
        t = text.strip()
        if SEPARATOR_RE.match(t):
            clean.append(("", page, True, "rule"))
            continue
        if QA_MARK_RE.match(t):
            continue
        if re.search(r"\s[QA]$", t) and (_role_like(t[:-2]) or _name_line(t[:-2])):
            t = t[:-2].rstrip()                       # the Q/A mark printed beside the name or title
        clean.append((t, page, hard, ""))
    while i < len(clean):
        t, page, hard, kind = clean[i]
        if kind == "rule":
            after_rule = True
            i += 1
            continue
        nxt = clean[i + 1] if i + 1 < len(clean) else None
        if (nxt and nxt[3] != "rule" and _name_line(t) and _role_like(nxt[0])
                and (after_rule or (_norm(t), _norm(nxt[0])) in pairs)):
            pairs.add((_norm(t), _norm(nxt[0])))
            out.append((f"{t} -- {nxt[0]}", page, True))
            i += 2
            after_rule = False
            if i < len(clean) and clean[i][3] != "rule":
                t2, p2, _, k2 = clean[i]
                clean[i] = (t2, p2, True, k2)         # the speech starts a new paragraph
            continue
        out.append((t, page, hard or after_rule))
        after_rule = False
        i += 1
    return out


def _assemble(lines: list[tuple[str, int | None, bool]]) -> list[Block]:
    """Join lines into paragraphs: break on a hard break, before a possible speaker line, and after
    a speaker line that stands alone (its speech follows on the next line)."""
    lines = _turn_headers(lines)
    blocks: list[Block] = []
    prev_standalone, in_list = True, False
    for text, page, hard in lines:
        cand = _is_candidate(text)
        heading = len(text) <= 45 and bool(PART_HEAD_RE.match(text) or QA_HEAD_RE.match(text))
        if in_list and hard and not heading and blocks and not PART_HEAD_RE.match(blocks[-1].text):
            in_list = False             # a break after the entries ends a participants list
        if not blocks or hard or cand or prev_standalone or heading or in_list:
            blocks.append(Block(text, page))
        else:
            b = blocks[-1]
            b.text = b.text + ("" if b.text.endswith("-") and text[:1].islower() else " ") + text
        if heading and PART_HEAD_RE.match(text):
            in_list = True              # one participant per line, even without blank lines
        prev_standalone = _standalone(text) or heading
    return blocks


def _participants(blocks: list[Block]) -> tuple[dict[str, tuple[str, str]], list[tuple[str, str, str]], set[int]]:
    """Participants lists: ({normalised name: (side, role)} for "Name - Title" entries, [(entry
    text, side)] for every entry, and the block indexes the lists use). The raw entries matter for
    layouts that print name and firm with no separator ("John Hulbert Target Corp - Investor
    Relations") or two names to a line: a speaker belongs to a list if an entry starts with their
    name."""
    roster, entries, used = {}, [], set()
    i = 0
    while i < len(blocks):
        t = blocks[i].text.strip()
        if len(t) <= 45 and PART_HEAD_RE.match(t):
            side = "analyst" if ANALYST_HEADS.search(t) else "company"
            if re.match(r"^(?:call\s+)?participants?\b", t, re.I):
                side = ""                      # one mixed list: side from each role
            used.add(i)
            j = i + 1
            while j < len(blocks):
                e = blocks[j].text.strip()
                if len(e) <= 45 and PART_HEAD_RE.match(e):
                    break
                if (len(e) > 170 or _norm(e) == "operator" or SECTION_HEAD_RE.match(e) or QA_HEAD_RE.match(e)
                        or not re.match(_TOK, e) or re.search(r"[.?!]$", e) and not ABBREV_END_RE.search(e)
                        or COLON_RE.match(e[:160])):
                    break
                m = re.match(rf"^({_NAME})\s*(?:(?:--|—|–|-|;|,)\s*(.{{1,150}}))?$", e)
                if m and _tokens_ok(m.group(1)):
                    name, role = m.group(1), _clean_role(m.group(2) or "")
                    s_ = side or ("company" if EXEC_RE.search(role) else "analyst" if role else "unknown")
                    roster.setdefault(_norm(name), (s_, role))
                entries.append((e, _norm(e), side))
                used.add(j)
                j += 1
            i = j
            continue
        i += 1
    return roster, entries, used


def _clean_role(role: str) -> str:
    """"Northbridge Securities -- Analyst" -> "Northbridge Securities"; "Analyst" -> ""."""
    role = re.sub(r"(?:\s*(?:--|—|–|-|,)\s*|^)analyst\s*$", "", role.strip(), flags=re.I)
    role = re.sub(r"^analyst\s*(?:,|--|—|–|-)\s*", "", role, flags=re.I)
    return re.sub(r"\s*(?:--|—|–)\s*", ", ", role).strip(" ,-")


def _split_long(text: str) -> list[str]:
    if len(text) <= MAX_PARAGRAPH:
        return [text]
    sentences = re.split(r"(?<=[.?!])\s+(?=[A-Z\"“(])", text)
    out, cur = [], ""
    for s in sentences:
        if cur and len(cur) + len(s) > MAX_PARAGRAPH * 0.7:
            out.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        out.append(cur)
    return out


# ---- dates and periods ------------------------------------------------------------------------------

_MONTHS = {m: i for i, m in enumerate(
    "january february march april may june july august september october november december".split(), 1)}
_MON = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?"
DATE_RES = [
    (re.compile(rf"\b{_MON}\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(20\d\d)\b", re.I), ("m", "d", "y")),
    (re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+{_MON},?\s+(20\d\d)\b", re.I), ("d", "m", "y")),
    (re.compile(rf"\b(\d{{1,2}})-{_MON}-(20\d\d)\b", re.I), ("d", "m", "y")),
    (re.compile(r"\b(20\d\d)-(\d{2})-(\d{2})\b"), ("y", "m", "d")),
    (re.compile(r"\b(\d{1,2})/(\d{1,2})/(20\d\d)\b"), ("m", "d", "y")),
]


def _month(tok: str) -> int:
    if tok.isdigit():
        return int(tok)
    return next(v for k, v in _MONTHS.items() if k.startswith(tok.lower().rstrip(".")[:3]))


def find_dates(text: str) -> list[date]:
    out = []
    for rx, order in DATE_RES:
        for m in rx.finditer(text):
            parts = dict(zip(order, m.groups()))
            try:
                d = date(int(parts["y"]), _month(parts["m"]), int(parts["d"]))
            except (ValueError, StopIteration):
                continue
            if d not in out:
                out.append(d)
    return out


_ORD = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4}
_Y = r"(20\d\d|'?\d\d)\b"
PERIOD_RES = [
    # "fiscal year 2026 first quarter" (Microsoft's style)
    (re.compile(rf"\b(fiscal\s+(?:year\s+)?|fy\s*'?){_Y}\s+(first|second|third|fourth)\s+quarter", re.I), ("f", "y", "q")),
    # "fourth quarter (and full year) (of) (fiscal (year)) 2025"
    (re.compile(r"\b(first|second|third|fourth|1st|2nd|3rd|4th)\s+quarter\s+(?:and\s+full[- ]year\s+)?"
                rf"(?:of\s+)?(fiscal\s+(?:year\s+)?|fy\s*)?{_Y}", re.I), ("q", "f", "y")),
    # "Q1 FY26", "Q1 2026", "Q1'26", "Q1 fiscal 2026"
    (re.compile(rf"\bq([1-4])\s*(?:of\s+)?(fiscal\s+(?:year\s+)?|fy\s*)?{_Y}", re.I), ("q", "f", "y")),
    # "FY26 Q1", "FY 2026 Q1", "fiscal 2026 Q1"
    (re.compile(rf"\b(fy\s*|fiscal\s+(?:year\s+)?){_Y}\s*q([1-4])\b", re.I), ("f", "y", "q")),
    # "1Q25", "1Q 2025"
    (re.compile(rf"\b([1-4])q\s*{_Y}", re.I), ("q", "y")),
]


def find_period(text: str) -> tuple[tuple[int, int, bool] | None, str]:
    """The first (quarter, year, fiscal?) named in the text, and the words that named it."""
    best = None
    for rx, order in PERIOD_RES:
        m = rx.search(text)
        if not m:
            continue
        parts = dict(zip(order, m.groups()))
        q = parts["q"].lower()
        q = int(q) if q.isdigit() else _ORD[q]
        y = parts["y"].lstrip("'")
        y = int(y) if len(y) == 4 else 2000 + int(y)
        fiscal = bool(parts.get("f"))
        if best is None or m.start() < best[0]:
            best = (m.start(), (q, y, fiscal), m.group(0))
    return (best[1], best[2]) if best else (None, "")


# ---- parsing ----------------------------------------------------------------------------------------

# A firm named in a title ("Analyst, Bank of America", "Mizuho Securities USA LLC - Director"): legal
# suffixes and words that only firms use. Not "Financial", "Capital", "Asset": company titles have them
# ("Chief Financial Officer", "CEO, Asset & Wealth Management").
ORG_RE = re.compile(r"\b(?:Inc|LLC|L\.L\.C|L\.P|LP|Corp|Corporation|Ltd|Limited|Plc|PLC|AG|Securities|Partners|"
                    r"Research|Bank|Banc|Sachs|Stanley|Lynch)\b|&\s*Co\b|\bCo\.(?=\s|,|$)")
_COMPANY_SUFFIXES = {"inc", "corp", "corporation", "co", "company", "ltd", "limited", "plc", "the", "holdings",
                     "group", "llc", "sa", "ag", "nv", "se", "de", "del", "incorporated"}


def company_key(company: str) -> str:
    """"JPMORGAN CHASE & CO" -> "jpmorganchase", "Walmart Inc." -> "walmart": to recognise the
    company in a speaker's title ("Chief Financial Officer, JPMorganChase")."""
    words = [w for w in re.findall(r"[a-z0-9]+", company.lower()) if w not in _COMPANY_SUFFIXES]
    key = "".join(words)
    return key if len(key) >= 3 else ""


def _role_side(role: str, ckey: str, firm_form: bool = False) -> str:
    r = re.sub(r"[^a-z0-9]", "", role.lower())
    if ckey and ckey in r:
        return "company"
    if re.search(r"\banalyst\b", role, re.I) or firm_form:
        return "analyst"
    if ckey and ORG_RE.search(role):
        return "analyst"                 # names a firm, and not the company: an outside participant
    if EXEC_RE.search(role):
        return "company"
    return "unknown"


def parse_transcript(blocks: list[Block], company: str = "", filename: str = "",
                     n_pages: int | None = None, warnings: list[str] | None = None) -> Transcript:
    warnings = list(warnings or [])
    ckey = company_key(company)
    roster, entries, used = _participants(blocks)

    def listed(name: str) -> tuple[str, str] | None:
        """(side, role) from a participants list, by exact name or an entry starting with it."""
        n = _norm(name)
        if n in roster and roster[n][0]:
            return roster[n]
        for orig, norm, side in entries:
            if side and (norm == n or norm.startswith(n + " ")):
                return side, ""
        return None

    # Candidate markers, then which candidate names count as speakers.
    cands = {}            # block index -> (kind, name, role, inline text)
    for i, b in enumerate(blocks):
        if i in used:
            continue
        t = b.text.strip()
        m = DASH_RE.match(t) if len(t) <= 220 else None
        if m:
            role = m.group(2).rstrip()
            if not re.search(r"\d", role) and (not re.search(r"[.?!]$", role) or ABBREV_END_RE.search(role)):
                cands[i] = ("dash", m.group(1), role.strip(), "")
                continue
        if len(t) <= 60 and BARE_RE.match(t):
            cands[i] = ("bare", t, "", "")
            continue
        m = COLON_RE.match(t)
        if m and len(m.group(1)) <= 40:
            firm = (m.group(3) or "").strip()
            cands[i] = ("colon_firm" if firm else "colon", m.group(1), (m.group(2) or firm).strip(), m.group(4).strip())
    counts = Counter((k, _norm(n)) for k, n, _, _ in cands.values())
    # Names the operator introduces ("...from Keith Weiss with Morgan Stanley") are speakers even
    # if they speak once and aren't in a participants list.
    introduced = {_norm(m.group(1)) for b in blocks for m in INTRO_RE.finditer(b.text)}

    def accepted(kind, name):
        n = _norm(name)
        if n == "operator" or n in introduced or listed(name):
            return True
        if not _tokens_ok(name):
            return False
        if kind in ("dash", "colon", "colon_firm"):
            return True              # name-like name with a separator; every speaker is printed for review
        return counts[(kind, n)] >= 2  # a bare name line must recur to count

    markers = {i: c for i, c in cands.items() if accepted(c[0], c[1])}
    if not markers:
        raise DocumentError("no speakers found: is this an earnings call transcript? Speakers must be "
                            "marked as 'Name: ...', 'Name -- Title', a name on its own line, or a name "
                            "line with a title line under it.")

    # Where the call starts and ends. Before the first speaker is the header. After the speech
    # come things that aren't the call: a participants list some sites print at the bottom, a
    # disclaimer, an "END" line, and whatever page furniture follows them.
    first = min(markers)
    end = min([i for i in used if i > first]
              + [i for i, b in enumerate(blocks) if i > first and (len(b.text) <= 40 and END_RE.match(b.text.strip())
                                                                   or re.match(r"(?:DISCLAIMER|Disclaimer)\b", b.text))]
              + [len(blocks)])
    qa_head = next((i for i in range(first, end) if len(blocks[i].text) <= 60
                    and QA_HEAD_RE.match(blocks[i].text.strip())), None)
    doubts = []
    missed = sorted({c[1] for i, c in cands.items() if first <= i < end and i not in markers
                     and c[0] == "bare" and _tokens_ok(c[1])})
    if missed:
        doubts.append("name-like lines not taken as speakers (their text stays with the previous "
                      "speaker; check): " + ", ".join(missed))

    turns: list[Turn] = []
    for i in range(first, end):
        b = blocks[i]
        t = b.text.strip()
        if i == qa_head or i in used or SECTION_HEAD_RE.match(t) or STAGE_RE.match(t):
            continue
        if i in markers:
            kind, name, role, inline = markers[i]
            name = "Operator" if _norm(name) == "operator" else (name.title() if name.isupper() else name)
            turns.append(Turn(name=name, role=role, start=i, firm_form=(kind == "colon_firm")))
            if inline:
                turns[-1].paragraphs.append(Block(inline, b.page))
        else:
            turns[-1].paragraphs.append(b)
    header = "\n".join(b.text for i, b in enumerate(blocks[:first]) if i not in used)

    # Who is who: participants lists, then the title written with the name (does it name the
    # company? another firm? "Analyst"?), then the operator's introductions ("from Keith Weiss with
    # Morgan Stanley"), and last, having spoken in the prepared remarks.
    speakers: dict[str, tuple[str, str]] = {}
    intro_firms = {}
    for t in turns:
        if t.name == "Operator":
            for p in t.paragraphs:
                for m in INTRO_RE.finditer(p.text):
                    intro_firms[_norm(m.group(1))] = m.group(2).strip()
    for t in turns:
        n = _norm(t.name)
        hit = listed(t.name)
        if t.name == "Operator":
            t.side = "operator"
        elif hit:
            t.side, t.role = hit[0], t.role or hit[1]
        elif t.role and _role_side(t.role, ckey, t.firm_form) != "unknown":
            t.side = _role_side(t.role, ckey, t.firm_form)
        elif n in intro_firms:
            t.side, t.role = "analyst", t.role or intro_firms[n]

    # Prepared remarks vs Q&A.
    qa_start = qa_head
    if qa_start is None:
        seen_speech = False
        for t in turns:
            if t.side != "operator":
                seen_speech = True
            elif seen_speech and any(re.search(r"\bquestions?\b", p.text, re.I) for p in t.paragraphs):
                qa_start = t.start
                break
    if qa_start is None:
        qa_start = next((t.start for t in turns if t.side == "analyst"), None)
    qa_found = qa_start is not None
    if not qa_found:
        warnings.append("no Q&A section found: every paragraph is filed under prepared remarks")
    before_qa = {_norm(t.name) for t in turns if qa_found and t.start < qa_start and t.side != "operator"}
    for t in turns:
        t.section = QA if qa_found and t.start >= qa_start else REMARKS
        if t.side == "unknown" and t.name != "Operator" and _norm(t.name) in before_qa:
            t.side = "company"          # spoke in the prepared remarks: a company speaker

    # One name, one side: settle each name once (company over analyst over unknown).
    rank = {"company": 3, "analyst": 2, "unknown": 1, "operator": 0}
    best: dict[str, Turn] = {}
    for t in turns:
        n = _norm(t.name)
        if n not in best or rank[t.side] > rank[best[n].side] or (t.side == best[n].side and len(t.role) > len(best[n].role)):
            best[n] = t
    for t in turns:
        b = best[_norm(t.name)]
        t.side, t.role = b.side, _clean_role(t.role or b.role)
        if t.side != "operator":
            speakers[b.name] = (b.side, _clean_role(b.role))
    unknown = [n for n, (s, _) in speakers.items() if s == "unknown"]
    if unknown:
        warnings.append(f"side unknown (labelled by name only): {', '.join(unknown)}")

    long_op = [t for t in turns if t.side == "operator" and sum(len(p.text) for p in t.paragraphs) > 800]
    if long_op:
        doubts.append(f"{len(long_op)} long operator turn(s) dropped: a speaker may have been missed "
                        "inside them; check the speaker list")
    paragraphs = []
    for t in turns:
        if t.side == "operator":
            continue
        role = t.role
        if t.side == "analyst":
            label = f"{t.name} (analyst{', ' + role if role else ''})"
        elif t.side == "company":
            label = f"{t.name} ({role or (company.title() if company.isupper() else company) or 'company'})"
        else:
            label = t.name
        for p in t.paragraphs:
            for piece in _split_long(p.text.strip()):
                if piece:
                    paragraphs.append(Paragraph(t.section, f"{label}: {piece}", p.page, t.name, t.side))
    if not paragraphs:
        raise DocumentError("speakers were found but no speech: the file may be a summary, not a transcript")

    # Date and quarter, from the header first, then the operator's welcome and the first remarks
    # (where calls name themselves: "Welcome to the fiscal year 2026 first quarter call").
    intro = header
    op = next((t for t in turns if t.side == "operator"), None)
    lead = next((t for t in turns if t.side == "company"), None)
    extra = " ".join(p.text for p in (op.paragraphs[:2] if op else []) + (lead.paragraphs[:2] if lead else []))
    dates = find_dates(header) or find_dates(filename.replace("_", " ")) or find_dates(extra[:1500])
    stated, stated_text = find_period(header + " " + filename.replace("_", " "))
    if stated is None:
        stated, stated_text = find_period(extra[:2000])
    call_date = dates[0] if len(dates) == 1 else None
    if len(dates) > 1:
        warnings.append("several dates in the header: " + ", ".join(map(str, dates)))

    digest = hashlib.sha256("\n".join(p.text for p in paragraphs).encode()).hexdigest()
    return Transcript(paragraphs, speakers, intro, call_date, dates, stated, stated_text, qa_found,
                      n_pages, digest, warnings, doubts)


def read_transcript(path: Path | str, company: str = "") -> Transcript:
    path = Path(path)
    blocks, n_pages, warnings = read_blocks(path)
    return parse_transcript(blocks, company=company, filename=path.stem, n_pages=n_pages, warnings=warnings)
