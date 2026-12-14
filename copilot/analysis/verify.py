"""Check the written brief against the fact sheet, sentence by sentence.

Rules:
  * A sentence containing a number must cite at least one fact, e.g. [F12].
  * Every number in it must match a number in one of the facts it cites (value or label), allowing
    for rounding at the precision the writer used ("18%" matches 17.7%; "17.2%" does not).
  * Citing a fact that doesn't exist fails the sentence.
Failing sentences are removed from the brief and listed in an appendix with the reason, so
nothing disappears silently.

  * Removal and novelty claims: a sentence saying something was removed ("no longer disclosed",
    "dropped") or is new, while citing a deleted or added filing change whose other filing has a
    similar paragraph, is FLAGGED: kept, marked inline, and listed with that paragraph so the
    reader can judge. Flagged rather than removed because the evidence is a similarity match:
    on the AAPL/MSFT data about 2 in 3 to 3 in 4 such matches are the same topic rewritten; the
    rest are lookalikes ("Products gross margin..." vs "Europe net sales..."). Number checks are
    near-certain, so those failures are removed; a strong hint is shown, not acted on.

Known limits, stated plainly:
  * Signs: "revenue fell 2.1%" must be allowed to match a fact of -2.1%, so unsigned numbers are
    compared by size. An explicit minus sign is checked. "grew 2.1%" for a -2.1% fact would pass.
  * Apart from removal and novelty claims, statements without numbers are not verified. The
    writer's instructions forbid outside knowledge, but that is an instruction, not a check.
  * Claim checks work per sentence: one that cites several facts fails if its removal wording
    sits next to a citation of a possible rewrite, even if the wording was about another fact.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from copilot.analysis.facts import FactSheet

# [F..]/[C..] for computed briefs, [R..] for RAG Q&A retrieval hits: any single capital letter
# plus digits is a citation, so new fact-sheet users (e.g. qa.py) need no change here.
# A citation is a bracketed list of IDs, where any item may be a range: [F3], [F3, R5], [F25-F32].
_CITE_ITEM = r"[A-Z]\d+(?:\s*[-\u2013]\s*[A-Z]\d+)?"
CITE_RE = re.compile(rf"\[\s*({_CITE_ITEM}(?:\s*,\s*{_CITE_ITEM})*)\s*\]")
MAX_RANGE = 100


def cited_ids(text: str) -> list[str]:
    """Every fact ID cited in the text, with ranges expanded: [F25-F32] -> F25, F26, ..., F32.
    A range with different prefixes or running backwards ([F40-C10]) counts as its two ends."""
    ids = []
    for group in CITE_RE.findall(text):
        for item in group.split(","):
            ends = [e.strip() for e in re.split(r"[-\u2013]", item)]
            if len(ends) == 2 and ends[0][0] == ends[1][0] and \
                    0 <= int(ends[1][1:]) - int(ends[0][1:]) <= MAX_RANGE:
                ids += [f"{ends[0][0]}{n}" for n in range(int(ends[0][1:]), int(ends[1][1:]) + 1)]
            else:
                ids += ends
    return ids
MONTHS = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
# The day is followed by (?!\d), otherwise "March 2026" reads as "March 20" plus a stray "26".
# Also quarter and fiscal-year labels: "Q1'25", "Q3/Q4'25", "Q2 2026", "FY25", "FY'25", "Mar '26".
DATE_RE = re.compile(rf"\b{MONTHS}\.?\s+\d{{1,2}}(?!\d)(?:,\s*\d{{4}})?|\b\d{{4}}-\d{{2}}-\d{{2}}\b|\b{MONTHS}\s+\d{{4}}\b"
                     rf"|\bQ[1-4](?:\s*/\s*Q[1-4])*\s*(?:['\u2019]\s*\d{{2}}|\d{{4}})\b"
                     rf"|\bFY\s*['\u2019]?\s*\d{{2}}(?:\d{{2}})?\b|\b{MONTHS}\.?\s*['\u2019]\d{{2}}\b", re.I)
FORM_RE = re.compile(r"\b(?:10-K|10-Q|8-K|20-F|S-1)\b", re.I)
# A sign only counts at the start of a number: "44.9%-48.9%" is a range, not minus 48.9%, so a
# number can't start right after a digit, letter, "." or "%". "+0.2" is read as positive 0.2.
# "20s" ("in the mid-20s") is an approximate description, not a figure, so it isn't read at all.
NUM_RE = re.compile(r"""
    (?<![\w.%])
    (?P<neg>[-\u2212])?
    \+?
    (?P<cur>\$)?
    (?P<num>\d[\d,]*(?:\.\d+)?)
    (?!\d*s\b)
    (?:
      \s*(?P<unit>%|percent\b|percentage\s+points?\b|points?\b|pts?\b|ppts?\b|pp\b|basis\s+points?\b|bps?\b
            |bn\b|b\b|billion\b|tn\b|trillion\b|m\b|mn\b|million\b|x\b|times\b|days?\b)
      # a word unit joined by a hyphen: "53-point impact", "a 10-day delay". Only word units, so
      # "12-18%" stays a range of two numbers.
      | -(?P<hunit>points?|pts?|percent|percentage[\s-]points?|basis[\s-]points?|days?|billion|million)\b
    )?
""", re.X | re.I)


# Words that assert something is gone, or appears for the first time. Checked only against
# filing-change facts with rewrite evidence, so ordinary uses ("new products") don't matter.
ABSENCE_RE = re.compile(r"\b(?:remov\w*|delet\w*|dropp?\w*|eliminat\w*|discontinu\w*|no longer|ceas\w*"
                        r"|omit\w*|withdr\w*|stopped\s+(?:disclos|mention|report)\w*|absent|missing)\b", re.I)
NOVELTY_RE = re.compile(r"\b(?:new|newly|first[- ]time|for the first time|introduc\w*|added"
                        r"|began\s+(?:to\s+)?disclos\w*|now\s+disclos\w*)\b", re.I)


# A sentence that describes the change AS a rewrite may still say what was dropped ("rewritten and no
# longer mentions exclusivity"). That's accurate, so it isn't treated as a removal claim.
REWRITE_RE = re.compile(r"\b(?:rewr[io]\w*|revis\w*|reword\w*|rephras\w*|restat\w*|updat\w*|reframe\w*"
                        r"|replac\w*|recast|condens\w*|shorten\w*|narrow\w*|reworked)\b", re.I)


# Comparisons stated in words are calculations too: "capex doubled" compares two facts, which the
# writer is told never to do. Flagged (kept, marked) unless a cited fact itself uses the word, in
# which case the writer is quoting the filing rather than computing. "half" is left out on purpose:
# "first half of 2025" is far more common than "halved".
CALC_WORDS_RE = re.compile(r"\b(doubl\w*|tripl\w*|quadrupl\w*|halv\w*|twice|(?:three|four|five|ten) times"
                           r"|\w+-fold|\w+fold)\b", re.I)


def check_calc_words(sentence: str, ids: list[str], sheet: FactSheet) -> str | None:
    m = CALC_WORDS_RE.search(sentence)
    if not m:
        return None
    stem = m.group(1).lower()[:4]
    if any(stem in f"{sheet.get(i).label} {sheet.get(i).display}".lower() for i in ids if sheet.get(i)):
        return None
    return (f"says \"{m.group(1)}\", a comparison the writer calculated from the facts (not stated in any "
            f"cited fact). Check it against {', '.join(ids) or 'the facts'}.")


def _short(text: str, n: int = 160) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + "..."


def check_claims(sentence: str, ids: list[str], sheet: FactSheet) -> str | None:
    """Removal/novelty wording about a filing change that may only have been rewritten."""
    if REWRITE_RE.search(sentence):
        return None
    for i in ids:
        f = sheet.get(i)
        if f is None or not f.rewrite_evidence:
            continue
        if f.change_type == "deleted" and ABSENCE_RE.search(sentence):
            return (f"says {i} was removed, but the current filing still has a similar paragraph: "
                    f"\"{_short(f.rewrite_evidence)}\"")
        if f.change_type == "added" and NOVELTY_RE.search(sentence):
            return (f"says {i} is new, but the prior filing had a similar paragraph: "
                    f"\"{_short(f.rewrite_evidence)}\"")
    return None


@dataclass(frozen=True)
class Num:
    kind: str       # pct, pp, money (in $bn), usd (a price), mult, days, plain
    value: float    # in base units
    tol: float      # rounding tolerance in base units, from the precision written
    negative: bool
    text: str


# Separators across which a unit written once applies to the numbers before it:
# "1.1, 1.0, and 0.2 percentage points", "12-18%", "from 27.8 to 29.3%".
_LIST_SEP = re.compile(r"^\s*(?:,|,?\s*(?:and|or|to|through|then)|[-\u2013])\s*$", re.I)
_UNITS = {
    "%": ("pct", 1.0), "percent": ("pct", 1.0),
    "pp": ("pp", 1.0), "point": ("pp", 1.0), "points": ("pp", 1.0),
    "pt": ("pp", 1.0), "pts": ("pp", 1.0), "ppt": ("pp", 1.0), "ppts": ("pp", 1.0),
    "percentage point": ("pp", 1.0), "percentage points": ("pp", 1.0),
    "bp": ("pp", 0.01), "bps": ("pp", 0.01), "basis point": ("pp", 0.01), "basis points": ("pp", 0.01),
    "bn": ("money", 1.0), "b": ("money", 1.0), "billion": ("money", 1.0),
    "tn": ("money", 1000.0), "trillion": ("money", 1000.0),
    "m": ("money", 0.001), "mn": ("money", 0.001), "million": ("money", 0.001),
    "x": ("mult", 1.0), "times": ("mult", 1.0), "day": ("days", 1.0), "days": ("days", 1.0),
}


# Index names that contain a number ("S&P 500", "Russell 2000", "FTSE 100") are names, not figures:
# "27.1% for the S&P 500, 37.4% for..." once read the 500 as 500%, carried from the list.
INDEX_NAME_RE = re.compile(r"\b(S&P(?:/[A-Z]+)?|Russell|Nasdaq|NASDAQ|FTSE|Euro\s+Stoxx|EURO\s+STOXX|STOXX|"
                           r"Nikkei|CAC|ASX|Dow\s+Jones\s+\w+|MSCI\s+\w+)\s+\d{2,4}\b")


def parse_numbers(text: str) -> list[Num]:
    text = INDEX_NAME_RE.sub(lambda m: m.group(1), text)
    text = FORM_RE.sub(" ", DATE_RE.sub(" ", CITE_RE.sub(" ", text)))
    items = []
    for m in NUM_RE.finditer(text):
        raw = m.group("num").replace(",", "")
        unit = re.sub(r"[\s-]+", " ", (m.group("unit") or m.group("hunit") or "").lower())
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        kind, scale = _UNITS.get(unit, ("usd", 1.0) if m.group("cur") else ("plain", 1.0))
        items.append({"m": m, "v": float(raw), "dec": decimals, "kind": kind, "scale": scale,
                      "own_unit": bool(unit) or bool(m.group("cur"))})
    for i in range(len(items) - 2, -1, -1):        # right to left, so a unit can pass down a whole list
        a, b = items[i], items[i + 1]
        is_year = a["dec"] == 0 and 1990 <= a["v"] <= 2039            # "mid 2025 to $683m": a year
        if not a["own_unit"] and not is_year and b["kind"] != "plain" and \
                _LIST_SEP.match(text[a["m"].end():b["m"].start()]):
            a["kind"], a["scale"] = b["kind"], b["scale"]
    out = []
    for it in items:
        v, m = it["v"], it["m"]
        if it["kind"] == "plain" and it["dec"] == 0 and (v <= 10 or 1990 <= v <= 2039):
            continue       # small counts ("3 of 5 peers") and years are not checked
        tol = 0.5 * 10 ** -it["dec"]
        out.append(Num(it["kind"], v * it["scale"], tol * it["scale"] + 1e-9, bool(m.group("neg")),
                       m.group(0).strip()))
    return out


def _matches(n: Num, facts: list[Num]) -> bool:
    for f in facts:
        if f.kind != n.kind:
            continue
        if n.negative and not f.negative:
            continue
        if abs(abs(n.value) - abs(f.value)) <= n.tol:
            return True
    return False


# A piece ending in one of these was split at an abbreviation, not at the end of a sentence:
# "...a Section 232 investigation by the U.S. | Department of Commerce [R2]."
_ABBREV_END = re.compile(r"(?:\b(?:U\.S|U\.K|E\.U|U\.N|Inc|Corp|Co|Ltd|No|Nos|vs|approx|Mr|Ms|Mrs|Dr|St|Jr|Sr)"
                         r"|\be\.g|\bi\.e)\.$")


def _split_sentences(text: str) -> list[str]:
    # A sentence ends at ". " before a capital, bracket or quote, or before a digit when the full stop
    # follows a citation ("... [F3]. 30-day volatility ..."), which a decimal or "U.S. 5%" never does.
    pieces = [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\[(\"'\u201c])|(?<=\]\.)\s+(?=\d)", text.strip()) if s]
    out = []
    for p in pieces:
        if out and _ABBREV_END.search(out[-1]):
            out[-1] = f"{out[-1]} {p}"
        else:
            out.append(p)
    return out


@dataclass
class Report:
    sentences: int = 0
    with_numbers: int = 0
    removed: list[tuple[str, str]] = field(default_factory=list)
    flagged: list[tuple[str, str]] = field(default_factory=list)
    cited: list[str] = field(default_factory=list)


def check_sentence(sentence: str, sheet: FactSheet) -> str | None:
    """None if the sentence passes, otherwise the reason it fails."""
    ids = cited_ids(sentence)
    unknown = [i for i in ids if sheet.get(i) is None]
    if unknown:
        return f"cites unknown fact {', '.join(unknown)}"
    nums = parse_numbers(sentence)
    if not nums:
        return None
    if not ids:
        return "number without a citation"
    # A fact's label can carry numbers too ("Implied growth at an 8% discount rate", "12 months").
    fact_nums = [n for i in ids for n in parse_numbers(f"{sheet.get(i).label} {sheet.get(i).display}")]
    bad = [n.text for n in nums if not _matches(n, fact_nums)]
    return f"number {', '.join(bad)} not in the cited facts" if bad else None


# ---- Extra checks: flag (never remove) -----------------------------------------------------------
# Each takes (sentence, cited ids, sheet) and returns a reason to flag, or None. They're optional
# (verify(..., extra_checks=...)): Q&A and the agent use them; briefs use only the core checks.

_RISE = re.compile(r"\b(?:rose|rise[sn]?|rising|increas\w*|grew|grow(?:s|ing|th)?|gain(?:s|ed)?|improv\w*|"
                   r"expand\w*|higher|climb\w*|jump\w*|accelerat\w*|up)\b", re.I)
_FALL = re.compile(r"\b(?:fell|fall(?:s|ing|en)?|declin\w*|decreas\w*|drop\w*|shrank|shrink\w*|contract\w*|"
                   r"lower|weaken\w*|deteriorat\w*|slow\w*|compress\w*|down)\b", re.I)


def _direction(text: str) -> str | None:
    up, down = bool(_RISE.search(text)), bool(_FALL.search(text))
    return "up" if up and not down else "down" if down and not up else None


def check_direction(sentence: str, ids: list[str], sheet: FactSheet) -> str | None:
    """"Rose" must match an increase. For a calculated change fact, its sign; for a passage, the
    direction words in the passage's own sentence containing the same number."""
    said = _direction(sentence)
    nums = parse_numbers(sentence)
    if not said or not nums:
        return None
    for fid in ids:
        f = sheet.get(fid)
        if f is None:
            continue
        if f.value is not None and "change" in f.label.lower():
            if (said == "up" and f.value < 0) or (said == "down" and f.value > 0):
                return f"says {said}, but {fid} is a {'decrease' if f.value < 0 else 'increase'}"
            continue
        for psent in re.split(r"(?<=[.;])\s+", f.display):
            pnums = parse_numbers(psent)
            if any(_matches(n, pnums) for n in nums):
                theirs = _direction(psent)
                if theirs and theirs != said:
                    return f"says {said}, but the cited passage says {theirs} for that figure"
    return None


_WORD_NUMS = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten".split())}
_COUNT_CLAIM = re.compile(r"\b(?:for\s+)?(\d{1,2}|two|three|four|five|six|seven|eight|nine|ten)\s+"
                          r"(?:consecutive|straight|successive)?\s*(?:years|quarters)\s+(?:in a row|running)?|"
                          r"\b(?:since|first time since)\s+((?:19|20)\d\d)\b", re.I)


def check_claim_counts(sentence: str, ids: list[str], sheet: FactSheet) -> str | None:
    """Small counts and years aren't checked as numbers (too common in correct sentences), but in a
    claim like "for 3 consecutive years" or "since 2019" they must appear in the cited sources."""
    if not ids:
        return None
    text = " ".join(f"{f.label} {f.display}" for f in (sheet.get(i) for i in ids) if f is not None).lower()
    for m in _COUNT_CLAIM.finditer(sentence):
        tok = (m.group(1) or m.group(2)).lower()
        forms = {tok, _WORD_NUMS.get(tok, tok)} | {w for w, d in _WORD_NUMS.items() if d == tok}
        if not any(re.search(rf"\b{re.escape(x)}\b", text) for x in forms):
            return f"\"{m.group(0).strip()}\" isn't in the cited sources"
    return None


_NO_SOURCE_OK = re.compile(r"\b(?:not|no|don't|doesn't|do not|does not|isn't|aren't|cannot|can't)\b.{0,60}?"
                           r"\b(?:excerpt|passage|filing|provided|available|disclos|say|mention|cover|address|specif)", re.I)


def check_uncited(sentence: str, ids: list[str], sheet: FactSheet) -> str | None:
    """Every sentence stating something should cite a source; the core check only enforces this
    for sentences with numbers. Short lines, lead-ins ending in ":" and sentences saying the
    sources don't cover something are fine."""
    if ids or len(sentence.split()) < 8 or sentence.rstrip().endswith(":") or _NO_SOURCE_OK.search(sentence):
        return None
    return "states something without citing a source"


DEFAULT_EXTRA_CHECKS = (check_direction, check_claim_counts, check_uncited)


def verify(markdown: str, sheet: FactSheet, extra_checks=()) -> tuple[str, Report]:
    rep, kept_lines = Report(), []
    for line in markdown.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            kept_lines.append(line)
            continue
        bullet = re.match(r"^(\s*(?:[-*]|\d+\.)\s+)", line)
        prefix = bullet.group(1) if bullet else ""
        body = line[len(prefix):]
        units = [body] if stripped.startswith("|") else _split_sentences(body)
        kept = []
        for s in units:
            rep.sentences += 1
            if parse_numbers(s):
                rep.with_numbers += 1
            reason = check_sentence(s, sheet)
            if reason:
                rep.removed.append((s, reason))
                continue
            ids = cited_ids(s)
            claim = check_claims(s, ids, sheet) or check_calc_words(s, ids, sheet)
            for extra in extra_checks:
                claim = claim or extra(s, ids, sheet)
            if claim:
                rep.flagged.append((s, claim))
                s = s.rstrip() + " ⚠ _(flagged: see below)_"
            kept.append(s)
            rep.cited += ids
        if kept:
            kept_lines.append(prefix + " ".join(kept))
    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(kept_lines)).strip() + "\n"
    return cleaned, rep


def appendix(sheet: FactSheet, rep: Report) -> str:
    lines = ["\n---\n", "## Sources", "", "| ID | Fact | Value | Source |", "|---|---|---|---|"]
    for fid in dict.fromkeys(rep.cited):          # first-cited order, no duplicates
        f = sheet.get(fid)
        lines.append(f"| {f.id} | {f.label} | {f.display} | {f.source} |")
    lines += ["", f"_Verification: {rep.sentences} sentences checked, {rep.with_numbers} contained numbers, "
                  f"{len(rep.removed)} removed, {len(rep.flagged)} flagged._"]
    if rep.flagged:
        lines += ["", "## Flagged by the verifier (kept, but check)", ""]
        lines += [f"- {s} — {r}" for s, r in rep.flagged]
    if rep.removed:
        lines += ["", "## Removed by the verifier", ""]
        lines += [f"- ~~{s}~~ — {r}" for s, r in rep.removed]
    return "\n".join(lines) + "\n"
