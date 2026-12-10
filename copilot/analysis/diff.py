"""Compare a filing with its comparable prior filing, paragraph by paragraph.

Deterministic, no LLM. The output is what the LLM classifier later sees, so this stage decides
what reaches the model and what never does.

Change types:
  added / deleted  a paragraph with no counterpart
  modified         same paragraph, reworded (similarity >= PAIR_THRESHOLD, or a confident heavy
                   rewrite found by the second pass, see REWRITE_PAIR)
  numbers_only     identical apart from figures and dates (routine updates; not sent to the LLM)
  formatting       same words, different punctuation, hyphenation or order, e.g. "open source" ->
                   "open-source", "services and products" -> "products and services" (not sent to the LLM)
  moved            identical text in a different position (not sent to the LLM)

Which prior filing? The same form one year earlier: 10-K vs last year's 10-K, and a 10-Q vs the
same quarter last year. Year-over-year comparison avoids seasonal wording changes and matches
the "Lazy Prices" research design (Cohen, Malloy & Nguyen).
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta
from difflib import SequenceMatcher

PAIR_THRESHOLD = 0.5     # min word-level similarity for two paragraphs to count as "the same one, edited"
MIN_LLM_CHARS = 40       # shorter lines (headings, signature names) are recorded but not classified

# Second pass, for heavy rewrites the first pass misses (word order and wording both changed).
# Scored on rarity-weighted overlap of content words, and only between MUTUAL best matches: a
# deleted paragraph whose best candidate prefers another paragraph is a template lookalike
# ("Europe net sales increased..." vs "Greater China net sales increased...").
#   >= REWRITE_PAIR       paired as modified. Hand-checked on 40 + 20 real pairs: 13 rewrites,
#                         0 lookalikes at this level.
#   >= COUNTERPART_MIN    too ambiguous to pair (about 1 in 4 is a lookalike), so both stay
#                         added/deleted, each carrying the other as `counterpart` for the classifier
#                         to judge. Without this, a rewritten paragraph is reported as removed.
REWRITE_PAIR = 0.60
COUNTERPART_MIN = 0.35
_STOP = frozenset("""a an and are as at be by for from has have if in into is it its of on or our that
    the their this to was were will with we you your""".split())

# The space before "%" is optional, but only when a "%" follows: "\s*%?" (the old pattern) also
# swallowed the space before the next word, so "2026, we" became "#we" and no longer matched "we".
_NUM_RE = re.compile(r"\(?[$€£]?\d[\d,]*(?:\.\d+)?(?:\s*%)?\)?")
_WORD_RE = re.compile(r"[a-z#]+")
_QUOTES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"', "\u2014": "-", "\u2013": "-"})


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.translate(_QUOTES)).strip().lower()


def skeleton(text: str) -> str:
    """Text with every number, amount, percentage and year replaced by '#'."""
    return _NUM_RE.sub("#", normalize(text))


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(text)


def paragraph_similarity(a: str, b: str) -> float:
    """Word-level similarity on number-free text, 0 to 1."""
    wa, wb = _words(skeleton(a)), _words(skeleton(b))
    if not wa and not wb:
        return 1.0
    sm = SequenceMatcher(None, wa, wb, autojunk=False)
    if sm.quick_ratio() < PAIR_THRESHOLD:  # cheap upper bound; skip the expensive exact ratio
        return sm.quick_ratio()
    return sm.ratio()


def cosine_similarity(old: list[str], new: list[str]) -> float:
    """Section-level similarity on word counts. 1.0 = same vocabulary in the same proportions."""
    a = Counter(_words(skeleton(" ".join(old))))
    b = Counter(_words(skeleton(" ".join(new))))
    if not a or not b:
        return 0.0 if (a or b) else 1.0
    dot = sum(a[w] * b[w] for w in a.keys() & b.keys())
    return dot / (math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values())))


@dataclass
class Change:
    section: str
    change_type: str
    old_idx: int | None
    new_idx: int | None
    text_before: str
    text_after: str
    similarity: float
    counterpart: str = ""    # likely rewritten version on the other side (added/deleted only)

    @property
    def llm_eligible(self) -> bool:
        if self.change_type not in ("added", "deleted", "modified"):
            return False
        return max(len(self.text_before), len(self.text_after)) >= MIN_LLM_CHARS

    def change_id(self, accession_no: str, prior_accession_no: str) -> str:
        raw = f"{accession_no}|{prior_accession_no}|{self.section}|{self.change_type}|{self.old_idx}|{self.new_idx}"
        return hashlib.sha1(raw.encode()).hexdigest()[:16]


def _pair(old: list[str], new: list[str], del_idx: list[int], add_idx: list[int], section: str) -> list[Change]:
    """Pair unmatched old and new paragraphs across the whole section, most similar first.

    Pairing is global rather than block-by-block because one moved paragraph can shift the
    alignment and separate an edited paragraph from its earlier version.
    """
    scores = []
    for a in del_idx:
        for b in add_idx:
            s = paragraph_similarity(old[a], new[b])
            if s >= PAIR_THRESHOLD:
                scores.append((s, a, b))
    scores.sort(key=lambda x: (-x[0], x[1], x[2]))
    used_old, used_new, out = set(), set(), []
    for s, a, b in scores:
        if a in used_old or b in used_new:
            continue
        used_old.add(a)
        used_new.add(b)
        # Same text in a different place = moved; same words with different punctuation =
        # formatting; anything else is a real edit.
        if skeleton(old[a]) == skeleton(new[b]):
            kind = "moved"
        elif sorted(_words(skeleton(old[a]))) == sorted(_words(skeleton(new[b]))):
            kind = "formatting"   # same words: punctuation, hyphenation or word order only
        else:
            kind = "modified"
        out.append(Change(section, kind, a, b, old[a], new[b], round(s, 3)))
    rest_old = [a for a in del_idx if a not in used_old]
    rest_new = [b for b in add_idx if b not in used_new]
    rewrites, counterparts = _rewrite_pass(old, new, rest_old, rest_new)
    for a, b in rewrites:
        out.append(Change(section, "modified", a, b, old[a], new[b], round(paragraph_similarity(old[a], new[b]), 3)))
    paired_old, paired_new = {a for a, _ in rewrites}, {b for _, b in rewrites}
    out += [Change(section, "deleted", a, None, old[a], "", 0.0, new[counterparts[("old", a)]]
                   if ("old", a) in counterparts else "") for a in rest_old if a not in paired_old]
    out += [Change(section, "added", None, b, "", new[b], 0.0, old[counterparts[("new", b)]]
                   if ("new", b) in counterparts else "") for b in rest_new if b not in paired_new]
    return out


def _content(text: str) -> set[str]:
    return {w for w in _words(skeleton(text)) if w not in _STOP and len(w) > 2 and w != "#"}


def _rewrite_pass(old: list[str], new: list[str], rest_old: list[int], rest_new: list[int]):
    """Mutual-best matching on rarity-weighted content overlap between leftover paragraphs.

    Rarity is measured within this section (both versions), so a section's template words
    ("revenue", "increased", "driven") count for little and distinctive ones ("OpenAI",
    "partnership", "refusal") for a lot. Returns (pairs to treat as modified,
    {("old", i): j, ("new", j): i} counterparts for the ambiguous ones).
    """
    if not rest_old or not rest_new:
        return [], {}
    df = Counter()
    for p in old + new:
        df.update(_content(p))
    n = len(old) + len(new)
    idf = lambda w: math.log((n + 1) / (df.get(w, 0) + 1)) + 1.0
    vecs = {}
    for side, idx, texts in (("old", rest_old, old), ("new", rest_new, new)):
        for i in idx:
            if len(texts[i]) >= MIN_LLM_CHARS:
                ws = _content(texts[i])
                vecs[(side, i)] = ({w: idf(w) for w in ws}, math.sqrt(sum(idf(w) ** 2 for w in ws)))

    def sim(a: int, b: int) -> float:
        (va, na), (vb, nb) = vecs[("old", a)], vecs[("new", b)]
        if not na or not nb:
            return 0.0
        return sum(va[w] * vb[w] for w in va.keys() & vb.keys()) / (na * nb)

    olds = [a for a in rest_old if ("old", a) in vecs]
    news = [b for b in rest_new if ("new", b) in vecs]
    grid = {(a, b): sim(a, b) for a in olds for b in news}
    best_new = {a: max(news, key=lambda b: (grid[(a, b)], -b)) for a in olds} if news else {}
    best_old = {b: max(olds, key=lambda a: (grid[(a, b)], -a)) for b in news} if olds else {}
    pairs, counterparts = [], {}
    for a, b in best_new.items():
        if best_old.get(b) != a:
            continue
        s = grid[(a, b)]
        if s >= REWRITE_PAIR:
            pairs.append((a, b))
        elif s >= COUNTERPART_MIN:
            counterparts[("old", a)] = b
            counterparts[("new", b)] = a
    return pairs, counterparts


def diff_section(old: list[str], new: list[str], section: str) -> list[Change]:
    old_sk = [skeleton(p) for p in old]
    new_sk = [skeleton(p) for p in new]
    sm = SequenceMatcher(None, old_sk, new_sk, autojunk=False)
    changes: list[Change] = []
    del_idx: list[int] = []
    add_idx: list[int] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                if normalize(old[i1 + k]) != normalize(new[j1 + k]):
                    changes.append(Change(section, "numbers_only", i1 + k, j1 + k, old[i1 + k], new[j1 + k], 1.0))
        else:
            del_idx += range(i1, i2)
            add_idx += range(j1, j2)
    changes += _pair(old, new, del_idx, add_idx, section)
    return sorted(changes, key=lambda c: (c.new_idx if c.new_idx is not None else c.old_idx, c.change_type))


@dataclass
class SectionDiff:
    section: str
    cosine: float
    n_old: int
    n_new: int
    changes: list[Change]

    def counts(self) -> dict[str, int]:
        return dict(Counter(c.change_type for c in self.changes))


def diff_filing(old_sections: dict[str, list[str]], new_sections: dict[str, list[str]]) -> list[SectionDiff]:
    out = []
    for name in sorted(old_sections.keys() | new_sections.keys()):
        old, new = old_sections.get(name, []), new_sections.get(name, [])
        out.append(SectionDiff(name, round(cosine_similarity(old, new), 4), len(old), len(new),
                               diff_section(old, new, name)))
    return out


def comparable_prior(filings: list[dict], target: dict, tolerance_days: int = 45) -> dict | None:
    """The same form filed about one year before `target`, and accepted before it.

    `filings` rows need: accession_no, form, report_date, accepted_at_utc.
    """
    base = target["form"].replace("/A", "")
    rd: date = target["report_date"]
    if rd is None:
        return None
    goal = rd - timedelta(days=365)
    best, best_gap = None, None
    for f in filings:
        if f["accession_no"] == target["accession_no"] or f["form"].replace("/A", "") != base:
            continue
        if f["report_date"] is None or f["accepted_at_utc"] >= target["accepted_at_utc"]:
            continue
        gap = abs((f["report_date"] - goal).days)
        if gap <= tolerance_days and (best_gap is None or gap < best_gap):
            best, best_gap = f, gap
    return best
