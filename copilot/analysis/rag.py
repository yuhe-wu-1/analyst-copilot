"""Retrieval for Q&A: cut filing text into chunks, then rank chunks against a question.

This is the one place in the project that needs search. The diff engine, classifier and brief
writer are handed exactly the text they need, so there is nothing to look for. Here the corpus is
open-ended (any section, any year, any company) and the answer could sit in any paragraph.

Three ranking modes (see Retriever): keyword (BM25, the default), dense (vector embeddings from
embed.py) and hybrid (both merged). BM25 is the default because it scored best on the hold-out
questions in eval/; run `python -m scripts.rag_eval --compare` to re-check that on your data.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

import pandas as pd

TOKEN_RE = re.compile(r"[a-z]{2,}")
STOPWORDS = frozenset("""a an and are as at be by for from has have if in into is it its of on or
    our that the their there these this to was were will with we you your""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


# Words whose final "s" isn't a plural, where removing it would merge them with a different word
# ("news" with "new", "goods" with "good"). Words that only turn into nonsense ("series" -> "sery")
# are left alone: filings get the same treatment, so they still match each other.
NO_STEM = frozenset({"news", "goods", "securities", "sales", "customs"})
# "securities" (investments) vs "security" (cyber risk); "sales" (revenue) vs "sale" (of a
# business); "customs" (duties) vs "custom" (custom chips): plurals with a different meaning.


def stem(token: str) -> str:
    """Light plural folding so "risks" matches "risk" and "liabilities" matches "liability".
    Deliberately minimal: aggressive stemmers merge words a filing keeps distinct."""
    if token in NO_STEM:
        return token
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith(("ches", "shes", "sses", "xes")):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def terms(text: str) -> list[str]:
    return [stem(t) for t in tokenize(text)]


# Analyst shorthand -> the words filings actually use. Plain BM25 can't connect "capex" to
# "additions to property and equipment"; this list does. Expansion terms are added to the query at
# a lower weight than the user's own words, so they help recall without overriding the question.
# Keys and values are phrases; both are run through terms(), so plurals don't matter.
SYNONYMS: dict[str, list[str]] = {
    "capex": ["capital expenditures", "additions to property and equipment", "finance leases"],
    "capital spending": ["capital expenditures", "additions to property and equipment"],
    "backlog": ["remaining performance obligation", "unearned revenue", "contracted"],
    "buyback": ["repurchase", "share repurchase program"],
    "buy back": ["repurchase", "share repurchase program"],
    "bought back": ["repurchased", "share repurchase program"],
    "layoff": ["severance", "headcount", "workforce reduction", "restructuring"],
    "job cut": ["severance", "headcount", "workforce reduction"],
    "fx": ["foreign exchange", "foreign currency"],
    "currency": ["foreign exchange", "foreign currency"],
    "doj": ["department of justice"],
    "antitrust": ["competition law", "department of justice", "anticompetitive"],
    "eu": ["european commission", "european union"],
    "depreciated": ["useful lives", "depreciation"],
    "compute": ["datacenter capacity", "infrastructure capacity", "ai capacity"],
    "constrained": ["capacity constraints", "supply constraints"],
    "supplier": ["single source", "sole source", "limited number of suppliers"],
    "guidance": ["outlook", "we expect"],
    "margin": ["gross margin", "operating margin"],
    "china": ["greater china"],
    "lawsuit": ["litigation", "legal proceedings", "complaint"],
    "sued": ["litigation", "complaint", "lawsuit"],
    "tax dispute": ["notices of proposed adjustment", "irs", "audit"],
    # Not "notes": in filings "Note" is almost always a cross-reference ("see Note 10", "Notes to
    # Financial Statements"; 947 of 948 uses checked), so it pulled boilerplate into debt questions.
    "debt": ["borrowings", "commercial paper", "senior unsecured"],
    "dividend": ["dividends declared", "cash dividend"],
}
SYNONYM_WEIGHT = 0.5


def _phrase_terms(phrase: str) -> tuple[str, ...]:
    return tuple(stem(t) for t in TOKEN_RE.findall(phrase.lower()))   # keep stopwords for matching


_SYN = {_phrase_terms(k): v for k, v in SYNONYMS.items()}


# Words that shape a question but aren't its topic. Only removed from queries, never documents.
QUESTION_WORDS = frozenset("""how what which why when who whom whose did does do has had been about
    say said says tell any much many there they them company over""".split())


def _topic_only(question: str) -> str:
    """The question minus its time phrase ("changed over the last few quarters") and any period it
    names ("in fiscal 2022"). The time phrase decides how results are spread across filings, and
    the period decides which filings are searched (see Retriever.search); searching for either
    would rank any paragraph that says "quarter" or "fiscal" a lot above the actual topic.
    Every TEMPORAL_RE alternative carries its own word boundaries, so "exchange" (in "foreign
    exchange") or "revolving" no longer lose letters to the stems "chang" or "evolv"."""
    from copilot.analysis.periods import strip_period
    return TEMPORAL_RE.sub(" ", strip_period(question))


def expand_query(question: str, synonym_weight: float = SYNONYM_WEIGHT) -> dict[str, float]:
    """Query terms with weights: the question's own terms at 1.0, synonym-list terms at
    SYNONYM_WEIGHT (never lowering a term the user typed)."""
    question = _topic_only(question)
    # Checked before stemming too: "does" would otherwise stem to "doe" and slip through.
    weights = {stem(t): 1.0 for t in tokenize(question)
               if t not in QUESTION_WORDS and stem(t) not in QUESTION_WORDS}
    words = _phrase_terms(question)
    for key, expansions in _SYN.items():
        n = len(key)
        if any(words[i:i + n] == key for i in range(len(words) - n + 1)):
            for phrase in expansions:
                for t in terms(phrase):
                    weights.setdefault(t, synonym_weight)
    return weights


def query_parts(question: str, synonym_weight: float = SYNONYM_WEIGHT):
    """(own words {term: 1.0}, synonym groups, weight). Each group is one synonym-list entry that
    the question triggers, as its phrases' terms ("capex" -> [["capital", "expenditure"],
    ["addition", "property", "equipment"], ["finance", "lease"]]). A group is scored once, by its
    best-matching phrase (see BM25Index.scores_grouped), so a long expansion can't outweigh the
    question's own words. Terms the question already contains are left out of the phrases."""
    question = _topic_only(question)
    own = {stem(t): 1.0 for t in tokenize(question)
           if t not in QUESTION_WORDS and stem(t) not in QUESTION_WORDS}
    words = _phrase_terms(question)
    groups = []
    for key, expansions in _SYN.items():
        n = len(key)
        if any(words[i:i + n] == key for i in range(len(words) - n + 1)):
            phrases = [[t for t in terms(p) if t not in own] for p in expansions]
            phrases = [p for p in phrases if p]
            if phrases:
                groups.append(phrases)
    return own, groups, synonym_weight


@dataclass(frozen=True)
class Chunk:
    id: str
    ticker: str
    form: str
    report_date: pd.Timestamp
    section: str
    text: str
    accession_no: str
    scope: tuple = ()      # (("quarter", "stated"), ("ytd", "inherited")…): which period it discusses
    pages: tuple = ()      # transcript PDFs: (first page, last page) the passage comes from


SECTION_NAMES = {"call_remarks": "prepared remarks", "call_qa": "Q&A"}


def chunk_label(c: Chunk) -> str:
    """How a passage is named in answers and citations. Transcripts say so, and which part of
    the call (and PDF pages) a passage comes from: spoken remarks aren't a filing."""
    if c.form == "TRANSCRIPT":
        pages = ""
        if c.pages:
            pages = f", page {c.pages[0]}" if c.pages[0] == c.pages[1] else f", pages {c.pages[0]}-{c.pages[1]}"
        return (f"{c.ticker} earnings call transcript, quarter ending {pd.Timestamp(c.report_date):%Y-%m-%d}, "
                f"{SECTION_NAMES.get(c.section, c.section)}{pages}")
    return f"{c.ticker} {c.form}, period ending {pd.Timestamp(c.report_date):%Y-%m-%d}, {c.section}"


TRANSCRIPT_NOTE = ("Some excerpts are from earnings call transcripts: spoken remarks, each paragraph "
                   "starting with its speaker. Attribute them (\"the CFO said on the call\"), and treat "
                   "a sentence by an analyst as a question or claim by that analyst, never as a "
                   "statement by the company.")


# Which period a passage talks about. Inside a 10-Q, quarter and year-to-date text sit side by
# side; inside a 10-K, full-year and fourth-quarter text. The time window can only pick filings,
# so these tags let a quarter question prefer quarter passages (a boost, not a filter).
SCOPE_RES = {
    "quarter": re.compile(r"\b(?:three|3)[- ]months? ended|\bquarter ended|\b(?:first|second|third|fourth)"
                          r" (?:fiscal )?quarter|\bq[1-4]\b|\b(?:13|14|thirteen|fourteen)[- ]weeks? ended", re.I),
    "ytd": re.compile(r"\b(?:six|nine|6|9)[- ]months? ended|\b(?:26|39|twenty-six|thirty-nine)[- ]weeks? ended"
                      r"|\byear[- ]to[- ]date\b|\bfirst (?:half|six months|nine months)\b", re.I),
    "annual": re.compile(r"\b(?:fiscal )?year ended\b|\b(?:twelve|12) months ended\b|\b(?:52|53|fifty-two|fifty-three)"
                         r"[- ]weeks? ended\b|\bfull[- ]year\b|\b(?:for|in) (?:the )?fiscal (?:year )?(?:19|20)\d\d\b", re.I),
}


def detect_scope(text: str) -> set[str]:
    return {name for name, rx in SCOPE_RES.items() if rx.search(text)}


def _is_heading(text: str) -> bool:
    return len(text.split()) <= 14 and not re.search(r"[.!?:;]$", text.strip())


def paragraph_scopes(paras: list[str]) -> list[tuple[set, set]]:
    """(stated, inherited) scope per paragraph. A period heading ("Three Months Ended March 31,
    2025 Compared with…") sets the scope for the paragraphs below it, which usually don't repeat
    it; a paragraph naming its own period uses that, without changing the heading's scope."""
    out, current = [], set()
    for p in paras:
        own = detect_scope(p)
        if own and _is_heading(p):
            current = own
        out.append((own, set() if own else set(current)))
    return out


def _chunk_scope(scopes: list[tuple[set, set]]) -> tuple:
    stated = set().union(*(a for a, _ in scopes)) if scopes else set()
    inherited = set().union(*(b for _, b in scopes)) - stated if scopes else set()
    return tuple(sorted((n, "stated") for n in stated)) + tuple(sorted((n, "inherited") for n in inherited))


def build_chunks(sections: pd.DataFrame, window: int = 3, stride: int = 2) -> list[Chunk]:
    """Group consecutive paragraphs within a (filing, section) into overlapping windows.

    `sections` needs: accession_no, ticker, form, report_date, section, para_idx, text — one row
    per paragraph, e.g. from db.sections_for_rag. A window of several paragraphs (rather than one)
    keeps context together; overlap (stride < window) means a fact split across two paragraphs
    still lands fully inside at least one chunk.
    """
    chunks: list[Chunk] = []
    key = ["accession_no", "section"]
    for (accn, section), grp in sections.sort_values("para_idx").groupby(key, sort=False):
        paras = grp["text"].tolist()
        row0 = grp.iloc[0]
        if str(section).endswith("_tables"):
            # Each table part is self-contained (title, headings, units): one chunk each.
            for k, text in enumerate(paras):
                chunks.append(Chunk(f"{accn}:{section}:{k}", row0["ticker"], row0["form"], row0["report_date"],
                                    section, text, accn, _chunk_scope([(detect_scope(text), set())])))
            continue
        scopes = paragraph_scopes(paras)
        page_list = ([None if pd.isna(x) else int(x) for x in grp["page"]] if "page" in grp.columns
                     else [None] * len(paras))
        starts = list(range(0, max(1, len(paras) - window + 1), stride))
        if starts[-1] + window < len(paras):
            starts.append(len(paras) - window)       # last window ends on the last paragraph
        for start in starts:
            piece = paras[start:start + window]
            cid = f"{accn}:{section}:{start}"
            pg = [x for x in page_list[start:start + window] if x is not None]
            chunks.append(Chunk(cid, row0["ticker"], row0["form"], row0["report_date"], section,
                                " ".join(piece), accn, _chunk_scope(scopes[start:start + window]),
                                (min(pg), max(pg)) if pg else ()))
    return chunks


def question_scope(question: str) -> set[str]:
    """Which period scope a question asks about: a quarter, year to date, or a full year."""
    from copilot.analysis.periods import parse_time
    out = set()
    for r in parse_time(question).refs:
        k = r.kind
        if k == "fiscal":
            if not r.quarters:
                out.add("annual")
            elif re.search(r"half|\bh[12]\b|\b[12]h", r.text, re.I):
                out.add("ytd")
            else:
                out.add("quarter")
        elif k in ("qspan", "latest_q", "contains", "month_q", "holiday", "year_ago"):
            out.add("quarter")
        elif k == "ending":
            out.add({3: "quarter", 6: "ytd", 9: "ytd", 12: "annual"}.get(r.n, "quarter"))
        elif k == "ytd":
            out.add("ytd")
        elif k == "fiscal_rel":
            out.add("annual")
        elif k == "latest":
            out.add("annual" if r.form == "annual" else "quarter")
    return out


class BM25Index:
    """Standard Okapi BM25 over a fixed list of documents."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b

    def fit(self, docs: list[str]) -> "BM25Index":
        self.doc_tokens = [terms(d) for d in docs]
        self.doc_len = [len(t) for t in self.doc_tokens]
        self.n = len(docs)
        self.avgdl = (sum(self.doc_len) / self.n) if self.n else 0.0
        self.tf = [Counter(t) for t in self.doc_tokens]
        df = Counter()
        for t in self.doc_tokens:
            df.update(set(t))
        # BM25's idf with the +1 inside the log (as in Lucene): always positive, and small for terms
        # that appear in most chunks, so very common words count for little but never subtract.
        self.idf = {term: math.log((self.n - c + 0.5) / (c + 0.5) + 1) for term, c in df.items()}
        return self

    def scores(self, query: str | dict[str, float]) -> list[float]:
        """`query` is text, or {term: weight} from expand_query()."""
        q = query if isinstance(query, dict) else {t: 1.0 for t in terms(query)}
        out = [0.0] * self.n
        for i in range(self.n):
            dl = self.doc_len[i] or 1
            norm = 1 - self.b + self.b * dl / (self.avgdl or 1)
            for term, w in q.items():
                tf = self.tf[i].get(term, 0)
                if tf == 0:
                    continue
                idf = self.idf.get(term, 0.0)
                out[i] += w * idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        return out

    def _contrib(self, i: int, term: str, norm: float) -> float:
        tf = self.tf[i].get(term, 0)
        if tf == 0:
            return 0.0
        return self.idf.get(term, 0.0) * tf * (self.k1 + 1) / (tf + self.k1 * norm)

    def scores_grouped(self, own: dict[str, float], groups, weight: float) -> list[float]:
        """Own words scored as usual. Each synonym group adds `weight` x its best phrase's score,
        a phrase scoring the average contribution of its words (missing words count 0), so a
        full phrase match ("capital expenditures") counts like one matching word, a stray word
        from it much less, and the whole group never more than one word at `weight`."""
        out = [0.0] * self.n
        for i in range(self.n):
            norm = 1 - self.b + self.b * (self.doc_len[i] or 1) / (self.avgdl or 1)
            score = sum(w * self._contrib(i, t, norm) for t, w in own.items())
            for phrases in groups:
                best = max(sum(self._contrib(i, t, norm) for t in p) / len(p) for p in phrases)
                score += weight * best
            out[i] = score
        return out

    def search_grouped(self, own, groups, weight, top_k: int = 8) -> list[tuple[int, float]]:
        scored = [(i, s) for i, s in enumerate(self.scores_grouped(own, groups, weight)) if s > 0]
        scored.sort(key=lambda x: -x[1])
        return scored[:top_k]

    def search(self, query: str | dict[str, float], top_k: int = 8) -> list[tuple[int, float]]:
        scored = [(i, s) for i, s in enumerate(self.scores(query)) if s > 0]
        scored.sort(key=lambda x: -x[1])
        return scored[:top_k]


# Phrases that mean "how did this change over time". Each alternative has word boundaries: bare
# stems used to match inside other words ("exchange" contains "chang", "revolving" contains
# "evolv"), which wrongly deleted those words from the search and spread the results. Longer
# phrases come first, so "over the last few quarters" is removed whole, not just "last few quarters".
_N = r"(?:\d+|two|three|four|five|six|seven|eight|nine|ten|twelve)"
TEMPORAL_RE = re.compile(
    r"\bover (?:the |a )?(?:(?:last|past|previous|recent|prior) )?(?:(?:few|several|couple(?: of)?|number of|"
    + _N + r") )+(?:fiscal )?(?:quarters|years|periods)\b"
    r"|\bover (?:the )?(?:last|past|previous|prior) (?:fiscal )?(?:year|quarter)\b"
    r"|\b(?:in |during )?(?:the )?(?:last|past|previous|recent|prior) (?:(?:few|several|couple(?: of)?|"
    r"number of|" + _N + r") )+(?:fiscal )?(?:quarters|years|periods)\b"
    r"|\bin recent (?:quarters|years|periods|filings)\b"
    r"|\bover time\b|\bover the years\b"
    r"|\bchang(?:e|ed|es|ing)\b|\bevol(?:ve|ved|ves|ving|ution)\b|\btrend(?:s|ed|ing)?\b"
    r"|\bhistor(?:y|ical|ically)\b"
    r"|\b(?:year|quarter)[- ](?:over|on)[- ](?:year|quarter)\b|\byoy\b|\bqoq\b|\bsequential(?:ly)?\b"
    r"|\bacross (?:the )?(?:filings|years|quarters|periods)\b|\b(?:each|every) (?:year|quarter)\b"
    r"|\bcompared? (?:to|with) (?:the )?(?:last|prior|previous|a) (?:year|quarter|period)(?: ago)?\b"
    r"|\b(?:vs\.?|versus) (?:the )?(?:last|prior|previous) (?:year|quarter)\b"
    r"|\bsince \d{4}\b", re.I)
NEAR_DUPLICATE = 0.85      # token-set overlap above which two chunks say the same thing


SPAN_EXAMPLES = ("over the last 4 quarters", "since fiscal 2023", "from Q1 to Q3 fiscal 2025",
                 "compared with a year ago", "between 2022 and 2025")


def span_problem(question: str) -> str:
    """Rule for change questions: they must say over what period. Returns "" if the question is
    fine, or a message saying what to add. A question with a change word ("changed", "trend",
    "over time") but no period would otherwise search every filing, and an event ("since the
    pandemic") can't be dated by rules. Requiring the span is clearer than guessing one."""
    from copilot.analysis.periods import parse_time
    p = parse_time(question)
    if p.refs:
        return ""
    examples = ", ".join(f'"{e}"' for e in SPAN_EXAMPLES[:4])
    if p.event:
        return (f'"{p.event}" refers to an event, which can\'t be dated automatically. Give the period '
                f"as a date or fiscal period instead, for example: {examples}.")
    if TEMPORAL_RE.search(question):
        return f"This asks how something changed, but not over what period. Add one, for example: {examples}."
    return ""


def is_temporal(question: str) -> bool:
    """Questions about change need passages from several filings, not the 8 best from one. Naming
    a span of years ("since 2022", "between 2021 and 2023") counts too."""
    from copilot.analysis.periods import parse_time
    return bool(TEMPORAL_RE.search(question)) or parse_time(question).spread


def _overlap(a: set, b: set) -> float:
    return len(a & b) / max(1, min(len(a), len(b)))


MODES = ("bm25", "dense", "hybrid")


def default_search() -> tuple[str, str | None]:
    """(mode, embedder) used by scripts.ask and the agent: hybrid search with the neural model,
    which found 11 of 12 hold-out answers against BM25's 9 (confirm on more questions with
    scripts.rag_eval --compare --embedder st). Falls back to BM25 if sentence-transformers isn't
    installed. COPILOT_RETRIEVAL (bm25, dense or hybrid) overrides."""
    import os
    from copilot.analysis.embed import neural_available
    mode = os.getenv("COPILOT_RETRIEVAL", "hybrid").strip().lower()
    if mode not in MODES:
        mode = "hybrid"
    if mode == "bm25" or not neural_available():
        return "bm25", None
    return mode, "st"
RRF_K = 60                 # reciprocal rank fusion constant (the standard value from the literature)
RERANK_TOP = 50            # candidates re-ordered by the cross-encoder, when one is used


class Retriever:
    """Ranks one fixed set of chunks against many questions. Build it once per corpus: the BM25
    index and (for dense/hybrid) the passage embeddings are computed here, not per question.

      bm25    keyword search with plural folding and the analyst synonym list
      dense   vector search: cosine similarity between question and passage embeddings
      hybrid  both, merged by reciprocal rank fusion: a passage scores 1/(60 + rank) in each list.
              Ranks rather than raw scores are merged because BM25 scores and cosine
              similarities are on unrelated scales.

    After ranking, every mode gets the same two clean-up steps, both aimed at getting more
    distinct evidence into top_k slots:
      * near-duplicates are dropped. 10-Qs repeat the same risk paragraphs every quarter; without
        this, one boilerplate paragraph can fill half the slots. The newest copy is kept, since the
        oldest is the one most likely to have changed since.
      * for questions about change over time, no single filing may take more than its share of
        slots, so the answer can actually see the earlier and later versions.
    """

    def __init__(self, chunks: list[Chunk], mode: str = "bm25", embedder=None, anchor=None,
                 k1: float = 1.5, b: float = 0.75, synonym_weight: float = SYNONYM_WEIGHT,
                 spread_share: int = 4, fill_short_windows: bool = False,
                 synonym_mode: str = "phrase", spread_mode: str = "points", reranker=None,
                 scope_boost: float = 1.3, inherited_boost: float = 1.15):
        """`anchor` is the as-of moment that relative phrases ("last quarter") count back from;
        None means now. The rest are tunable (scripts.rag_tune); defaults are the current settings:
          k1, b              BM25: how fast repeated mentions stop counting; how much long passages
                             are scored down
          synonym_weight     weight of synonym-list words (the question's own words are 1.0)
          spread_share       change questions: each filing gets at most top_k / spread_share slots
          fill_short_windows change questions: if the window has few filings, raise that limit so
                             the slots can still be filled (2 filings, 8 slots: 4 each, not 2)
          synonym_mode       "phrase": each synonym entry scored once, by its best phrase;
                             "word": every synonym word separately (the older behaviour)
          spread_mode        change questions: "points" plans time points (each period gets an
                             equal share of slots; the first and last are always included);
                             "per_filing" is the older per-filing limit (spread_share, fill_...)
          reranker           optional cross-encoder that re-orders the top 50 before clean-up
          scope_boost, inherited_boost
                             score multipliers for passages whose period scope (quarter, year to
                             date, full year) matches the question's, stated in the passage or
                             carried from a heading above it"""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
        self.chunks, self.mode, self.anchor = chunks, mode, anchor
        self.synonym_weight, self.spread_share, self.fill_short_windows = synonym_weight, spread_share, fill_short_windows
        self.synonym_mode, self.spread_mode, self.reranker = synonym_mode, spread_mode, reranker
        self.scope_boost, self.inherited_boost = scope_boost, inherited_boost
        self.bm25 = BM25Index(k1, b).fit([c.text for c in chunks])
        self._newness = [pd.Timestamp(c.report_date).value for c in chunks]
        self.embedder = None
        if mode != "bm25" and chunks:
            from copilot.analysis.embed import LSAEmbedder
            self.embedder = (embedder or LSAEmbedder()).fit([c.text for c in chunks])

    def _ranked(self, scored: list[tuple[int, float]]) -> list[tuple[int, float]]:
        # Among equally-scored copies, newest first.
        return sorted(scored, key=lambda h: (-round(h[1], 6), -self._newness[h[0]]))

    def _bm25(self, question: str, n: int) -> list[tuple[int, float]]:
        if self.synonym_mode == "word":
            return self._ranked(self.bm25.search(expand_query(question, self.synonym_weight), n))
        return self._ranked(self.bm25.search_grouped(*query_parts(question, self.synonym_weight), top_k=n))

    def _dense(self, question: str, n: int) -> list[tuple[int, float]]:
        import numpy as np
        sims = self.embedder.similarities(_topic_only(question))
        top = np.argsort(-sims)[:n]
        return self._ranked([(int(i), float(sims[i])) for i in top if sims[i] > 0])

    def candidates(self, question: str, n: int) -> list[tuple[int, float]]:
        if self.mode == "bm25":
            return self._bm25(question, n)
        if self.mode == "dense":
            return self._dense(question, n)
        fused: dict[int, float] = {}
        for ranked in (self._bm25(question, n), self._dense(question, n)):
            for rank, (i, _score) in enumerate(ranked):
                fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + rank + 1)
        return self._ranked(list(fused.items()))[:n]

    def search(self, question: str, top_k: int = 8, temporal: bool | None = None,
               period_filter: bool = True) -> list[tuple[Chunk, float]]:
        return self.search_with_period(question, top_k, temporal, period_filter)[0]

    def search_with_period(self, question: str, top_k: int = 8, temporal: bool | None = None,
                           period_filter: bool = True):
        """Like search(), plus the PeriodFilter describing the time window that was searched.
        Every question gets one (see periods.resolve): the period it names, a relative phrase
        counted back from the anchor, or a stated default. period_filter=False searches every
        chunk, the behavior before time windows (used by rag_eval for before/after comparisons)."""
        if not self.chunks:
            return [], None
        pf, allowed = None, None
        if period_filter:
            from copilot.analysis.periods import resolve
            pf = resolve(self.chunks, question, self.anchor, temporal=bool(TEMPORAL_RE.search(question)))
            if pf.matched and len(pf.kept) < len(self.chunks):
                ids = {c.id for c in pf.kept}
                allowed = {i for i, c in enumerate(self.chunks) if c.id in ids}
        if temporal is None:
            temporal = is_temporal(question) or bool(pf and pf.spread)
        if allowed is None:
            pool = self.candidates(question, top_k * 8)
        else:
            # Rank everything, then keep the window's chunks: a top-64 cut taken first could
            # leave almost nothing from the window.
            pool = [h for h in self.candidates(question, len(self.chunks)) if h[0] in allowed][:top_k * 8]
        wanted = question_scope(question)
        if wanted and pool:
            def boost(i):
                tags = dict(self.chunks[i].scope)
                if any(tags.get(w) == "stated" for w in wanted):
                    return self.scope_boost
                return self.inherited_boost if any(w in tags for w in wanted) else 1.0
            pool = sorted(((i, sc * boost(i)) for i, sc in pool), key=lambda h: -h[1])
        if self.reranker is not None and pool:
            from copilot.analysis.periods import strip_period
            head = pool[:RERANK_TOP]
            scores = self.reranker.score(TEMPORAL_RE.sub(" ", strip_period(question)).strip(),
                                         [self.chunks[i].text for i, _ in head])
            pool = sorted(zip([i for i, _ in head], scores), key=lambda h: -h[1]) + pool[RERANK_TOP:]
        n_filings = len({c.accession_no for c in pf.kept}) if (pf and pf.matched) else None
        return self._clean(pool, question, top_k, temporal, n_filings), pf

    def _is_copy(self, i: int, kept: list[int], same_filing_only: bool) -> bool:
        t = set(self.bm25.doc_tokens[i])
        return any(_overlap(t, set(self.bm25.doc_tokens[j])) >= NEAR_DUPLICATE
                   and (not same_filing_only or self.chunks[j].accession_no == self.chunks[i].accession_no)
                   for j in kept)

    def _by_time_points(self, pool, top_k: int) -> list[tuple[Chunk, float]]:
        """Change questions: share the slots out by period. Each period (a quarter's 10-Q and its
        earnings release are one period) gets an equal share; with more periods than slots, the
        first, the last and evenly spaced ones between are used, so the start of the span can't
        be crowded out by later filings. Each period first gets its best passage, preferring one
        that isn't a copy of a passage already kept when a nearly-as-good alternative exists;
        then the remaining slots are filled by score. The result is in time order."""
        from copilot.analysis.periods import nominal_end
        period_of = {i: nominal_end(self.chunks[i].report_date) for i, _ in pool}
        periods = sorted(set(period_of.values()))
        if not periods:
            return []
        if len(periods) > top_k:
            idx = sorted({round(k * (len(periods) - 1) / (top_k - 1)) for k in range(top_k)}) if top_k > 1 else [len(periods) - 1]
            periods = [periods[k] for k in idx]
        chosen = set(periods)
        share = -(-top_k // len(periods))
        score = dict(pool)
        kept: list[int] = []
        count = {p: 0 for p in periods}
        for p in periods:                                   # round 1: every period gets one
            options = [i for i, _ in pool if period_of[i] == p and not self._is_copy(i, kept, True)]
            if not options:
                continue
            best = options[0]
            fresh = [i for i in options if not self._is_copy(i, kept, False)]
            if fresh and score[fresh[0]] >= 0.8 * score[best]:
                best = fresh[0]
            kept.append(best)
            count[p] += 1
        for i, _ in pool:                                   # then fill by score, up to each share
            if len(kept) >= top_k:
                break
            p = period_of[i]
            if p not in chosen or i in kept or count[p] >= share or self._is_copy(i, kept, True):
                continue
            kept.append(i)
            count[p] += 1
        kept.sort(key=lambda i: (period_of[i], -score[i]))
        return [(self.chunks[i], score[i]) for i in kept]

    def _clean(self, pool, question: str, top_k: int, temporal: bool | None,
               n_filings: int | None = None) -> list[tuple[Chunk, float]]:
        temporal = is_temporal(question) if temporal is None else temporal
        if temporal and self.spread_mode == "points":
            return self._by_time_points(pool, top_k)
        per_filing_cap = max(1, -(-top_k // self.spread_share)) if temporal else top_k
        if temporal and self.fill_short_windows and n_filings:
            per_filing_cap = max(per_filing_cap, -(-top_k // n_filings))
        kept, kept_terms, per_filing = [], [], {}
        for i, score in pool:
            c = self.chunks[i]
            t = set(self.bm25.doc_tokens[i])
            # Over time, the same paragraph in two different years is evidence (it didn't change),
            # so only copies within one filing count as duplicates.
            if any(_overlap(t, kt) >= NEAR_DUPLICATE and (not temporal or ka == c.accession_no)
                   for kt, ka in kept_terms):
                continue
            if per_filing.get(c.accession_no, 0) >= per_filing_cap:
                continue
            kept.append((c, score)); kept_terms.append((t, c.accession_no))
            per_filing[c.accession_no] = per_filing.get(c.accession_no, 0) + 1
            if len(kept) == top_k:
                break
        return kept


def retrieve(chunks: list[Chunk], question: str, top_k: int = 8, temporal: bool | None = None,
             mode: str = "bm25", embedder=None) -> list[tuple[Chunk, float]]:
    """One-off search. For many questions over the same chunks, build a Retriever once instead."""
    if not chunks:
        return []
    return Retriever(chunks, mode, embedder).search(question, top_k, temporal)
