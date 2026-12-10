import pandas as pd
import pytest

from copilot.analysis.rag import BM25Index, build_chunks, retrieve, tokenize


def test_tokenize_drops_stopwords_keeps_short_real_words():
    assert tokenize("The AI is a risk to our business, and it may grow.") == \
        ["ai", "risk", "business", "may", "grow"]

def test_tokenize_drops_single_letters():
    assert tokenize("a b I x AI risk") == ["ai", "risk"]


def test_bm25_ranks_relevant_doc_above_irrelevant():
    docs = [
        "Our datacenter capital expenditures increased significantly due to AI infrastructure buildout.",
        "We sell consumer hardware including keyboards and mice through retail partners.",
        "AI capital spending on datacenters and infrastructure continues to rise across the industry.",
    ]
    idx = BM25Index().fit(docs)
    hits = idx.search("AI datacenter capital spending", top_k=3)
    ranked = [i for i, _ in hits]
    assert ranked[0] in (0, 2) and 1 not in ranked[:2]           # the two AI docs beat the unrelated one


def test_bm25_term_not_in_corpus_scores_zero():
    idx = BM25Index().fit(["revenue grew this quarter"])
    assert idx.scores("zebra") == [0.0]


def _sections(rows):
    return pd.DataFrame(rows, columns=["accession_no", "ticker", "form", "report_date", "section", "para_idx", "text"])


def test_build_chunks_windows_and_overlaps():
    rows = [("a1", "MSFT", "10-K", pd.Timestamp("2026-06-30"), "risk_factors", i, f"paragraph {i} about risk")
            for i in range(7)]
    chunks = build_chunks(_sections(rows), window=3, stride=2)
    assert all(c.accession_no == "a1" and c.section == "risk_factors" for c in chunks)
    assert "paragraph 0" in chunks[0].text and "paragraph 2" in chunks[0].text
    assert chunks[-1].text.endswith("paragraph 6 about risk")     # last window reaches the end
    # stride < window: consecutive chunks share at least one paragraph
    assert "paragraph 2" in chunks[0].text and "paragraph 2" in chunks[1].text


def test_build_chunks_separates_filings_and_sections():
    rows = [("a1", "MSFT", "10-K", pd.Timestamp("2025-06-30"), "risk_factors", 0, "old risk text"),
            ("a2", "MSFT", "10-K", pd.Timestamp("2026-06-30"), "risk_factors", 0, "new risk text"),
            ("a2", "MSFT", "10-K", pd.Timestamp("2026-06-30"), "mdna", 0, "new mdna text")]
    chunks = build_chunks(_sections(rows), window=3, stride=2)
    assert {(c.accession_no, c.section) for c in chunks} == {("a1", "risk_factors"), ("a2", "risk_factors"), ("a2", "mdna")}


def test_retrieve_finds_the_matching_chunk():
    rows = [("a1", "MSFT", "10-K", pd.Timestamp("2026-06-30"), "risk_factors", 0,
             "Our datacenter capital expenditures for AI infrastructure have increased substantially."),
            ("a1", "MSFT", "10-K", pd.Timestamp("2026-06-30"), "risk_factors", 1,
             "We face competition from other providers of consumer gaming hardware.")]
    chunks = build_chunks(_sections(rows), window=1, stride=1)
    hits = retrieve(chunks, "How has AI capital spending changed?", top_k=1)
    assert "capital expenditures for AI" in hits[0][0].text


def test_empty_corpus_returns_no_hits():
    assert retrieve([], "anything", top_k=5) == []


def test_every_paragraph_lands_in_some_chunk():
    """Regression: with 6 paragraphs (window 3, stride 2) the old loop made windows 0-2 and 2-4,
    then stopped, so paragraph 5 was never indexed or searchable."""
    import pandas as pd
    from copilot.analysis.rag import build_chunks
    for n in range(1, 12):
        df = pd.DataFrame({"accession_no": "a", "ticker": "T", "form": "10-K",
                           "report_date": pd.Timestamp("2025-06-30"), "section": "risk_factors",
                           "para_idx": range(n), "text": [f"para{i}word" for i in range(n)]})
        covered = " ".join(c.text for c in build_chunks(df))
        missing = [i for i in range(n) if f"para{i}word" not in covered]
        assert not missing, f"{n} paragraphs: never indexed {missing}"


def test_stem_folds_plurals_but_not_words_that_end_in_s():
    from copilot.analysis.rag import stem
    assert [stem(w) for w in ["risks", "liabilities", "matches", "business", "status", "basis"]] == \
        ["risk", "liability", "match", "business", "status", "basis"]


def test_synonyms_bridge_analyst_words_to_filing_words():
    from copilot.analysis.rag import SYNONYM_WEIGHT, expand_query
    w = expand_query("How much are they spending on capex?")
    assert w["capex"] == 1.0 and w["expenditure"] == SYNONYM_WEIGHT     # user's word outranks the expansion
    assert "how" not in w and "they" not in w                            # question words aren't the topic
    assert "repurchase" in expand_query("Did they buy back stock?")      # two-word phrases match too


def test_time_phrase_is_not_searched_but_marks_the_question_temporal():
    from copilot.analysis.rag import expand_query, is_temporal
    q = "How has the OpenAI relationship changed over the last few quarters?"
    assert is_temporal(q) and not is_temporal("What is the relationship with OpenAI?")
    assert set(expand_query(q)) == {"openai", "relationship"}


def _chunk(cid, accn, date, text):
    import pandas as pd
    from copilot.analysis.rag import Chunk
    return Chunk(cid, "T", "10-Q", pd.Timestamp(date), "risk_factors", text, accn)


BOILER = "Competition in cloud services is intense and pricing pressure may reduce our margins."


def test_duplicate_boilerplate_does_not_fill_the_slots():
    from copilot.analysis.rag import retrieve
    copies = [_chunk(f"q{i}", f"q{i}", f"2025-0{i}-28", BOILER) for i in range(1, 6)]
    other = _chunk("x", "q5", "2025-05-28", "New pricing pressure from a competitor's cloud services launch.")
    hits = retrieve(copies + [other], "cloud pricing pressure", top_k=3, temporal=False)
    texts = [c.text for c, _ in hits]
    assert texts.count(BOILER) == 1 and other.text in texts
    assert [c for c, _ in hits if c.text == BOILER][0].report_date.month == 5   # newest copy kept


def test_over_time_questions_keep_each_years_copy_and_spread_across_filings():
    from copilot.analysis.rag import retrieve
    many = [_chunk(f"new{i}", "newest", "2026-03-31", f"Cloud pricing pressure item {i} cloud pricing.")
            for i in range(6)]
    old = [_chunk(f"y{y}", f"f{y}", f"{y}-03-31", BOILER) for y in (2023, 2024, 2025)]
    hits = retrieve(many + old, "How has cloud pricing pressure changed over time?", top_k=4)
    filings = [c.accession_no for c, _ in hits]
    assert filings.count("newest") <= 1                                  # one filing can't take every slot
    assert sum(c.text == BOILER for c, _ in hits) >= 2                   # same text, different years: kept


# --- Vector and hybrid retrieval ----------------------------------------------------------------

class FakeSentenceModel:
    """Stands in for sentence-transformers: 'meaning' = which of a few topics a text mentions."""
    TOPICS = [("capex", "capital", "equipment", "datacenter"), ("lawsuit", "litigation", "court"),
              ("currency", "exchange", "fx", "dollar")]

    def __init__(self):
        self.encoded = 0

    def encode(self, texts, **kw):
        import numpy as np
        self.encoded += len(texts)
        return np.array([[sum(w in t.lower() for w in topic) + 0.01 for topic in self.TOPICS]
                         for t in texts], dtype=float)


def _corpus():
    return [_chunk("a", "f1", "2025-06-30", "We increased capital spending on datacenter equipment."),
            _chunk("b", "f1", "2025-06-30", "A court ruled on the pending litigation against us."),
            _chunk("c", "f1", "2025-06-30", "A stronger dollar reduced reported revenue through exchange rates.")]


def test_dense_mode_finds_by_meaning_with_no_shared_words(tmp_path):
    from copilot.analysis.embed import SentenceTransformerEmbedder
    from copilot.analysis.rag import Retriever
    emb = SentenceTransformerEmbedder("fake/model", cache_dir=tmp_path, model=FakeSentenceModel())
    hits = Retriever(_corpus(), "dense", emb).search("How exposed are they to FX?", top_k=1)
    assert hits[0][0].id == "c"            # "FX" shares no word with the passage; the vectors connect them


def test_embeddings_are_cached_so_each_passage_is_embedded_once(tmp_path):
    from copilot.analysis.embed import SentenceTransformerEmbedder
    model = FakeSentenceModel()
    SentenceTransformerEmbedder("fake/model", cache_dir=tmp_path, model=model).fit([c.text for c in _corpus()])
    assert model.encoded == 3
    again = FakeSentenceModel()
    SentenceTransformerEmbedder("fake/model", cache_dir=tmp_path, model=again).fit([c.text for c in _corpus()])
    assert again.encoded == 0               # second run reads the cache from disk


def test_hybrid_merges_both_rankings(tmp_path):
    from copilot.analysis.embed import SentenceTransformerEmbedder
    from copilot.analysis.rag import Retriever
    emb = SentenceTransformerEmbedder("fake/model", cache_dir=tmp_path, model=FakeSentenceModel())
    r = Retriever(_corpus(), "hybrid", emb)
    ids = [c.id for c, _ in r.search("currency exposure", top_k=3)]
    assert ids[0] == "c" and len(ids) == len(set(ids))   # agreed winner first, no passage listed twice


def test_lsa_dense_mode_runs_offline_and_unknown_mode_is_rejected():
    import pytest as _pytest
    from copilot.analysis.rag import Retriever
    docs = _corpus() + [_chunk(f"x{i}", "f2", "2025-03-31", f"Capital equipment purchases for datacenter item {i}.")
                        for i in range(4)]
    hits = Retriever(docs, "dense").search("datacenter capital equipment", top_k=2)
    assert hits and all("datacenter" in c.text.lower() for c, _ in hits)
    with _pytest.raises(ValueError):
        Retriever(docs, "semantic-magic")


def test_build_chunks_never_cross_sections_even_with_shuffled_rows():
    """Stronger than the test above: several paragraphs per section, so a window COULD cross a
    boundary if grouping were wrong, and rows arrive in mixed order, as a database may return them."""
    import random
    rows = [(accn, "MSFT", "10-K", pd.Timestamp("2025-06-30"), sec, i, f"[{accn}|{sec}|{i}]")
            for accn in ("k1", "k2") for sec in ("risk_factors", "mdna") for i in range(7)]
    random.Random(0).shuffle(rows)
    chunks = build_chunks(_sections(rows), window=3, stride=2)
    for c in chunks:
        parts = [p.strip("[]").split("|") for p in c.text.split()]
        assert {(a, s) for a, s, _ in parts} == {(c.accession_no, c.section)}   # one filing, one section
        idx = [int(i) for _, _, i in parts]
        assert idx == list(range(idx[0], idx[0] + len(idx)))                    # consecutive, in order
    covered = {(c.accession_no, c.section, p) for c in chunks for p in c.text.split()}
    assert len(covered) == 28                                                   # every paragraph used
