"""Vector (dense) embeddings for retrieval. Two interchangeable backends:

  lsa   Latent semantic analysis: TF-IDF followed by SVD, learned from the filings themselves.
        No download, no API, deterministic. Words that keep appearing in the same passages end up
        close together, so "capex" can land near "property and equipment" without a synonym list.
  st    A neural sentence-embedding model run locally with sentence-transformers (default
        BAAI/bge-small-en-v1.5, about 130 MB, downloaded once from Hugging Face). Usually stronger
        on meaning; needs `pip install sentence-transformers`. Embeddings are cached on disk, so
        each passage is embedded once, ever.

Both return L2-normalised rows, so cosine similarity is a dot product.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np


def _normalise(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(norms == 0, 1, norms)


class LSAEmbedder:
    name = "lsa"

    def __init__(self, dims: int = 256):
        self.dims = dims

    def fit(self, texts: list[str]) -> "LSAEmbedder":
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        from copilot.analysis.rag import terms           # same tokens and plural folding as BM25
        self.vec = TfidfVectorizer(tokenizer=terms, lowercase=False, token_pattern=None,
                                   sublinear_tf=True, min_df=2, ngram_range=(1, 2), max_features=60_000)
        x = self.vec.fit_transform(texts)
        k = max(2, min(self.dims, x.shape[1] - 1, x.shape[0] - 1))
        self.svd = TruncatedSVD(n_components=k, random_state=0)
        self.doc_vectors = _normalise(self.svd.fit_transform(x))
        return self

    def encode_query(self, text: str) -> np.ndarray:
        return _normalise(self.svd.transform(self.vec.transform([text])))[0]

    def similarities(self, question: str) -> np.ndarray:
        """Cosine similarity of the question with every passage."""
        return self.doc_vectors @ self.encode_query(question)


_MODELS: dict = {}          # one loaded model per name, shared by every company's embedder
SAVE_EVERY = 4096           # passages encoded between cache saves, so an interruption loses little
# bge-small reads at most 512 tokens and silently drops the rest; filing text runs ~1.3-1.5 tokens
# per word, so a passage longer than PIECE_WORDS is embedded as overlapping pieces, and scored by
# its best-matching piece. Nothing in a long passage is then invisible to dense search.
PIECE_WORDS, PIECE_OVERLAP = 300, 60


def split_pieces(text: str, size: int = PIECE_WORDS, overlap: int = PIECE_OVERLAP) -> list[str]:
    words = text.split()
    if len(words) <= size:
        return [text]
    step = size - overlap
    starts = list(range(0, len(words) - overlap, step))
    return [" ".join(words[s:s + size]) for s in starts]


class SentenceTransformerEmbedder:
    name = "st"
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "   # what bge expects

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", cache_dir: Path | None = None,
                 model=None):
        self.model_name = model_name
        self._model = model                               # tests pass a fake; real one loads lazily
        if cache_dir is None:
            from copilot import config
            cache_dir = config.STORE_DIR / "embeddings"
        self.cache_path = Path(cache_dir) / (model_name.replace("/", "__") + ".npz")

    @property
    def model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:
                raise RuntimeError("Neural embeddings need: pip install sentence-transformers") from e
            # Load each model once and share it: a copy per company kept every copy in memory,
            # which on a laptop ran out of RAM and slowed encoding about 100-fold.
            if self.model_name not in _MODELS:
                _MODELS[self.model_name] = SentenceTransformer(self.model_name)
            self._model = _MODELS[self.model_name]
        return self._model

    def _encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, batch_size=32, normalize_embeddings=True,
                                            show_progress_bar=len(texts) > 200), dtype=np.float32)

    def fit(self, texts: list[str]) -> "SentenceTransformerEmbedder":
        # Every passage becomes one or more pieces; owner[j] is the passage piece j belongs to.
        pieces, owner = [], []
        for i, t in enumerate(texts):
            for p in split_pieces(t):
                pieces.append(p)
                owner.append(i)
        self.n_passages, self.owner = len(texts), np.array(owner, dtype=int)
        texts = pieces
        keys = [hashlib.sha1(t.encode()).hexdigest() for t in texts]
        cache: dict[str, np.ndarray] = {}
        if self.cache_path.exists():
            with np.load(self.cache_path) as z:
                cache = {k: z[k] for k in z.files}
        missing = sorted({k for k in keys if k not in cache})
        if missing:
            todo = {k: t for k, t in zip(keys, texts) if k in set(missing)}
            order = list(todo)
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            for i in range(0, len(order), SAVE_EVERY):      # save as it goes, not only at the end
                part = order[i:i + SAVE_EVERY]
                if len(order) > SAVE_EVERY:
                    print(f"  encoding passages {i + 1:,}-{i + len(part):,} of {len(order):,}", flush=True)
                for k, v in zip(part, self._encode([todo[k] for k in part])):
                    cache[k] = v
                np.savez(self.cache_path, **cache)
        self.doc_vectors = _normalise(np.stack([cache[k] for k in keys]))
        return self

    def encode_query(self, text: str) -> np.ndarray:
        return _normalise(self._encode([self.QUERY_PREFIX + text]))[0]

    def similarities(self, question: str) -> np.ndarray:
        """Each passage's similarity: that of its best-matching piece."""
        piece_sims = self.doc_vectors @ self.encode_query(question)
        out = np.full(self.n_passages, -1.0)
        np.maximum.at(out, self.owner, piece_sims)
        return out


class CrossEncoderReranker:
    """Re-orders candidate passages by reading the question and each passage together, which
    judges relevance much better than comparing separate vectors, at the cost of one model pass
    per passage. Used on the top 50 only. Off by default until measured (rag_eval --rerank)."""

    MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"     # ~90 MB, runs on a laptop

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or self.MODEL
        self._model = None

    def score(self, question: str, passages: list[str]) -> list[float]:
        if self._model is None:
            from sentence_transformers import CrossEncoder
            if self.model_name not in _MODELS:
                _MODELS[self.model_name] = CrossEncoder(self.model_name, max_length=512)
            self._model = _MODELS[self.model_name]
        return [float(x) for x in self._model.predict([(question, p) for p in passages])]


def neural_available() -> bool:
    try:
        import sentence_transformers  # noqa: F401
        return True
    except ImportError:
        return False


def make_embedder(kind: str):
    if kind == "lsa":
        return LSAEmbedder()
    if kind == "st":
        return SentenceTransformerEmbedder()
    raise ValueError(f"Unknown embedder {kind!r}: use 'lsa' or 'st'")
