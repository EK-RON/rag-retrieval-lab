"""Embeddings — pluggable, with a backend that needs no model download.

Two backends behind one interface:

* **lsa** (default) — TF-IDF followed by truncated SVD, i.e. latent semantic
  analysis. It is a genuine dense representation: documents about the same
  topic land near each other even when they share no vocabulary. It is not a
  transformer and this module does not pretend otherwise.
* **sentence-transformers** — a real neural encoder, used when the library and
  its weights are available.

Why bother with the local one? Because it makes the entire system runnable,
testable and evaluable with no model download, no GPU and no API key. That is
what lets CI run the real pipeline instead of a mock, and it is what lets the
chunking comparison in this repository be re-run by anyone in under a minute.

The retrieval evaluation is backend-agnostic: swap the encoder, re-run the same
harness, and see whether the numbers move. That is the point of the interface.
"""

from __future__ import annotations

import logging

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer

from src import config

logger = logging.getLogger(__name__)


class Embedder:
    """Interface: fit on a corpus, then encode anything."""

    name = "base"
    dimension = 0

    def fit(self, texts: list) -> "Embedder":
        raise NotImplementedError

    def encode(self, texts: list) -> np.ndarray:
        raise NotImplementedError

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]


class LSAEmbedder(Embedder):
    """TF-IDF -> truncated SVD -> L2 normalise.

    The SVD step is what makes this more than keyword matching: it projects
    the sparse term space onto the directions of greatest co-occurrence, so
    "docstring" and "documentation string" end up close without any lexical
    overlap. Vectors are L2-normalised, which makes cosine similarity a plain
    dot product.
    """

    name = "lsa"

    def __init__(self, dimension: int = config.EMBEDDING_DIM,
                 random_state: int = config.RANDOM_STATE):
        self.dimension = dimension
        self.random_state = random_state
        self.pipeline_ = None

    def fit(self, texts: list) -> "LSAEmbedder":
        # A component count above the corpus rank is meaningless, so cap it.
        components = min(self.dimension, max(2, len(texts) - 1))
        self.pipeline_ = make_pipeline(
            TfidfVectorizer(
                lowercase=True, sublinear_tf=True,
                min_df=2, max_df=0.6, stop_words="english",
                token_pattern=r"(?u)\b[a-zA-Z_][a-zA-Z0-9_\-]+\b",
            ),
            TruncatedSVD(n_components=components, random_state=self.random_state),
            Normalizer(copy=False),
        )
        self.pipeline_.fit(texts)
        self.dimension = components

        explained = self.pipeline_.named_steps["truncatedsvd"].explained_variance_ratio_.sum()
        logger.info("lsa: %d dimensions, %.1f%% of variance retained",
                    components, 100 * explained)
        return self

    def encode(self, texts: list) -> np.ndarray:
        if self.pipeline_ is None:
            raise RuntimeError("LSAEmbedder must be fitted before encoding")
        return np.asarray(self.pipeline_.transform(texts), dtype=np.float32)


class SentenceTransformerEmbedder(Embedder):
    """A real neural encoder, used when the library and weights are available.

    Deliberately not a hard dependency. Everything in this repository —
    evaluation included — works without it, and the import failure message
    says how to get it rather than crashing obscurely.
    """

    name = "sentence-transformers"

    def __init__(self, model_name: str = config.SENTENCE_TRANSFORMER_MODEL):
        self.model_name = model_name
        self.model_ = None

    def fit(self, texts: list) -> "SentenceTransformerEmbedder":
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "The sentence-transformers backend needs an optional dependency.\n"
                "  pip install sentence-transformers\n"
                "The default 'lsa' backend requires no download and no network."
            ) from exc

        self.model_ = SentenceTransformer(self.model_name)
        self.dimension = self.model_.get_sentence_embedding_dimension()
        logger.info("sentence-transformers: %s, %d dimensions",
                    self.model_name, self.dimension)
        return self

    def encode(self, texts: list) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("Embedder must be fitted before encoding")
        return np.asarray(
            self.model_.encode(texts, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )


def build_embedder(backend: str = config.EMBEDDING_BACKEND) -> Embedder:
    if backend == "lsa":
        return LSAEmbedder()
    if backend in ("sentence-transformers", "st"):
        return SentenceTransformerEmbedder()
    raise KeyError(f"Unknown embedding backend '{backend}'. Use 'lsa' or "
                   f"'sentence-transformers'.")
