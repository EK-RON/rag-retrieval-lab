"""Retrieval: BM25 from scratch, dense vectors, and hybrid fusion.

Three retrievers behind one interface, because the interesting question is not
"does dense retrieval work" but "when does each one fail, and does combining
them cover the gap".

They fail differently, which is exactly why fusing them helps:

* **BM25** matches words. Ask for `__init_subclass__` and it finds the document
  containing that literal token — a dense encoder will happily return something
  about class initialisation in general. It is blind to synonyms.
* **Dense** matches meaning. Ask "how do I write documentation for a function"
  and it finds the docstring PEP without the word "docstring" appearing. It is
  weak on rare literal identifiers, which is most of a technical corpus.
* **Hybrid** fuses their rankings with reciprocal rank fusion, which needs no
  score normalisation — the two scores are on incomparable scales, and every
  attempt to normalise them is a source of quiet bugs.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from src import config
from src.embeddings import Embedder, build_embedder

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*")


def tokenize(text: str) -> list:
    """Lowercase word tokens, keeping underscores so `__init__` survives.

    Keeping identifiers intact matters more than it sounds: splitting
    `__init_subclass__` into `init` and `subclass` destroys the one term that
    would have found the right document.
    """
    return [token.lower() for token in _TOKEN_RE.findall(text)]


@dataclass
class Result:
    """One retrieved chunk with its score and provenance."""

    chunk_index: int
    score: float
    chunk: object = None

    @property
    def citation(self) -> str:
        return self.chunk.citation if self.chunk else str(self.chunk_index)


class Retriever:
    name = "base"

    def index(self, chunks: list) -> "Retriever":
        self.chunks = chunks
        return self

    def search(self, query: str, k: int = config.TOP_K) -> list:
        raise NotImplementedError

    def _wrap(self, indices, scores) -> list:
        return [Result(chunk_index=int(i), score=float(scores[i]), chunk=self.chunks[i])
                for i in indices]


# --------------------------------------------------------------------------- #
# BM25
# --------------------------------------------------------------------------- #
class BM25Retriever(Retriever):
    """Okapi BM25, implemented directly from the scoring function.

        score(D, Q) = Σ  IDF(q) · ( f(q,D) · (k1 + 1) )
                          / ( f(q,D) + k1 · (1 - b + b · |D| / avgdl) )

    Two ideas do the work. **Saturation**: the tenth occurrence of a word says
    much less than the second, so term frequency is damped by k1. **Length
    normalisation**: a long document contains every word by accident, so its
    matches are discounted by b relative to the average length.

    The whole per-document term weight is precomputed into a sparse matrix at
    index time, which turns scoring a query into slicing a few rows and summing
    them — fast enough that no external index is needed at this corpus size.
    """

    name = "bm25"

    def __init__(self, k1: float = config.BM25_K1, b: float = config.BM25_B):
        self.k1 = k1
        self.b = b

    def index(self, chunks: list) -> "BM25Retriever":
        super().index(chunks)
        started = time.perf_counter()

        documents = [tokenize(chunk.with_context()) for chunk in chunks]
        self.vocabulary_ = {}
        rows, cols, counts = [], [], []
        for doc_id, tokens in enumerate(documents):
            frequencies: dict = {}
            for token in tokens:
                frequencies[token] = frequencies.get(token, 0) + 1
            for token, count in frequencies.items():
                term_id = self.vocabulary_.setdefault(token, len(self.vocabulary_))
                rows.append(doc_id)
                cols.append(term_id)
                counts.append(count)

        n_docs, n_terms = len(documents), len(self.vocabulary_)
        term_frequency = sparse.csr_matrix(
            (np.array(counts, dtype=np.float32), (rows, cols)), shape=(n_docs, n_terms))

        lengths = np.array([len(tokens) for tokens in documents], dtype=np.float32)
        average_length = lengths.mean() if len(lengths) else 1.0

        # Document frequency -> IDF, using the +0.5 smoothed form so a term in
        # every document gets a small positive weight rather than a negative one.
        document_frequency = np.asarray((term_frequency > 0).sum(axis=0)).ravel()
        idf = np.log(1.0 + (n_docs - document_frequency + 0.5) / (document_frequency + 0.5))

        # Precompute the full BM25 weight per (document, term).
        denominator_base = self.k1 * (1 - self.b + self.b * lengths / average_length)
        weights = term_frequency.tocoo()
        numerator = weights.data * (self.k1 + 1)
        denominator = weights.data + denominator_base[weights.row]
        weighted = (numerator / denominator) * idf[weights.col]

        self.matrix_ = sparse.csr_matrix(
            (weighted.astype(np.float32), (weights.row, weights.col)),
            shape=(n_docs, n_terms)).T.tocsr()          # terms x documents
        self.n_docs_ = n_docs

        logger.info("bm25: %d chunks, %d terms, indexed in %.1fs",
                    n_docs, n_terms, time.perf_counter() - started)
        return self

    def score_all(self, query: str) -> np.ndarray:
        scores = np.zeros(self.n_docs_, dtype=np.float32)
        for token in tokenize(query):
            term_id = self.vocabulary_.get(token)
            if term_id is None:
                continue
            row = self.matrix_[term_id]
            scores[row.indices] += row.data
        return scores

    def search(self, query: str, k: int = config.TOP_K) -> list:
        scores = self.score_all(query)
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return self._wrap(top[scores[top] > 0], scores)


# --------------------------------------------------------------------------- #
# Dense
# --------------------------------------------------------------------------- #
class DenseRetriever(Retriever):
    """Cosine similarity over embedded chunks.

    A flat matrix multiply rather than an ANN index. At 13,000 chunks that is
    a couple of milliseconds and exactly correct; an approximate index would
    add a recall/latency trade-off with nothing to buy with it. The honest
    engineering answer at this scale is "you do not need FAISS yet".
    """

    name = "dense"

    def __init__(self, embedder: Embedder | None = None):
        self.embedder = embedder or build_embedder()

    def index(self, chunks: list) -> "DenseRetriever":
        super().index(chunks)
        started = time.perf_counter()
        texts = [chunk.with_context() for chunk in chunks]
        self.embedder.fit(texts)
        self.vectors_ = self.embedder.encode(texts)
        logger.info("dense: %d chunks, %d dimensions, indexed in %.1fs",
                    len(chunks), self.vectors_.shape[1], time.perf_counter() - started)
        return self

    def score_all(self, query: str) -> np.ndarray:
        return self.vectors_ @ self.embedder.encode_one(query)

    def search(self, query: str, k: int = config.TOP_K) -> list:
        scores = self.score_all(query)
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return self._wrap(top, scores)


# --------------------------------------------------------------------------- #
# Hybrid
# --------------------------------------------------------------------------- #
def reciprocal_rank_fusion(rankings: dict, weights: dict | None = None,
                           k: int = config.RRF_K) -> dict:
    """Combine rankings by position rather than by score.

        RRF(d) = Σ_r  w_r / (k + rank_r(d))

    Fusing on rank sidesteps the fact that a BM25 score of 14.2 and a cosine
    similarity of 0.71 are not comparable quantities, and that every scheme for
    making them comparable breaks on the query where one retriever returns
    nothing. The constant k damps the influence of the very top positions so a
    single confident ranker cannot dominate the fused list.
    """
    weights = weights or {}
    fused: dict = {}
    for name, ranked in rankings.items():
        weight = weights.get(name, 1.0)
        for rank, chunk_index in enumerate(ranked, start=1):
            fused[chunk_index] = fused.get(chunk_index, 0.0) + weight / (k + rank)
    return fused


class HybridRetriever(Retriever):
    """BM25 and dense, fused with RRF."""

    name = "hybrid"

    def __init__(self, bm25: BM25Retriever | None = None,
                 dense: DenseRetriever | None = None,
                 weights: dict | None = None,
                 candidates: int = config.RERANK_CANDIDATES):
        self.bm25 = bm25 or BM25Retriever()
        self.dense = dense or DenseRetriever()
        self.weights = weights or dict(config.HYBRID_WEIGHTS)
        self.candidates = candidates

    def index(self, chunks: list) -> "HybridRetriever":
        super().index(chunks)
        # Reuse an already-indexed sub-retriever rather than paying twice.
        if not hasattr(self.bm25, "matrix_"):
            self.bm25.index(chunks)
        if not hasattr(self.dense, "vectors_"):
            self.dense.index(chunks)
        return self

    def search(self, query: str, k: int = config.TOP_K) -> list:
        depth = max(self.candidates, k)
        rankings = {
            "bm25": [r.chunk_index for r in self.bm25.search(query, depth)],
            "dense": [r.chunk_index for r in self.dense.search(query, depth)],
        }
        fused = reciprocal_rank_fusion(rankings, self.weights)
        ordered = sorted(fused, key=fused.get, reverse=True)[:k]
        return [Result(chunk_index=i, score=fused[i], chunk=self.chunks[i]) for i in ordered]


def build_retrievers(chunks: list, embedder: Embedder | None = None) -> dict:
    """Index all three, sharing work between them."""
    bm25 = BM25Retriever().index(chunks)
    dense = DenseRetriever(embedder=embedder).index(chunks)
    hybrid = HybridRetriever(bm25=bm25, dense=dense).index(chunks)
    return {"bm25": bm25, "dense": dense, "hybrid": hybrid}
