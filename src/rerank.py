"""Reranking — fixing what retrieval gets wrong in the top few positions.

Two distinct problems, two mechanisms:

**Redundancy.** A retriever ranks each chunk independently, so five chunks from
the same section of the same PEP all score highly and all get returned. The
context window fills with one idea repeated. Maximal marginal relevance selects
greedily against what has already been chosen, so the second slot goes to the
best chunk that adds *new* information.

**Ordering.** A cross-encoder reads the query and the passage together and can
tell that a chunk mentioning "docstring" three times is still about
reStructuredText markup. That needs a transformer, so it is behind the same
optional-dependency pattern as the embedding backend: available when installed,
absent without breaking anything.

The MMR implementation is deliberately not optional. It needs only the vectors
already computed for dense retrieval, and on this corpus it is where most of
the visible improvement in answer quality comes from.
"""

from __future__ import annotations

import logging

import numpy as np

from src import config

logger = logging.getLogger(__name__)


def maximal_marginal_relevance(
    query_vector: np.ndarray,
    candidate_vectors: np.ndarray,
    k: int,
    lambda_: float = config.MMR_LAMBDA,
) -> list:
    """Greedy MMR selection.

        MMR = argmax [ λ · sim(d, q) − (1 − λ) · max sim(d, d') ]
                                                  d' already selected

    λ = 1 reduces to plain relevance ranking; λ = 0 ignores the query entirely
    and returns the most mutually dissimilar set. The default trades a little
    relevance for coverage, which is usually the right call when the context
    window is the binding constraint.

    Returns indices into `candidate_vectors`, in selection order.
    """
    if len(candidate_vectors) == 0:
        return []
    k = min(k, len(candidate_vectors))

    relevance = candidate_vectors @ query_vector
    selected: list = [int(np.argmax(relevance))]

    while len(selected) < k:
        remaining = [i for i in range(len(candidate_vectors)) if i not in selected]
        if not remaining:
            break
        # Similarity of each remaining candidate to its closest chosen neighbour.
        similarity_to_selected = candidate_vectors[remaining] @ candidate_vectors[selected].T
        redundancy = similarity_to_selected.max(axis=1)

        score = lambda_ * relevance[remaining] - (1 - lambda_) * redundancy
        selected.append(remaining[int(np.argmax(score))])
    return selected


class MMRReranker:
    """Diversify a candidate list using the dense retriever's own vectors."""

    name = "mmr"

    def __init__(self, dense_retriever, lambda_: float = config.MMR_LAMBDA):
        self.dense = dense_retriever
        self.lambda_ = lambda_

    def rerank(self, query: str, results: list, k: int) -> list:
        if len(results) <= 1:
            return results[:k]
        indices = [r.chunk_index for r in results]
        vectors = self.dense.vectors_[indices]
        query_vector = self.dense.embedder.encode_one(query)

        order = maximal_marginal_relevance(query_vector, vectors, k, self.lambda_)
        return [results[i] for i in order]


class CrossEncoderReranker:
    """Optional transformer reranker; absent without breaking the pipeline."""

    name = "cross-encoder"

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self.model_ = None

    def _load(self):
        if self.model_ is not None:
            return
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ImportError(
                "The cross-encoder reranker needs an optional dependency.\n"
                "  pip install sentence-transformers\n"
                "Everything else in this repository runs without it."
            ) from exc
        self.model_ = CrossEncoder(self.model_name)

    def rerank(self, query: str, results: list, k: int) -> list:
        self._load()
        pairs = [(query, r.chunk.with_context()) for r in results]
        scores = self.model_.predict(pairs)
        order = np.argsort(-np.asarray(scores))[:k]
        return [results[i] for i in order]


class DeduplicatingReranker:
    """Cap how many chunks any single document may contribute.

    The cheapest diversity fix there is, and on a corpus of long documents it
    catches the common failure directly: one very relevant PEP monopolising the
    entire context window while a second PEP that also answers the question
    never appears.
    """

    name = "per-document-cap"

    def __init__(self, max_per_document: int = 2):
        self.max_per_document = max_per_document

    def rerank(self, query: str, results: list, k: int) -> list:
        counts: dict = {}
        kept = []
        for result in results:
            doc_id = result.chunk.doc_id
            if counts.get(doc_id, 0) >= self.max_per_document:
                continue
            counts[doc_id] = counts.get(doc_id, 0) + 1
            kept.append(result)
            if len(kept) == k:
                break
        return kept


class RerankedRetriever:
    """Retrieve deep, then rerank shallow — the standard two-stage pattern.

    The first stage optimises recall: pull 50 candidates, accept that most are
    wrong. The second optimises precision over that much smaller set, where an
    expensive scorer is affordable.
    """

    def __init__(self, retriever, reranker, candidates: int = config.RERANK_CANDIDATES):
        self.retriever = retriever
        self.reranker = reranker
        self.candidates = candidates
        self.name = f"{retriever.name}+{reranker.name}"
        self.chunks = retriever.chunks

    def search(self, query: str, k: int = config.TOP_K) -> list:
        candidates = self.retriever.search(query, max(self.candidates, k))
        return self.reranker.rerank(query, candidates, k)
