"""Tests for retrieval, fusion, reranking, metrics and grounding.

BM25 and RRF are implemented from scratch here, so they are tested against
properties that can be reasoned about rather than against a reference
implementation: a rare term must outweigh a common one, a long document must be
penalised, fusing must beat neither input by accident.
"""

from __future__ import annotations

import numpy as np
import pytest

from src import config, evaluation, generation
from src.chunking import Chunk
from src.rerank import DeduplicatingReranker, maximal_marginal_relevance
from src.retrieval import (
    BM25Retriever, Result, reciprocal_rank_fusion, tokenize,
)


def make_chunk(index: int, text: str, doc_id: str = "PEP-0001",
               section: str = "Body") -> Chunk:
    return Chunk(chunk_id=f"{doc_id}#{index}", doc_id=doc_id,
                 doc_title=f"Title of {doc_id}", section=section,
                 text=text, position=index, strategy="test")


# --------------------------------------------------------------------------- #
# Tokenisation
# --------------------------------------------------------------------------- #
def test_tokenizer_keeps_dunder_identifiers_intact():
    """Splitting __init_subclass__ destroys the one term that would find it."""
    assert "__init_subclass__" in tokenize("How does __init_subclass__ work?")


def test_tokenizer_lowercases_and_drops_punctuation():
    assert tokenize("Hello, World!") == ["hello", "world"]


def test_tokenizer_ignores_pure_numbers():
    assert tokenize("PEP 484 and 3107") == ["pep", "and"]


# --------------------------------------------------------------------------- #
# BM25
# --------------------------------------------------------------------------- #
@pytest.fixture
def bm25() -> BM25Retriever:
    chunks = [
        make_chunk(0, "docstring conventions for functions and modules " * 4, "PEP-0257"),
        make_chunk(1, "style guide indentation whitespace naming " * 4, "PEP-0008"),
        make_chunk(2, "type hints annotations for function signatures " * 4, "PEP-0484"),
        # A long document containing everything, to test length normalisation.
        make_chunk(3, "docstring style type hints conventions " * 60, "PEP-9999"),
    ]
    return BM25Retriever().index(chunks)


def test_bm25_finds_the_matching_document(bm25):
    results = bm25.search("docstring conventions", k=2)
    assert results[0].chunk.doc_id in {"PEP-0257", "PEP-9999"}
    assert results[0].score > 0


def test_bm25_returns_nothing_for_out_of_vocabulary_queries(bm25):
    assert bm25.search("quantum chromodynamics", k=5) == []


def test_bm25_penalises_long_documents():
    """At equal term frequency, the shorter document must score higher.

    Stated carefully: length normalisation does not mean a long document can
    never win — sixty genuine mentions still beat one. It means that for the
    *same* evidence, padding must not help.
    """
    short = make_chunk(0, "docstring conventions " + "filler " * 10, "SHORT")
    padded = make_chunk(1, "docstring conventions " + "filler " * 200, "LONG")
    retriever = BM25Retriever().index([short, padded])

    scores = retriever.score_all("docstring conventions")
    assert scores[0] > scores[1]


def test_bm25_ranks_rare_terms_above_common_ones():
    """IDF: a term in one document is more informative than one in all of them."""
    chunks = [make_chunk(i, f"common word here and unique{i} token " * 5) for i in range(5)]
    retriever = BM25Retriever().index(chunks)
    rare = retriever.score_all("unique3").max()
    common = retriever.score_all("common").max()
    assert rare > common


def test_bm25_term_frequency_saturates():
    """The tenth occurrence must add less than the second, or long spam wins."""
    once = BM25Retriever().index([make_chunk(0, "alpha " + "filler " * 40)])
    many = BM25Retriever().index([make_chunk(0, "alpha " * 20 + "filler " * 40)])
    ratio = many.score_all("alpha")[0] / once.score_all("alpha")[0]
    assert 1.0 < ratio < 20.0, "term frequency is not saturating"


def test_bm25_search_is_ordered_by_score(bm25):
    results = bm25.search("docstring style type", k=4)
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


# --------------------------------------------------------------------------- #
# Reciprocal rank fusion
# --------------------------------------------------------------------------- #
def test_rrf_rewards_agreement_between_rankers():
    """A document both rankers like must beat one only a single ranker likes."""
    fused = reciprocal_rank_fusion({
        "bm25": [10, 20, 30],
        "dense": [20, 40, 50],
    })
    assert fused[20] > fused[10]        # ranked by both, vs top-of-one


def test_rrf_uses_rank_not_score():
    """The constant damps position 1, so a single ranker cannot dominate."""
    fused = reciprocal_rank_fusion({"a": [1, 2]}, k=60)
    assert fused[1] == pytest.approx(1 / 61)
    assert fused[2] == pytest.approx(1 / 62)


def test_rrf_weights_shift_the_balance():
    equal = reciprocal_rank_fusion({"bm25": [1], "dense": [2]})
    weighted = reciprocal_rank_fusion({"bm25": [1], "dense": [2]},
                                      weights={"bm25": 3.0, "dense": 1.0})
    assert equal[1] == equal[2]
    assert weighted[1] > weighted[2]


def test_rrf_handles_an_empty_ranking():
    """One retriever returning nothing must not break fusion."""
    fused = reciprocal_rank_fusion({"bm25": [], "dense": [7]})
    assert fused == {7: pytest.approx(1 / 61)}


# --------------------------------------------------------------------------- #
# Reranking
# --------------------------------------------------------------------------- #
def test_mmr_picks_the_most_relevant_first():
    query = np.array([1.0, 0.0])
    candidates = np.array([[0.2, 0.98], [1.0, 0.0], [0.9, 0.44]])
    assert maximal_marginal_relevance(query, candidates, k=1, lambda_=1.0) == [1]


def test_mmr_avoids_returning_near_duplicates():
    """Two identical vectors and one different: diversity must reach the third."""
    query = np.array([1.0, 0.0])
    candidates = np.array([[1.0, 0.0], [0.99, 0.14], [0.0, 1.0]])

    relevance_only = maximal_marginal_relevance(query, candidates, k=2, lambda_=1.0)
    diverse = maximal_marginal_relevance(query, candidates, k=2, lambda_=0.2)
    assert relevance_only == [0, 1]
    assert 2 in diverse


def test_per_document_cap_limits_one_document(bm25):
    results = [Result(i, 1.0 - i / 10, make_chunk(i, "text", "PEP-0001")) for i in range(5)]
    results += [Result(9, 0.1, make_chunk(9, "text", "PEP-0002"))]

    capped = DeduplicatingReranker(max_per_document=2).rerank("q", results, k=4)
    doc_ids = [r.chunk.doc_id for r in capped]
    assert doc_ids.count("PEP-0001") == 2
    assert "PEP-0002" in doc_ids


# --------------------------------------------------------------------------- #
# Evaluation metrics
# --------------------------------------------------------------------------- #
def results_for(doc_ids: list) -> list:
    return [Result(i, 1.0, make_chunk(i, "text", doc)) for i, doc in enumerate(doc_ids)]


def test_hit_at_k_is_binary():
    scores = evaluation.score_one(results_for(["A", "B", "TARGET"]), {"TARGET"}, (1, 3))
    assert scores["hit@1"] == 0.0
    assert scores["hit@3"] == 1.0


def test_mrr_is_one_over_the_first_hit_rank():
    scores = evaluation.score_one(results_for(["A", "TARGET", "B"]), {"TARGET"}, (3,))
    assert scores["mrr"] == pytest.approx(0.5)
    assert scores["first_hit_rank"] == 2


def test_recall_counts_distinct_relevant_documents():
    """Multi-document questions are where naive scoring falls over."""
    scores = evaluation.score_one(results_for(["A", "B", "C"]), {"A", "B", "Z"}, (3,))
    assert scores["recall@3"] == pytest.approx(2 / 3)


def test_ndcg_never_exceeds_one_when_a_document_repeats():
    """Five chunks from one relevant document must not score 5x the ideal.

    This is a regression test: scoring nDCG over raw chunks rather than the
    deduplicated document ranking produced values above 1.
    """
    scores = evaluation.score_one(results_for(["T", "T", "T", "T", "T"]), {"T"}, (5,))
    assert scores["ndcg@5"] == pytest.approx(1.0)


def test_ndcg_rewards_an_earlier_hit():
    early = evaluation.score_one(results_for(["T", "A", "B"]), {"T"}, (3,))["ndcg@3"]
    late = evaluation.score_one(results_for(["A", "B", "T"]), {"T"}, (3,))["ndcg@3"]
    assert early > late


def test_precision_measures_context_purity():
    scores = evaluation.score_one(results_for(["T", "A", "T", "B"]), {"T"}, (4,))
    assert scores["precision@4"] == pytest.approx(0.5)


def test_a_complete_miss_scores_zero_everywhere():
    scores = evaluation.score_one(results_for(["A", "B"]), {"T"}, (1, 3))
    assert scores["mrr"] == 0.0
    assert scores["hit@3"] == 0.0
    assert np.isnan(scores["first_hit_rank"])


# --------------------------------------------------------------------------- #
# Generation and grounding
# --------------------------------------------------------------------------- #
def test_context_is_numbered_and_citations_align():
    results = results_for(["PEP-0001", "PEP-0002"])
    context, citations, selected = generation.build_context(results, max_chunks=2)
    assert "[1]" in context and "[2]" in context
    assert len(citations) == len(selected) == 2


def test_grounding_is_one_for_a_verbatim_answer():
    context = "A docstring is a string literal that documents a function."
    assert generation.grounding_score(context, context) == pytest.approx(1.0)


def test_grounding_falls_when_the_answer_invents_terms():
    context = "A docstring documents a function."
    invented = "Docstrings are compiled into bytecode annotations by the interpreter."
    assert generation.grounding_score(invented, context) < 0.5


def test_grounding_ignores_stopwords():
    """Otherwise every fluent sentence scores well on 'the' and 'is'."""
    assert generation.grounding_score("the and is of to", "unrelated text") == 0.0


def test_extractive_generator_only_emits_retrieved_text():
    """It is structurally incapable of hallucinating; that is why it is default."""
    chunk_text = ("A docstring is a string literal that occurs as the first statement "
                  "in a module, function, class, or method definition.")
    context = f"[1] PEP-0257 § Body\n{chunk_text}"
    answer = generation.ExtractiveGenerator().generate("what is a docstring", context, [])
    assert "string literal" in answer
    assert generation.grounding_score(answer, context) > 0.9


def test_extractive_generator_admits_when_nothing_matches():
    answer = generation.ExtractiveGenerator().generate(
        "quantum chromodynamics", "[1] PEP-0001 § Body\nUnrelated content here.", [])
    assert "do not appear" in answer.lower() or "not" in answer.lower()
