"""Retrieval evaluation — the part that makes the rest of this repository claims
rather than opinions.

Retrieval returns chunks; the labels are documents. Scoring therefore maps each
retrieved chunk to its source document and asks whether that document is in the
relevant set. This is what keeps the chunking comparison honest: the labels do
not move when the chunker changes.

Metrics, and what each one is for:

* **hit@k** — did *any* relevant document make the top k? The blunt question of
  whether the answer was in the context window at all. If this is low, nothing
  the generator does can save the system.
* **recall@k** — what share of the relevant documents were found? Only differs
  from hit@k on multi-document questions, which is precisely where naive
  systems fall over.
* **MRR** — one over the rank of the first hit. Sensitive to whether the right
  passage arrived first or eighth, which matters because context windows are
  ordered and models attend unevenly across them.
* **nDCG@k** — rank-discounted gain, the standard IR summary.
* **precision@k** — how much of the context is actually on-topic. Low precision
  means the generator is being handed distractors, which is the main mechanical
  cause of confident wrong answers.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import config

logger = logging.getLogger(__name__)


@dataclass
class Question:
    id: str
    question: str
    relevant: set
    type: str
    category: str


def load_questions(path=None) -> list:
    path = path or (config.EVALSET_DIR / "questions.json")
    spec = json.loads(path.read_text(encoding="utf-8"))
    return [
        Question(id=q["id"], question=q["question"], relevant=set(q["relevant"]),
                 type=q["type"], category=q["category"])
        for q in spec["questions"]
    ]


def verify_questions(questions: list, documents: list) -> list:
    """Every labelled document must exist in the corpus.

    A silent typo in a label makes a question permanently unanswerable and
    quietly drags every score down, so this runs before any evaluation and is
    also asserted in the test suite.
    """
    available = {d.doc_id for d in documents}
    return [(q.id, doc) for q in questions for doc in q.relevant if doc not in available]


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def _retrieved_documents(results: list) -> list:
    """Chunk ranking -> document ranking, keeping first appearance only."""
    seen, ordered = set(), []
    for result in results:
        doc_id = result.chunk.doc_id
        if doc_id not in seen:
            seen.add(doc_id)
            ordered.append(doc_id)
    return ordered


def score_one(results: list, relevant: set, k_values=config.K_VALUES) -> dict:
    """Score a single query's ranked chunks against document-level labels."""
    chunk_docs = [r.chunk.doc_id for r in results]
    hits = [doc in relevant for doc in chunk_docs]
    # nDCG is computed over the DEDUPLICATED document ranking. Scoring it over
    # raw chunks double-counts: five chunks from one relevant document produce
    # five gains against an ideal that assumes one, and nDCG exceeds 1 — which
    # is how this bug was noticed.
    document_hits = [doc in relevant for doc in _retrieved_documents(results)]

    scores: dict = {}
    for k in k_values:
        top_hits = hits[:k]
        scores[f"hit@{k}"] = float(any(top_hits))
        scores[f"precision@{k}"] = float(np.mean(top_hits)) if top_hits else 0.0
        found = {doc for doc in chunk_docs[:k] if doc in relevant}
        scores[f"recall@{k}"] = len(found) / len(relevant) if relevant else 0.0
        scores[f"ndcg@{k}"] = _ndcg(document_hits[:k], len(relevant), k)

    first = next((i for i, hit in enumerate(hits, start=1) if hit), None)
    scores["mrr"] = 1.0 / first if first else 0.0
    scores["first_hit_rank"] = float(first) if first else np.nan
    return scores


def _ndcg(hits: list, n_relevant: int, k: int) -> float:
    if not hits or n_relevant == 0:
        return 0.0
    discounts = 1.0 / np.log2(np.arange(2, len(hits) + 2))
    gain = float(np.sum(np.array(hits, dtype=float) * discounts))
    ideal_length = min(n_relevant, k)
    ideal = float(np.sum(1.0 / np.log2(np.arange(2, ideal_length + 2))))
    return gain / ideal if ideal else 0.0


# --------------------------------------------------------------------------- #
# Running an evaluation
# --------------------------------------------------------------------------- #
def evaluate_retriever(retriever, questions: list, k: int = max(config.K_VALUES)) -> pd.DataFrame:
    """One row per question, so failures can be inspected individually."""
    rows = []
    for question in questions:
        started = time.perf_counter()
        results = retriever.search(question.question, k=k)
        latency_ms = 1000 * (time.perf_counter() - started)

        scores = score_one(results, question.relevant)
        rows.append({
            "retriever": retriever.name, "question_id": question.id,
            "type": question.type, "category": question.category,
            "latency_ms": round(latency_ms, 2),
            "top_doc": results[0].chunk.doc_id if results else None,
            **scores,
        })
    return pd.DataFrame(rows)


def summarise(per_question: pd.DataFrame, by: str = "retriever") -> pd.DataFrame:
    """Mean of every metric, grouped."""
    metric_columns = [c for c in per_question.columns
                      if c.startswith(("hit@", "recall@", "precision@", "ndcg@"))
                      or c in ("mrr", "latency_ms")]
    summary = per_question.groupby(by)[metric_columns].mean()
    ordered = [f"hit@{k}" for k in config.K_VALUES] + \
              [f"recall@{k}" for k in config.K_VALUES] + \
              [f"ndcg@{k}" for k in config.K_VALUES] + \
              [f"precision@{k}" for k in config.K_VALUES] + ["mrr", "latency_ms"]
    return summary[[c for c in ordered if c in summary.columns]].round(4)


def compare_retrievers(retrievers: dict, questions: list) -> tuple:
    """Evaluate every retriever on the same questions."""
    frames = [evaluate_retriever(r, questions) for r in retrievers.values()]
    per_question = pd.concat(frames, ignore_index=True)
    return per_question, summarise(per_question)


def breakdown_by_type(per_question: pd.DataFrame, metric: str = "hit@5") -> pd.DataFrame:
    """Where each retriever wins — the diagnosis, not just the score.

    An aggregate leaderboard says which retriever is better. This says *why*,
    and it is the table that tells you what to fix next.
    """
    table = per_question.pivot_table(index="retriever", columns="type",
                                     values=metric, aggfunc="mean")
    table["overall"] = per_question.groupby("retriever")[metric].mean()
    return table.round(3)


def failure_cases(per_question: pd.DataFrame, questions: list,
                  retriever_name: str, k: int = 5) -> pd.DataFrame:
    """Questions where the retriever found nothing relevant in the top k.

    Reading these is worth more than another decimal place on the leaderboard:
    every one is either a retrieval bug, a labelling mistake, or a genuinely
    hard query, and the three need different fixes.
    """
    lookup = {q.id: q for q in questions}
    subset = per_question[(per_question["retriever"] == retriever_name)
                          & (per_question[f"hit@{k}"] == 0)]
    return pd.DataFrame([{
        "question_id": row["question_id"],
        "question": lookup[row["question_id"]].question[:70],
        "type": row["type"],
        "expected": ", ".join(sorted(lookup[row["question_id"]].relevant)),
        "top_result": row["top_doc"],
    } for _, row in subset.iterrows()])


# --------------------------------------------------------------------------- #
# The chunking experiment
# --------------------------------------------------------------------------- #
def compare_chunking(documents: list, questions: list,
                     strategies=config.CHUNK_STRATEGIES,
                     retriever_factory=None) -> pd.DataFrame:
    """Re-index and re-evaluate under each chunking strategy.

    This is the measurement that "use 512 tokens with 50 overlap" is usually
    offered in place of. Because the labels are document-level, the four
    strategies are directly comparable.
    """
    from src.chunking import chunk_corpus
    from src.retrieval import build_retrievers

    rows = []
    for strategy in strategies:
        chunks = chunk_corpus(documents, strategy)
        retrievers = (retriever_factory(chunks) if retriever_factory
                      else build_retrievers(chunks))
        for name, retriever in retrievers.items():
            per_question = evaluate_retriever(retriever, questions)
            summary = summarise(per_question).iloc[0].to_dict()
            rows.append({"strategy": strategy, "retriever": name,
                         "chunks": len(chunks), **summary})
    return pd.DataFrame(rows)
