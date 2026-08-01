# RAG Retrieval Lab

A question-answering system over 504 Python Enhancement Proposals — built around
the claim that **a RAG system's quality is bounded by its retrieval**, and that
retrieval is measurable long before a single token is generated.

```bash
pip install -r requirements.txt
python -m src.pipeline                              # full evaluation + figures
python -m src.pipeline --ask "how do I write a docstring?"
pytest                                              # 53 tests, no API key, ~2s
```

Everything here runs with **no API key, no GPU and no model download**. That is
not a limitation worked around; it is the design. Retrieval quality is measured
against a labelled evaluation set, and none of that needs an LLM.

Sixth in a series on building trustworthy data systems:
[`online-retail-eda`](https://github.com/EK-RON/online-retail-eda) ·
[`retail-dimensional-model`](https://github.com/EK-RON/retail-dimensional-model) ·
[`scraping-pipeline`](https://github.com/EK-RON/scraping-pipeline) ·
[`repeat-purchase-prediction`](https://github.com/EK-RON/repeat-purchase-prediction) ·
[`product-recommender`](https://github.com/EK-RON/product-recommender)

---

## The result

**70 hand-written questions, ground truth at document level, best configuration:**

| Retriever | hit@1 | hit@5 | hit@10 | recall@5 | MRR | latency |
|---|---:|---:|---:|---:|---:|---:|
| **bm25 + per-doc cap** | 0.586 | **0.929** | 0.943 | **0.888** | **0.718** | **1.4 ms** |
| bm25 | 0.586 | 0.914 | 0.943 | 0.874 | 0.715 | 1.4 ms |
| hybrid + per-doc cap | **0.600** | 0.843 | 0.943 | 0.802 | 0.714 | 33 ms |
| hybrid | 0.600 | 0.829 | 0.914 | 0.788 | 0.707 | 33 ms |
| hybrid + MMR | 0.543 | 0.786 | 0.843 | 0.757 | 0.662 | 64 ms |
| dense (LSA) | 0.543 | 0.757 | 0.829 | 0.724 | 0.643 | 31 ms |

![retriever comparison](reports/figures/01_retriever_comparison.png)

---

## Four findings, three of them uncomfortable

### 1. The sophisticated options lost

Every intuition this project started with turned out to be wrong, and the
measurement is the only reason that is known:

| Intuition | Measurement |
|---|---|
| Structural chunking respects topic boundaries, so it should win | **Fixed-width beat it by 11 points** (0.914 vs 0.800) |
| Hybrid retrieval beats either component | **BM25 alone beat the hybrid** by 8.5 points |
| MMR improves results by removing redundancy | **MMR made things worse** (0.786 vs 0.829) |
| A per-document cap is a crude hack | **It was the only reranker that helped** (+1.5 points) |

![chunking](reports/figures/03_chunking.png)

The chunking table is the one worth staring at. Chunk-length statistics —
median size, chunk count, characters indexed — predict nothing:

| Strategy | Chunks | Median chars | hit@5 (best retriever) |
|---|---:|---:|---:|
| **fixed** | 13,486 | 900 | **0.914** |
| sentence | 12,198 | 806 | 0.829 |
| recursive | 15,404 | 679 | 0.814 |
| structural | 12,948 | 658 | 0.829 |

"Use 512 tokens with 50 overlap" is the most repeated advice in RAG and almost
nobody measures it. On this corpus the answer is that longer, dumber chunks win,
most likely because they carry more surrounding context per passage and BM25 has
more evidence to match against. That conclusion may not transfer to your corpus —
which is the point. Run the experiment on yours.

### 2. Retrievers fail differently, and the failures are diagnosable

![type breakdown](reports/figures/02_type_breakdown.png)

Each question is tagged by what it demands, so failure can be localised rather
than merely counted:

| Retriever | lexical | semantic | multi-document |
|---|---:|---:|---:|
| bm25 + cap | **1.000** | **0.905** | 0.800 |
| dense (LSA) | 0.913 | 0.643 | **1.000** |
| hybrid + cap | **1.000** | 0.738 | **1.000** |

Read the middle column. The dense retriever scores **0.643 on semantic
questions** — the exact category dense retrieval exists to solve, and where BM25
beats it by 26 points. That is not a surprising property of dense retrieval; it
is a precise diagnosis that **this** dense retriever is the bottleneck, because
it is latent semantic analysis rather than a transformer encoder.

It also explains finding #1: fusing a weak retriever into a strong one *dilutes*
the strong one. Hybrid retrieval is not free.

The right response is not to tune the fusion weights. It is to swap the encoder —
which is why `embeddings.py` exposes one interface with two backends, and why the
evaluation harness re-runs unchanged:

```bash
pip install sentence-transformers
# set EMBEDDING_BACKEND = "sentence-transformers" in src/config.py
python -m src.pipeline      # same 70 questions, same metrics, different encoder
```

The prediction this repository makes, and leaves testable: with a real encoder,
`dense` gains most on the semantic column, and `hybrid` overtakes BM25.

### 3. Reading the failures found a bug in the evaluation set

Of the questions where the best retriever missed, one stood out: *"How does
structural pattern matching with match and case work?"* returned **PEP 635** while
the label said **PEP 634**.

PEP 634 is the specification, 635 the rationale, 636 the tutorial. All three
answer the question. The label was wrong, not the retrieval — and it was scoring
a correct answer as a miss, worth **1.4 points of hit@5** on its own.

An evaluation set nobody audits silently caps every score in the repository. The
relabelling is recorded in `evalset/questions.json` with its reason, and a test
asserts that every label still resolves to a document that exists.

### 4. BM25 is 23x faster and wins

![latency](reports/figures/05_latency.png)

1.4 ms against 33 ms, at higher accuracy. On this corpus, at this scale, with
this encoder, the fifty-year-old lexical algorithm is simply the right answer.

That is worth stating plainly because the reflex in 2026 is to reach for
embeddings first. Sometimes the embedding is the weak link, and the only way to
know is to measure.

---

## How it is built

```
corpus (504 PEPs, metadata + sections preserved)
   ↓  chunking          4 strategies, compared on the same eval set
   ↓  retrieval         BM25 (from scratch) ‖ dense (pluggable) → RRF fusion
   ↓  reranking         per-document cap · MMR · optional cross-encoder
   ↓  generation        extractive (default) or Anthropic — pluggable
   ↓  grounding check   deterministic, offline
```

### BM25, implemented from the scoring function

```
score(D,Q) = Σ  IDF(q) · f(q,D)·(k₁+1) / ( f(q,D) + k₁·(1 − b + b·|D|/avgdl) )
```

Two ideas carry it. **Saturation**: the tenth occurrence of a word says far less
than the second, so term frequency is damped by k₁. **Length normalisation**: a
long document contains every word by accident, so its matches are discounted
relative to the average length.

The full per-document term weight is precomputed into a sparse term × document
matrix at index time, so scoring a query is slicing a few rows and summing them.
Both properties are tested as properties rather than against a reference
implementation:

```python
def test_bm25_term_frequency_saturates():
    """The tenth occurrence must add less than the second, or long spam wins."""
    ratio = many.score_all("alpha")[0] / once.score_all("alpha")[0]
    assert 1.0 < ratio < 20.0      # 20x the term, far less than 20x the score
```

### Reciprocal rank fusion

```
RRF(d) = Σ_r  w_r / (k + rank_r(d))
```

Fusing on **rank** rather than score sidesteps the fact that a BM25 score of 14.2
and a cosine similarity of 0.71 are not comparable quantities, and that every
scheme for making them comparable breaks on the query where one retriever returns
nothing.

### Evaluation

70 questions, each labelled with the documents that answer it and tagged
`lexical` / `semantic` / `multi`.

**Ground truth is at document level, not chunk level.** That is the decision that
makes the chunking experiment possible at all: chunk-level labels would be tied
to one chunker and the comparison would be circular.

Metrics and their purposes:

- **hit@k** — was the answer in the context window at all? If this is low,
  nothing the generator does can recover.
- **recall@k** — what share of the relevant documents were found? Only differs
  from hit@k on multi-document questions, which is exactly where naive systems
  fail.
- **MRR** — did the right passage arrive first or eighth? Context windows are
  ordered and models attend unevenly across them.
- **nDCG@k** — computed over the *deduplicated document ranking*. Scoring it over
  raw chunks double-counts five chunks from one relevant document against an
  ideal that assumes one, and produces nDCG above 1 — which is how that bug was
  caught. There is now a regression test.
- **precision@k** — how much of the context is on-topic. Distractors in the
  context are the main mechanical cause of confident wrong answers.

![rank distribution](reports/figures/04_rank_distribution.png)

### Generation and grounding

The generator is the least interesting part of a RAG system and is treated that
way. The default **extractive** backend stitches the most query-relevant
sentences from retrieved passages: less fluent, and *structurally incapable of
hallucinating*, which is the right property for a repository whose subject is
retrieval quality. The **Anthropic** backend is used when `anthropic` is
installed and a key is present; `build_generator("auto")` falls back rather than
failing, so a clone runs end to end for someone who has neither.

The grounding check measures what share of the answer's content words appear in
the retrieved context. It is deliberately blunt — not a semantic entailment
check, and not sold as one — but it catches the answer written from the model's
own memory instead of the sources, it runs offline in microseconds, and unlike
LLM-as-judge it returns the same number every time.

---

## Repository layout

```
src/
  config.py       the thesis, the corpus, every hyperparameter
  corpus.py       fetch and parse PEPs, preserving metadata and sections
  chunking.py     four strategies, provenance-carrying chunks
  embeddings.py   pluggable: LSA (default, offline) | sentence-transformers
  retrieval.py    BM25 from scratch, dense, RRF hybrid
  rerank.py       per-document cap, MMR, optional cross-encoder
  evaluation.py   labelled scoring, per-type breakdown, chunking experiment
  generation.py   pluggable generator, citations, grounding check
  pipeline.py     CLI: run the experiments, or ask a question
evalset/
  questions.json  70 labelled questions, with the relabelling recorded
tests/            53 tests: parsing, chunking, BM25 properties, fusion,
                  metrics, grounding, and eval-set integrity
reports/          generated results.md, per-question CSVs, figures
```

---

## Limitations

- **The dense retriever is not a transformer.** LSA is a real dense
  representation and a weak one. Every conclusion about hybrid retrieval here is
  conditional on that, and the repository is built so the swap is one config line
  and one re-run.
- **70 questions is a small evaluation set.** Differences under about 5 points
  are inside the noise. Nothing in this README rests on a difference smaller than
  that, but a production system would want several hundred questions and
  bootstrap confidence intervals.
- **The questions are mine.** I wrote them and I labelled them, which risks
  writing questions the system can answer. The `type` tags and the published
  failure cases are the mitigation, not a solution; independent labelling would
  be better.
- **Generation quality is not evaluated.** Faithfulness, answer relevance and
  helpfulness need either human raters or LLM-as-judge, and this repository
  measures neither. The grounding score is a floor, not a substitute.
- **No query transformation.** HyDE, multi-query and decomposition are the
  obvious next lever, and all three need a generator in the loop — which is why
  they are named here rather than half-implemented.
- **One corpus, one domain.** Technical specification documents have unusually
  high lexical precision, which plausibly favours BM25. The conclusions are about
  this corpus; the *method* is what transfers.

## Data

Python Enhancement Proposals, from [python/peps](https://github.com/python/peps),
used under the terms in that repository. Withdrawn, rejected and superseded PEPs
are excluded from the index, along with the repository's own test fixtures.
