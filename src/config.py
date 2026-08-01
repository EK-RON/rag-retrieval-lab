"""Configuration for the retrieval lab.

The thesis of this repository, stated up front so the code can be read against
it:

    A RAG system's quality is bounded by its retrieval. If the right passage
    is not in the context, no amount of prompt engineering recovers it — the
    model will answer fluently and wrongly. So retrieval is what gets measured
    here, on a labelled evaluation set, before a single token is generated.

Everything downstream of retrieval — the generator, the prompt, the citation
format — is deliberately pluggable and deliberately secondary.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INDEX_DIR = DATA_DIR / "index"
EVALSET_DIR = PROJECT_ROOT / "evalset"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

CORPUS_ARCHIVE = RAW_DIR / "peps.tar.gz"
CORPUS_PARQUET = RAW_DIR / "documents.parquet"

# --------------------------------------------------------------------------- #
# Corpus
# --------------------------------------------------------------------------- #
# Python Enhancement Proposals: 700+ real technical documents with structured
# metadata and section headings. Chosen because the ground truth is checkable —
# "how should I format a docstring" has an unambiguous answer (PEP 257), which
# is what makes a labelled evaluation set possible at all.
CORPUS_URL = "https://codeload.github.com/python/peps/tar.gz/refs/heads/main"
CORPUS_NAME = "Python Enhancement Proposals"

# PEPs that are withdrawn or rejected still describe real ideas, but including
# them means the corpus answers questions with proposals that never shipped.
EXCLUDE_STATUSES = {"Withdrawn", "Rejected", "Superseded"}

# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #
# Chunk size is the single most consequential hyperparameter in a RAG system
# and is almost always set by folklore. Here the four strategies are compared
# on the same evaluation set, and the README reports the measurement.
CHUNK_SIZE = 900               # characters, for the fixed and recursive strategies
CHUNK_OVERLAP = 150
MIN_CHUNK_CHARS = 200          # below this a chunk is context-free noise
MAX_CHUNK_CHARS = 2000         # above this a section is split even when structural

CHUNK_STRATEGIES = ("fixed", "sentence", "recursive", "structural")
# Set to the measured winner, not the intuitive one. `structural` looks like it
# should win — it respects the document's own topic boundaries — and it loses by
# 6 points. See reports/results.md; the experiment is `evaluation.compare_chunking`.
DEFAULT_STRATEGY = "fixed"

# --------------------------------------------------------------------------- #
# Retrieval
# --------------------------------------------------------------------------- #
TOP_K = 10
K_VALUES = (1, 3, 5, 10, 20)

# BM25, from the Robertson/Sparck-Jones formulation. k1 controls how quickly
# term frequency saturates; b controls how much document length is penalised.
BM25_K1 = 1.5
BM25_B = 0.75

# Local dense embeddings: TF-IDF followed by truncated SVD (latent semantic
# analysis). Not a transformer, and it does not pretend to be — but it is a
# genuine dense representation that needs no model download, which keeps the
# whole pipeline runnable and testable offline. `embeddings.py` exposes the
# same interface for a sentence-transformer encoder.
EMBEDDING_BACKEND = "lsa"      # "lsa" | "sentence-transformers"
EMBEDDING_DIM = 384
SENTENCE_TRANSFORMER_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Reciprocal rank fusion: score = sum over rankers of 1/(k + rank). The
# constant damps the influence of the very top ranks so one confident ranker
# cannot dominate. 60 is the value from Cormack et al. (2009).
RRF_K = 60
HYBRID_WEIGHTS = {"bm25": 1.0, "dense": 1.0}

# Maximal marginal relevance: trades relevance against redundancy, because ten
# near-identical passages waste a context window that could hold ten different
# ones.
MMR_LAMBDA = 0.7               # 1.0 = pure relevance, 0.0 = pure diversity
RERANK_CANDIDATES = 50         # how deep to go before reranking

# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #
# The generator is pluggable and optional. With no API key the system falls
# back to extractive answers, so evaluation, tests and CI never need a network
# call or a credit card.
LLM_BACKEND = "auto"           # "auto" | "anthropic" | "extractive"
ANTHROPIC_MODEL = "claude-sonnet-4-6"
MAX_CONTEXT_CHUNKS = 5
MAX_ANSWER_TOKENS = 800

RANDOM_STATE = 42

PALETTE = {
    "primary": "#1f4e79",
    "accent": "#e07b39",
    "muted": "#9aa5b1",
    "good": "#2e7d5b",
    "bad": "#b3392f",
}
