"""Chunking — the hyperparameter everyone sets by folklore.

"Use 512 tokens with 50 overlap" is the most repeated advice in RAG and almost
nobody measures it. Four strategies are implemented here so they can be
compared on the same evaluation set, with the answer reported rather than
assumed:

* **fixed** — cut every N characters with an overlap. Cheap, and it splits
  sentences, tables and code blocks down the middle.
* **sentence** — pack whole sentences up to a budget. Never splits mid-sentence,
  but happily merges the end of one topic with the start of the next.
* **recursive** — split on the largest natural boundary that fits, falling back
  through paragraphs, then lines, then sentences. The LangChain default, and a
  reasonable one.
* **structural** — respect the document's own section headings, splitting only
  sections that exceed the budget. Uses information the other three throw away.

Every chunk carries its provenance: which document, which section, which
position. That is what turns a citation into something a reader can verify.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from src import config
from src.corpus import Document

logger = logging.getLogger(__name__)

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
_PARAGRAPH_RE = re.compile(r"\n\s*\n")


@dataclass
class Chunk:
    """A retrievable passage that knows where it came from."""

    chunk_id: str
    doc_id: str
    doc_title: str
    section: str
    text: str
    position: int
    strategy: str

    @property
    def citation(self) -> str:
        return f"{self.doc_id} § {self.section}"

    def with_context(self) -> str:
        """The text a retriever sees.

        Prefixing the document title and section is a cheap and unreasonably
        effective trick: a chunk reading "the value must be a string" is
        meaningless alone, and findable once it says which PEP and which
        section it belongs to.
        """
        return f"{self.doc_title} — {self.section}\n\n{self.text}"


# --------------------------------------------------------------------------- #
# Strategies
# --------------------------------------------------------------------------- #
def _emit(pieces: list, document: Document, section: str, strategy: str,
          start: int) -> list:
    """Wrap raw strings into Chunks, dropping anything too short to be useful."""
    chunks = []
    for text in pieces:
        text = text.strip()
        if len(text) < config.MIN_CHUNK_CHARS:
            continue
        position = start + len(chunks)
        chunks.append(Chunk(
            chunk_id=f"{document.doc_id}#{strategy}#{position}",
            doc_id=document.doc_id, doc_title=document.title,
            section=section, text=text, position=position, strategy=strategy,
        ))
    return chunks


def chunk_fixed(document: Document, size: int = config.CHUNK_SIZE,
                overlap: int = config.CHUNK_OVERLAP) -> list:
    """Fixed-width windows with overlap, ignoring all structure."""
    text = document.text
    step = max(1, size - overlap)
    pieces = [text[start:start + size] for start in range(0, len(text), step)]
    return _emit(pieces, document, "full text", "fixed", 0)


def chunk_sentence(document: Document, size: int = config.CHUNK_SIZE) -> list:
    """Pack whole sentences up to the budget."""
    sentences = _SENTENCE_RE.split(document.text)
    pieces, current = [], ""
    for sentence in sentences:
        if current and len(current) + len(sentence) + 1 > size:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return _emit(pieces, document, "full text", "sentence", 0)


def _recursive_split(text: str, size: int, separators: list) -> list:
    """Split on the coarsest separator that produces pieces under the budget."""
    if len(text) <= size or not separators:
        return [text]

    separator, *rest = separators
    parts = re.split(separator, text) if separator else list(text)

    pieces, current = [], ""
    for part in parts:
        candidate = f"{current}\n\n{part}" if current else part
        if len(candidate) <= size:
            current = candidate
            continue
        if current:
            pieces.append(current)
        # A single part still over budget goes down a level.
        pieces.extend(_recursive_split(part, size, rest) if len(part) > size else [part])
        current = ""
    if current:
        pieces.append(current)
    return pieces


def chunk_recursive(document: Document, size: int = config.CHUNK_SIZE) -> list:
    """Fall through paragraph, line then sentence boundaries."""
    separators = [_PARAGRAPH_RE.pattern, r"\n", _SENTENCE_RE.pattern, ""]
    pieces = _recursive_split(document.text, size, separators)
    return _emit(pieces, document, "full text", "recursive", 0)


def chunk_structural(document: Document,
                     max_chars: int = config.MAX_CHUNK_CHARS) -> list:
    """One chunk per section; oversized sections split recursively.

    The document already tells us where the topic boundaries are. Every other
    strategy discards that and tries to infer them from character counts.
    """
    chunks: list = []
    for section in document.sections:
        if len(section.text) <= max_chars:
            chunks.extend(_emit([section.text], document, section.title,
                                "structural", len(chunks)))
            continue
        pieces = _recursive_split(
            section.text, config.CHUNK_SIZE,
            [_PARAGRAPH_RE.pattern, r"\n", _SENTENCE_RE.pattern, ""],
        )
        chunks.extend(_emit(pieces, document, section.title, "structural", len(chunks)))
    return chunks


STRATEGIES = {
    "fixed": chunk_fixed,
    "sentence": chunk_sentence,
    "recursive": chunk_recursive,
    "structural": chunk_structural,
}


def chunk_corpus(documents: list, strategy: str = config.DEFAULT_STRATEGY) -> list:
    """Apply one strategy across the whole corpus."""
    if strategy not in STRATEGIES:
        raise KeyError(f"Unknown chunking strategy '{strategy}'. "
                       f"Available: {sorted(STRATEGIES)}")
    function = STRATEGIES[strategy]

    chunks: list = []
    for document in documents:
        chunks.extend(function(document))
    logger.info("%-11s -> %6d chunks, median %4d chars",
                strategy, len(chunks),
                int(sorted(len(c.text) for c in chunks)[len(chunks) // 2]) if chunks else 0)
    return chunks


def strategy_stats(documents: list) -> "list":
    """Descriptive comparison. Not evidence — that comes from the eval set.

    Reported alongside the retrieval scores precisely to make the point that
    chunk-length statistics tell you nothing about whether retrieval works.
    """
    import numpy as np

    rows = []
    for strategy in config.CHUNK_STRATEGIES:
        chunks = chunk_corpus(documents, strategy)
        lengths = np.array([len(c.text) for c in chunks])
        rows.append({
            "strategy": strategy,
            "chunks": len(chunks),
            "median_chars": int(np.median(lengths)),
            "p90_chars": int(np.percentile(lengths, 90)),
            "chars_indexed": int(lengths.sum()),
            "sections_preserved": strategy == "structural",
        })
    return rows
