"""Generation — with citations, and a grounding check that does not need an LLM.

The generator is the smallest and least interesting part of a RAG system, and
it is treated that way here. It is pluggable, optional, and never required to
run the evaluation:

* **anthropic** — a real generator, used when `anthropic` is installed and
  `ANTHROPIC_API_KEY` is set.
* **extractive** — selects and stitches the most query-relevant sentences from
  the retrieved chunks. It cannot hallucinate, because it cannot write anything
  that is not already in the context. Not as fluent, and perfectly adequate for
  demonstrating that the retrieval works.

Both return the same object, with the same citations, so everything downstream
is backend-agnostic.

**Grounding.** The failure mode people actually fear is a fluent answer that the
sources do not support. The check here is deliberately cheap and deterministic:
measure what share of the answer's content words appear in the retrieved
context. It is not a semantic entailment check and does not claim to be — but
it catches the blatant case, it runs offline, and unlike an LLM-as-judge it
gives the same number every time.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field

from src import config
from src.retrieval import tokenize

logger = logging.getLogger(__name__)

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being", "to",
    "of", "in", "on", "for", "with", "as", "by", "that", "this", "these",
    "those", "it", "its", "and", "or", "but", "if", "then", "than", "so",
    "such", "can", "may", "will", "would", "should", "must", "not", "no",
    "you", "your", "we", "our", "i", "do", "does", "did", "have", "has", "had",
    "from", "at", "which", "what", "how", "when", "where", "why", "there",
}


@dataclass
class Answer:
    """A generated answer with everything needed to check it."""

    question: str
    text: str
    citations: list = field(default_factory=list)
    backend: str = "extractive"
    grounding: float = 0.0
    context_chunks: list = field(default_factory=list)

    def render(self) -> str:
        lines = [self.text, ""]
        if self.citations:
            lines.append("Sources:")
            lines += [f"  [{i}] {c}" for i, c in enumerate(self.citations, start=1)]
        lines.append(f"\n(backend: {self.backend}, grounding: {self.grounding:.0%})")
        return "\n".join(lines)


def build_context(results: list, max_chunks: int = config.MAX_CONTEXT_CHUNKS) -> tuple:
    """Format retrieved chunks as numbered context, and return the citations.

    Numbering the passages is what makes a citation instruction enforceable:
    the model can be told to cite [2], and [2] can be checked.
    """
    selected = results[:max_chunks]
    blocks, citations = [], []
    for index, result in enumerate(selected, start=1):
        chunk = result.chunk
        citations.append(f"{chunk.citation} — {chunk.doc_title}")
        blocks.append(f"[{index}] {chunk.citation}\n{chunk.text}")
    return "\n\n".join(blocks), citations, selected


def grounding_score(answer: str, context: str) -> float:
    """Share of the answer's content words that appear in the context.

    A deliberately blunt instrument. It will not catch a subtly wrong claim
    assembled from words that are all present, and it is not sold as doing so.
    What it does catch is the answer written from the model's own memory
    instead of the retrieved passages, which is the common failure — and it
    does it deterministically, offline, in microseconds.
    """
    answer_terms = {t for t in tokenize(answer) if t not in _STOPWORDS and len(t) > 2}
    if not answer_terms:
        return 0.0
    context_terms = set(tokenize(context))
    return len(answer_terms & context_terms) / len(answer_terms)


# --------------------------------------------------------------------------- #
# Backends
# --------------------------------------------------------------------------- #
class ExtractiveGenerator:
    """Select the sentences from context that best match the query.

    Structurally incapable of hallucinating: every sentence it emits is copied
    from a retrieved passage. That property is why it is the default — a
    demonstration of retrieval quality should not be confounded by generator
    quality.
    """

    name = "extractive"

    def generate(self, question: str, context: str, citations: list,
                 max_sentences: int = 4) -> str:
        query_terms = {t for t in tokenize(question) if t not in _STOPWORDS}

        # Split on the passage markers, not on blank lines: chunk bodies contain
        # their own paragraph breaks, and splitting on those loses the marker
        # for every paragraph after the first — so most sentences came back
        # uncited.
        scored = []
        blocks = re.split(r"\n\n(?=\[\d+\])", context)
        for block in blocks:
            marker = re.match(r"^\[(\d+)\]", block)
            label = marker.group(1) if marker else None
            body = re.sub(r"^\[\d+\][^\n]*\n", "", block)
            for sentence in _SENTENCE_RE.split(body):
                sentence = " ".join(sentence.split())
                if len(sentence) < 40:
                    continue
                terms = set(tokenize(sentence))
                overlap = len(query_terms & terms)
                if overlap:
                    # Normalise by length so a long paragraph does not win on
                    # word count alone.
                    scored.append((overlap / (1 + len(terms) ** 0.5), sentence, label))

        scored.sort(key=lambda item: -item[0])
        if not scored:
            return "The retrieved passages do not appear to answer this question."

        picked, seen = [], set()
        for _, sentence, label in scored:
            key = sentence[:60].lower()
            if key in seen:
                continue
            seen.add(key)
            picked.append(f"{sentence} [{label}]" if label else sentence)
            if len(picked) == max_sentences:
                break
        return " ".join(picked)


class AnthropicGenerator:
    """A real generator, used when the library and an API key are present."""

    name = "anthropic"
    PROMPT = (
        "Answer the question using ONLY the numbered passages below. "
        "Cite the passage number in square brackets after each claim, like [2]. "
        "If the passages do not contain the answer, say so plainly instead of "
        "guessing — a wrong answer is worse than no answer.\n\n"
        "Passages:\n{context}\n\nQuestion: {question}"
    )

    def __init__(self, model: str = config.ANTHROPIC_MODEL):
        self.model = model
        self.client_ = None

    def _load(self):
        if self.client_ is not None:
            return
        try:
            import anthropic
        except ImportError as exc:
            raise ImportError(
                "The anthropic backend needs an optional dependency.\n"
                "  pip install anthropic\n"
                "The default 'extractive' backend needs neither a key nor a network."
            ) from exc
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        self.client_ = anthropic.Anthropic()

    def generate(self, question: str, context: str, citations: list) -> str:
        self._load()
        response = self.client_.messages.create(
            model=self.model,
            max_tokens=config.MAX_ANSWER_TOKENS,
            messages=[{"role": "user",
                       "content": self.PROMPT.format(context=context, question=question)}],
        )
        return "".join(block.text for block in response.content if block.type == "text")


def build_generator(backend: str = config.LLM_BACKEND):
    """Resolve the backend, falling back rather than failing.

    "auto" prefers a real generator and quietly uses the extractive one when
    the key or the library is missing — so a clone of this repository runs end
    to end for someone who has neither.
    """
    if backend == "extractive":
        return ExtractiveGenerator()
    if backend == "anthropic":
        return AnthropicGenerator()
    if backend == "auto":
        if os.environ.get("ANTHROPIC_API_KEY"):
            try:
                generator = AnthropicGenerator()
                generator._load()
                return generator
            except Exception as exc:  # noqa: BLE001
                logger.warning("Falling back to extractive generation: %s", exc)
        return ExtractiveGenerator()
    raise KeyError(f"Unknown generator backend '{backend}'")


# --------------------------------------------------------------------------- #
class RAGPipeline:
    """Retrieve, then generate, then check that the answer is grounded."""

    def __init__(self, retriever, generator=None,
                 max_chunks: int = config.MAX_CONTEXT_CHUNKS):
        self.retriever = retriever
        self.generator = generator or build_generator()
        self.max_chunks = max_chunks

    def answer(self, question: str, k: int | None = None) -> Answer:
        results = self.retriever.search(question, k=k or config.TOP_K)
        context, citations, selected = build_context(results, self.max_chunks)
        if not selected:
            return Answer(question=question, text="Nothing relevant was retrieved.",
                          backend=self.generator.name)

        text = self.generator.generate(question, context, citations)
        return Answer(
            question=question, text=text, citations=citations,
            backend=self.generator.name,
            grounding=grounding_score(text, context),
            context_chunks=[r.chunk for r in selected],
        )
