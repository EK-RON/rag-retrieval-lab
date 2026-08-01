"""Tests for ingestion, chunking, and the integrity of the evaluation set.

The last of those matters more than it looks. A typo in a label makes one
question permanently unanswerable and drags every score down for reasons no
amount of retrieval tuning will fix, so the eval set is validated in CI like
any other artefact.
"""

from __future__ import annotations

import json

import pytest

from src import config
from src.chunking import STRATEGIES, chunk_corpus
from src.corpus import Document, Section, parse_document, parse_headers, parse_sections

RAW_PEP = """PEP: 257
Title: Docstring Conventions
Author: David Goodger <goodger@python.org>,
        Guido van Rossum <guido@python.org>
Status: Active
Type: Informational
Created: 29-May-2001


Abstract
========

This PEP documents the semantics and conventions associated with Python
docstrings. It is quite long so that the chunker has something to work with,
and it repeats itself a little for the same reason.


Rationale
=========

The aim of this PEP is to standardize the high-level structure of docstrings.
The PEP contains conventions, not laws or syntax. Conventions are useful
because they let a reader predict where information will be.


What is a Docstring?
====================

A docstring is a string literal that occurs as the first statement in a
module, function, class, or method definition. Such a docstring becomes the
__doc__ special attribute of that object. String literals occurring elsewhere
in Python code may also act as documentation, though they are not recognised
by the compiler and are not accessible as runtime object attributes.
"""


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def test_headers_are_parsed():
    headers, body = parse_headers(RAW_PEP)
    assert headers["PEP"] == "257"
    assert headers["Title"] == "Docstring Conventions"
    assert headers["Status"] == "Active"
    assert body.lstrip().startswith("Abstract")


def test_continuation_lines_are_folded_into_the_previous_key():
    """The author list spills over an indented line and must not become a key."""
    headers, _ = parse_headers(RAW_PEP)
    assert "goodger@python.org" in headers["Author"]
    assert "guido@python.org" in headers["Author"]
    assert len(headers) == 6          # PEP, Title, Author, Status, Type, Created


def test_sections_are_split_on_underlined_headings():
    _, body = parse_headers(RAW_PEP)
    sections = parse_sections(body)
    assert [s.title for s in sections] == ["Abstract", "Rationale", "What is a Docstring?"]
    assert "string literal" in sections[-1].text


def test_content_before_the_first_heading_is_kept_as_preamble():
    """Abstracts often sit above the first heading, and abstracts answer questions."""
    body = "Some framing text.\n\nBody\n====\n\nThe body."
    sections = parse_sections(body)
    assert sections[0].title == "Preamble"
    assert "framing text" in sections[0].text


def test_document_without_headings_still_yields_one_section():
    sections = parse_sections("Just a paragraph with no headings at all.")
    assert len(sections) == 1 and sections[0].title == "Body"


def test_parse_document_builds_metadata_and_url():
    document = parse_document("pep-0257.rst", RAW_PEP)
    assert document.doc_id == "PEP-0257"
    assert document.number == 257
    assert document.status == "Active"
    assert document.url == "https://peps.python.org/pep-0257/"
    assert "PEP-0257" in document.citation and "Docstring" in document.citation


def test_parse_document_rejects_a_file_without_a_title():
    assert parse_document("pep-0999.rst", "PEP: 999\nStatus: Draft\n\n") is None


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #
@pytest.fixture
def document() -> Document:
    return parse_document("pep-0257.rst", RAW_PEP)


@pytest.mark.parametrize("strategy", sorted(STRATEGIES))
def test_every_strategy_produces_chunks_with_provenance(document, strategy):
    chunks = chunk_corpus([document], strategy)
    assert chunks, strategy
    for chunk in chunks:
        assert chunk.doc_id == "PEP-0257"
        assert chunk.doc_title == "Docstring Conventions"
        assert chunk.strategy == strategy
        assert chunk.text.strip()
        assert chunk.chunk_id.startswith("PEP-0257#")


@pytest.mark.parametrize("strategy", sorted(STRATEGIES))
def test_no_chunk_is_below_the_minimum_length(document, strategy):
    """Very short chunks are context-free and pollute the index."""
    for chunk in chunk_corpus([document], strategy):
        assert len(chunk.text) >= config.MIN_CHUNK_CHARS


def test_structural_chunking_keeps_section_titles(document):
    chunks = chunk_corpus([document], "structural")
    titles = {c.section for c in chunks}
    assert "Abstract" in titles
    assert "What is a Docstring?" in titles


def test_other_strategies_do_not_claim_section_titles(document):
    for strategy in ("fixed", "sentence", "recursive"):
        sections = {c.section for c in chunk_corpus([document], strategy)}
        assert sections == {"full text"}, strategy


def test_fixed_chunks_overlap(document):
    """Overlap exists so a sentence cut in half is still findable from one side."""
    chunks = chunk_corpus([document], "fixed")
    if len(chunks) < 2:
        pytest.skip("fixture too short to produce two fixed chunks")
    tail = chunks[0].text[-config.CHUNK_OVERLAP // 2:]
    assert tail[:40] in chunks[1].text


def test_with_context_prefixes_title_and_section(document):
    chunk = chunk_corpus([document], "structural")[0]
    context = chunk.with_context()
    assert context.startswith("Docstring Conventions")
    assert chunk.section in context


def test_unknown_strategy_is_rejected(document):
    with pytest.raises(KeyError, match="Unknown chunking strategy"):
        chunk_corpus([document], "semantic-magic")


# --------------------------------------------------------------------------- #
# Evaluation set integrity
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def evalset() -> dict:
    return json.loads((config.EVALSET_DIR / "questions.json").read_text(encoding="utf-8"))


def test_question_ids_are_unique(evalset):
    ids = [q["id"] for q in evalset["questions"]]
    assert len(ids) == len(set(ids))


def test_every_question_is_well_formed(evalset):
    for question in evalset["questions"]:
        assert question["question"].strip()
        assert question["relevant"], question["id"]
        assert question["type"] in {"lexical", "semantic", "multi"}, question["id"]
        assert question["category"], question["id"]


def test_relevant_ids_look_like_document_ids(evalset):
    """Labels are document-level by design; a chunk id here would be a bug."""
    for question in evalset["questions"]:
        for doc_id in question["relevant"]:
            assert doc_id.startswith("PEP-"), question["id"]
            assert "#" not in doc_id, f"{question['id']} labels a chunk, not a document"


def test_multi_questions_actually_have_several_targets(evalset):
    for question in evalset["questions"]:
        if question["type"] == "multi":
            assert len(question["relevant"]) > 1, question["id"]


def test_the_set_covers_every_question_type(evalset):
    types = {q["type"] for q in evalset["questions"]}
    assert types == {"lexical", "semantic", "multi"}
