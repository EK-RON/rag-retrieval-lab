"""Fetch and parse the corpus.

A RAG system is only as good as what it ingests, and ingestion is where most of
the silent damage happens: metadata thrown away, structure flattened, boilerplate
indexed as if it were content. This module keeps three things that matter later:

* **Metadata** (PEP number, title, status, type) — so answers can cite a real
  document and so withdrawn proposals can be excluded from the index.
* **Section structure** — so the structural chunker has boundaries to respect
  instead of guessing every 900 characters.
* **Provenance** — every chunk knows which document and which section it came
  from, which is what makes a citation verifiable rather than decorative.
"""

from __future__ import annotations

import io
import logging
import re
import tarfile
from dataclasses import dataclass, field

import pandas as pd
import requests

from src import config

logger = logging.getLogger(__name__)

# RST headers in PEPs are "Key: value", continued on indented lines.
_HEADER_RE = re.compile(r"^([A-Za-z-]+):\s*(.*)$")
# A section heading is a line followed by a line of ===== or ----- of similar length.
_UNDERLINE_RE = re.compile(r"^([=\-~^\"'`#*+]{3,})\s*$")


@dataclass
class Section:
    """One titled part of a document — the natural unit of a technical answer."""

    title: str
    text: str
    order: int


@dataclass
class Document:
    """A parsed PEP: metadata, full text, and its sections."""

    doc_id: str                   # "PEP-0257"
    number: int
    title: str
    status: str
    pep_type: str
    created: str
    text: str
    sections: list = field(default_factory=list)

    @property
    def url(self) -> str:
        return f"https://peps.python.org/pep-{self.number:04d}/"

    @property
    def citation(self) -> str:
        return f"{self.doc_id}: {self.title}"


# --------------------------------------------------------------------------- #
# Acquisition
# --------------------------------------------------------------------------- #
def download(force: bool = False):
    """Fetch the corpus archive once and cache it."""
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    target = config.CORPUS_ARCHIVE
    if target.exists() and not force and target.stat().st_size > 1_000_000:
        logger.info("Corpus archive already present")
        return target

    logger.info("Downloading corpus from %s", config.CORPUS_URL)
    response = requests.get(config.CORPUS_URL, stream=True, timeout=180)
    response.raise_for_status()
    with open(target, "wb") as fh:
        for chunk in response.iter_content(1 << 20):
            fh.write(chunk)
    logger.info("Downloaded %.1f MB", target.stat().st_size / 1e6)
    return target


def _iter_archive_members(path):
    """Yield (filename, text) for every PEP source file in the archive."""
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            name = member.name
            if not re.search(r"/pep-\d+\.(rst|txt)$", name):
                continue
            handle = archive.extractfile(member)
            if handle is None:
                continue
            raw = handle.read()
            yield name.rsplit("/", 1)[-1], raw.decode("utf-8", errors="replace")


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def parse_headers(text: str) -> tuple[dict, str]:
    """Split the RFC-822 style header block from the body.

    Returns (headers, body). Continuation lines — an author list spilling over
    several indented lines — are folded into the preceding key.
    """
    headers: dict = {}
    lines = text.splitlines()
    last_key = None
    body_start = 0

    for i, line in enumerate(lines):
        if not line.strip():
            # A blank line ends the header block, but only once we have one.
            if headers:
                body_start = i + 1
                break
            continue
        match = _HEADER_RE.match(line)
        if match:
            last_key = match.group(1).strip()
            headers[last_key] = match.group(2).strip()
        elif line.startswith((" ", "\t")) and last_key:
            headers[last_key] += " " + line.strip()
        else:
            body_start = i
            break

    return headers, "\n".join(lines[body_start:])


def parse_sections(body: str) -> list:
    """Split a body into titled sections on RST underline headings.

    Content before the first heading becomes a "Preamble" section rather than
    being discarded — abstracts live there, and abstracts answer questions.
    """
    lines = body.splitlines()
    boundaries = []

    for i in range(len(lines) - 1):
        title = lines[i].strip()
        underline = lines[i + 1]
        if (title and _UNDERLINE_RE.match(underline)
                and len(underline.strip()) >= max(3, len(title) - 2)
                and not title.startswith((" ", "\t"))):
            boundaries.append((i, title))

    sections = []
    if not boundaries:
        cleaned = body.strip()
        return [Section(title="Body", text=cleaned, order=0)] if cleaned else []

    preamble = "\n".join(lines[:boundaries[0][0]]).strip()
    if preamble:
        sections.append(Section(title="Preamble", text=preamble, order=0))

    for index, (line_no, title) in enumerate(boundaries):
        end = boundaries[index + 1][0] if index + 1 < len(boundaries) else len(lines)
        text = "\n".join(lines[line_no + 2:end]).strip()
        if text:
            sections.append(Section(title=title, text=text, order=len(sections)))
    return sections


def parse_document(filename: str, text: str) -> Document | None:
    """Turn one raw PEP file into a Document, or None if it is unusable."""
    match = re.search(r"pep-(\d+)", filename)
    if not match:
        return None
    number = int(match.group(1))

    headers, body = parse_headers(text)
    title = headers.get("Title", "").strip()
    if not title or not body.strip():
        return None

    return Document(
        doc_id=f"PEP-{number:04d}",
        number=number,
        title=title,
        status=headers.get("Status", "Unknown").strip(),
        pep_type=headers.get("Type", "Unknown").strip(),
        created=headers.get("Created", "").strip(),
        text=body.strip(),
        sections=parse_sections(body),
    )


# --------------------------------------------------------------------------- #
# The upstream repository ships its own test fixtures as PEP 9000+, and a few
# reserved numbers hold placeholder text. Neither is corpus content, and both
# would show up as confidently-cited nonsense in an answer.
MIN_DOCUMENT_CHARS = 500
FIXTURE_NUMBER_FLOOR = 9000


def load_corpus(force: bool = False,
                exclude_statuses: set | None = None) -> list:
    """Return every usable document, with dead proposals and fixtures removed."""
    exclude = config.EXCLUDE_STATUSES if exclude_statuses is None else exclude_statuses
    archive = download(force=force)

    documents, skipped = [], 0
    for filename, text in _iter_archive_members(archive):
        document = parse_document(filename, text)
        if document is None:
            skipped += 1
            continue
        if (document.status in exclude
                or document.number >= FIXTURE_NUMBER_FLOOR
                or len(document.text) < MIN_DOCUMENT_CHARS):
            skipped += 1
            continue
        documents.append(document)

    documents.sort(key=lambda d: d.number)
    logger.info("Corpus: %d documents kept, %d skipped, %d sections",
                len(documents), skipped, sum(len(d.sections) for d in documents))
    return documents


def corpus_summary(documents: list) -> pd.DataFrame:
    """Composition of the corpus, for the report."""
    frame = pd.DataFrame([
        {"doc_id": d.doc_id, "status": d.status, "type": d.pep_type,
         "chars": len(d.text), "sections": len(d.sections)}
        for d in documents
    ])
    summary = frame.groupby("type").agg(
        documents=("doc_id", "count"),
        total_chars=("chars", "sum"),
        median_chars=("chars", "median"),
        median_sections=("sections", "median"),
    ).sort_values("documents", ascending=False)
    return summary.round(0).astype(int).reset_index()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    docs = load_corpus()
    print(corpus_summary(docs).to_string(index=False))
    sample = next(d for d in docs if d.number == 257)
    print(f"\n{sample.citation}  ({sample.status}, {sample.pep_type})")
    print("sections:", [s.title for s in sample.sections][:8])
