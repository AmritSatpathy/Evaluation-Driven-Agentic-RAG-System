import re
from dataclasses import replace

import pytest

from evaluation_driven_agentic_rag_system.ingestion.chunking import chunk_document
from evaluation_driven_agentic_rag_system.ingestion.models import (
    ChunkConfig,
    ChunkStrategy,
    Document,
    DocumentFormat,
    SourceSpec,
)
from evaluation_driven_agentic_rag_system.ingestion.parsers import parse_document

SOURCE = SourceSpec("fixture.md", "1", DocumentFormat.MARKDOWN)
DOCUMENT = Document(
    SOURCE.document_id,
    SOURCE,
    "Fixture",
    "sha",
    "time",
    ChunkConfig(),
    "normalized-sha",
)


@pytest.mark.parametrize("strategy", list(ChunkStrategy))
def test_strategies_have_deterministic_ids_offsets_and_whole_code(strategy):
    raw = b"# Heading\n\nA section with prose. Another line.\n\n```\ncode = 123\n```\n\n## Next\nlast line"
    parsed = parse_document(raw, DocumentFormat.MARKDOWN)
    config = ChunkConfig(strategy, 10, 2)
    document = replace(DOCUMENT, chunk_config=config)
    chunks = list(chunk_document(document, parsed))
    assert chunks == list(chunk_document(document, parsed))
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)
    assert all(parsed.text[c.char_start : c.char_end] == c.text for c in chunks)
    assert all(c.parent_id == c.document_id == SOURCE.document_id for c in chunks)
    assert all(
        c.source == "fixture.md" and c.version == "1" and c.title == "Fixture"
        for c in chunks
    )
    assert any("```\ncode = 123\n```" in chunk.text for chunk in chunks)
    section = parsed.sections[0]
    start, end = (section.start + offset for offset in section.code_spans[0])
    assert not any(
        start < c.char_start < end or start < c.char_end < end for c in chunks
    )
    assert {
        i
        for c in chunks
        for i in range(c.char_start, c.char_end)
        if not parsed.text[i].isspace()
    } == {i for i, char in enumerate(parsed.text) if not char.isspace()}
    if strategy == ChunkStrategy.HEADING:
        assert all(
            not (c.char_start < parsed.sections[1].start < c.char_end) for c in chunks
        )
    if strategy == ChunkStrategy.FIXED:
        assert any(c.oversized for c in chunks)


def test_fixed_windows_overlap_and_token_windows_count_lexical_units():
    parsed = parse_document(b"alpha beta gamma delta", DocumentFormat.TEXT)
    chunks = list(
        chunk_document(
            replace(DOCUMENT, chunk_config=ChunkConfig(ChunkStrategy.FIXED, 10, 3)),
            parsed,
        )
    )
    assert chunks[0].text == "alpha beta"
    assert chunks[1].char_start == 7
    chunks = list(
        chunk_document(
            replace(DOCUMENT, chunk_config=ChunkConfig(ChunkStrategy.TOKEN, 2, 1)),
            parsed,
        )
    )
    assert [re.findall(r"\w+", c.text) for c in chunks] == [
        ["alpha", "beta"],
        ["beta", "gamma"],
        ["gamma", "delta"],
    ]


def test_recursive_prefers_paragraph_boundary_inside_window():
    parsed = parse_document(b"123456\n\n789012 ABCDEF", DocumentFormat.TEXT)
    chunks = list(
        chunk_document(
            replace(DOCUMENT, chunk_config=ChunkConfig(ChunkStrategy.RECURSIVE, 12, 0)),
            parsed,
        )
    )
    assert chunks[0].text == "123456\n\n"


@pytest.mark.parametrize("size, overlap", [(0, 0), (5, 5), (3, -1)])
def test_invalid_config(size, overlap):
    with pytest.raises(ValueError):
        ChunkConfig(size=size, overlap=overlap)
