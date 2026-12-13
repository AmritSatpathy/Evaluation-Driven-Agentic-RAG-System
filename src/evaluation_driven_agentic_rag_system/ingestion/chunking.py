"""Deterministic chunk windows over the normalized document."""

import re
from bisect import bisect_left, bisect_right
from collections.abc import Iterator, Sequence
from itertools import groupby

from .models import (
    Chunk,
    ChunkConfig,
    ChunkStrategy,
    Document,
    ParsedDocument,
    Section,
    stable_id,
)

_LEXICAL_TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_BREAKS = (re.compile(r"\n\s*\n"), re.compile(r"\n"), re.compile(r"\s+"))


def _preferred_end(breaks: tuple[list[int], ...], minimum: int, maximum: int) -> int:
    for positions in breaks:
        i = bisect_right(positions, maximum) - 1
        if i >= 0 and positions[i] >= minimum:
            return positions[i]
    return maximum


def _windows(
    text: str, code: list[tuple[int, int]], config: ChunkConfig
) -> Iterator[tuple[int, int, bool]]:
    if config.strategy == ChunkStrategy.TOKEN:
        starts = [match.start() for match in _LEXICAL_TOKEN.finditer(text)]
        boundaries: Sequence[int] = [0, *starts[1:], len(text)]
    else:
        boundaries = range(len(text) + 1)

    # Convert code ranges to whole units, coalescing adjacent rounded spans as needed.
    protected: list[tuple[int, int]] = []
    for begin, end in code:
        low = bisect_right(boundaries, begin) - 1
        high = bisect_left(boundaries, end)
        if protected and low < protected[-1][1]:
            protected[-1] = (protected[-1][0], max(high, protected[-1][1]))
        else:
            protected.append((low, high))
    code_starts = [low for low, _ in protected]
    breaks = (
        tuple([match.end() for match in pattern.finditer(text)] for pattern in _BREAKS)
        if config.strategy in {ChunkStrategy.RECURSIVE, ChunkStrategy.HEADING}
        else ()
    )

    def containing(position: int) -> tuple[int, int] | None:
        index = bisect_right(code_starts, position) - 1
        if index >= 0:
            low, high = protected[index]
            if low < position < high:
                return low, high
        return None

    start, last = 0, len(boundaries) - 1
    while start < last:
        end = min(last, start + config.size)
        if breaks and end < last:
            minimum = start + max(config.overlap + 1, config.size // 2)
            end = _preferred_end(breaks, minimum, end)
        containing_end = containing(end)
        if containing_end is not None:
            low, high = containing_end
            end = low if low > start else high
        oversized = end - start > config.size
        real_start, real_end = boundaries[start], boundaries[end]
        if text[real_start:real_end].strip():
            yield real_start, real_end, oversized
        if end == last:
            break
        candidate = end if oversized else max(start + 1, end - config.overlap)
        containing_start = containing(candidate)
        if containing_start is not None:
            low, high = containing_start
            candidate = low if low > start else high
        # An overlap that only precedes the next protected block can re-emit a window.
        if containing_end is not None and end == containing_end[0]:
            candidate = end
        start = candidate


def chunk_document(document: Document, parsed: ParsedDocument) -> Iterator[Chunk]:
    config = document.chunk_config
    sections = parsed.sections
    if config.strategy == ChunkStrategy.HEADING:
        groups = ((section,) for section in sections)
    else:
        groups = (
            tuple(group)
            for _, group in groupby(sections, key=lambda section: section.page)
        )
    normalized = parsed.text
    for group in groups:
        base = group[0].start
        text = normalized[base : group[-1].end]
        starts = [section.start for section in group]
        code = [
            (section.start - base + begin, section.start - base + end)
            for section in group
            for begin, end in section.code_spans
        ]
        for left, right, oversized in _windows(text, code, config):
            start, end = base + left, base + right
            first_content = (
                start + len(text[left:right]) - len(text[left:right].lstrip())
            )
            section: Section = group[bisect_right(starts, first_content) - 1]
            chunk_id = stable_id(
                "chunk-v1",
                document.document_id,
                config.strategy.value,
                config.size,
                config.overlap,
                start,
                end,
                text[left:right],
            )
            yield Chunk(
                chunk_id,
                document.document_id,
                document.document_id,
                document.source.source,
                document.source.version,
                document.title,
                text[left:right],
                start,
                end,
                section.heading,
                section.page,
                oversized,
            )
