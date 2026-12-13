"""Extract normalized sections while preserving preformatted text."""

import re
from collections.abc import Iterator
from io import BytesIO

from bs4 import BeautifulSoup, Comment, NavigableString, Tag
from markdown_it import MarkdownIt
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from .models import DocumentFormat, ParsedDocument, Section

_HEADINGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
_HTML_BLOCKS = frozenset(
    {
        "blockquote",
        "dd",
        "div",
        "dl",
        "dt",
        "hr",
        "li",
        "ol",
        "p",
        "section",
        "table",
        "ul",
    }
)
_HTML_BOILERPLATE = (
    "body > header, nav, footer, script, style, template, noscript, aside, form, "
    "#docNavTop, #docNavBottom, .navheader, .navfooter, .headerlink, .anchorjs-link, "
    "[hidden], [aria-hidden=true]"
)


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")


def _markdown(text: str) -> tuple[str | None, list[Section]]:
    # Hugo/Jekyll front matter is metadata. Keep YAML rendering and includes out of the parser.
    parts = text.split("\n")
    lines = [line + "\n" for line in parts[:-1]] + ([parts[-1]] if parts[-1] else [])
    if lines and lines[0].strip() == "---":
        end = next(
            (i for i, line in enumerate(lines[1:], 1) if line.strip() == "---"), None
        )
        if end is not None and any(
            re.match(r"^[\w-]+:", line) for line in lines[1:end]
        ):
            lines = lines[end + 1 :]
    tokens = MarkdownIt("commonmark").parse("".join(lines))
    sections: list[Section] = []
    title = heading = None
    begin = 0
    code: list[tuple[int, int]] = []
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))

    def emit(end: int) -> None:
        content = "".join(lines[begin:end]).rstrip("\n")
        if content.strip():
            sections.append(
                Section(
                    content,
                    0,
                    heading,
                    code_spans=tuple((a, min(b, len(content))) for a, b in code),
                )
            )

    for index, token in enumerate(tokens):
        if token.map is None:
            continue
        start, end = token.map
        if token.type == "heading_open" and token.level == 0:
            emit(start)
            begin = start
            heading = tokens[index + 1].content.strip()
            if title is None and token.tag == "h1":
                title = heading
            code = []
        elif token.type in {"fence", "code_block"}:
            code.append(
                (offsets[start] - offsets[begin], offsets[end] - offsets[begin])
            )
    emit(len(lines))
    return title, sections


def _html_events(node: Tag) -> Iterator[tuple[str, str]]:
    for child in node.children:
        if isinstance(child, Comment):
            continue
        if isinstance(child, NavigableString):
            yield "text", re.sub(r"\s+", " ", str(child))
        elif isinstance(child, Tag):
            name = child.name
            if name in _HEADINGS:
                yield "heading", child.get_text(" ", strip=True)
            elif name == "pre":
                yield "code", _normalize_newlines(child.get_text())
            elif name in {"br", "img"}:
                value = child.get("alt")
                yield "text", "\n" if name == "br" else str(value or "")
            else:
                if name in _HTML_BLOCKS:
                    yield "text", "\n"
                yield from _html_events(child)
                if name in _HTML_BLOCKS or name == "tr":
                    yield "text", "\n"
                elif name in {"td", "th"} and child.find_next_sibling(["td", "th"]):
                    yield "text", " | "


def _html(text: str) -> tuple[str | None, list[Section]]:
    soup = BeautifulSoup(text, "html.parser")
    for node in reversed(soup.select(_HTML_BOILERPLATE)):
        node.decompose()
    root = soup.select_one("#docContent, main") or soup.article or soup.body or soup
    h1 = root.find("h1")
    title = (
        h1.get_text(" ", strip=True)
        if h1
        else soup.title.get_text(" ", strip=True)
        if soup.title
        else None
    )
    sections: list[Section] = []
    heading = None
    parts: list[str] = []
    code: list[tuple[int, int]] = []
    length = 0

    def append(value: str) -> None:
        nonlocal length
        parts.append(value)
        length += len(value)

    def emit() -> None:
        content = "".join(parts)
        start = (
            min(len(content) - len(content.lstrip()), code[0][0])
            if code
            else (len(content) - len(content.lstrip()))
        )
        end = max(len(content.rstrip()), code[-1][1]) if code else len(content.rstrip())
        if content.strip():
            sections.append(
                Section(
                    content[start:end],
                    0,
                    heading,
                    code_spans=tuple((a - start, b - start) for a, b in code),
                )
            )

    for kind, value in _html_events(root):
        if kind == "heading":
            emit()
            parts, code, length = [], [], 0
            heading = value
            append(value + "\n")
        elif kind == "code" and value.strip():
            append("\n")
            code.append((length, length + len(value)))
            append(value)
            append("\n")
        else:
            append(value)
    emit()
    return title, sections


def _pdf(raw: bytes) -> tuple[str | None, list[Section]]:
    try:
        reader = PdfReader(BytesIO(raw))
        if reader.is_encrypted:
            raise ValueError("Encrypted PDFs are unsupported")
        title = reader.metadata.title if reader.metadata else None
        sections = []
        for number, page in enumerate(reader.pages, start=1):
            text = _normalize_newlines(page.extract_text())
            if text.strip():
                sections.append(Section(text.strip("\n"), 0, page=number))
        return title, sections
    except PdfReadError as exc:
        raise ValueError("Unable to read PDF") from exc


def parse_document(raw: bytes, format: DocumentFormat) -> ParsedDocument:
    """Return sections with character offsets into the joined normalized document."""
    if format == DocumentFormat.PDF:
        title, sections = _pdf(raw)
    else:
        try:
            text = _normalize_newlines(raw.decode("utf-8-sig"))
        except UnicodeDecodeError as exc:
            raise ValueError("Text documents must use UTF-8") from exc
        if format == DocumentFormat.MARKDOWN:
            title, sections = _markdown(text)
        elif format == DocumentFormat.HTML:
            title, sections = _html(text)
        else:
            title, sections = None, [Section(text.strip("\n"), 0)]
    normalized = []
    offset = 0
    for section in sections:
        if section.text.strip():
            normalized.append(
                Section(
                    section.text,
                    offset,
                    section.heading,
                    section.page,
                    section.code_spans,
                )
            )
            offset += len(section.text) + 2
    if not normalized:
        raise ValueError("Document contains no extractable text")
    return ParsedDocument(title, tuple(normalized))
