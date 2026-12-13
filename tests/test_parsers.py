from io import BytesIO
from pathlib import Path

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from evaluation_driven_agentic_rag_system.ingestion.models import DocumentFormat
from evaluation_driven_agentic_rag_system.ingestion.parsers import parse_document

FIXTURES = Path(__file__).parent / "fixtures"


def test_markdown_headings_offsets_and_code():
    parsed = parse_document(
        (FIXTURES / "service.md").read_bytes(), DocumentFormat.MARKDOWN
    )
    assert parsed.title == "Quartz API"
    assert [section.heading for section in parsed.sections] == [
        "Quartz API",
        "Status endpoint",
        "Quotas",
    ]
    section = parsed.sections[1]
    start, end = section.code_spans[0]
    assert section.text[start:end].rstrip("\n") == (
        '```python\ndef status():\n    return {"state": "ready"}\n```'
    )
    assert "| Test | 20" in parsed.text
    assert "$r(t)=t/3$" in parsed.text
    assert all(parsed.text[s.start : s.end] == s.text for s in parsed.sections)


def test_markdown_retains_setext_heading_and_normalizes_line_endings():
    parsed = parse_document(
        b"Reference\r\n=========\r\nRead this.\r\n", DocumentFormat.MARKDOWN
    )
    assert parsed.title == "Reference"
    assert parsed.text == "Reference\n=========\nRead this."


def test_html_removes_boilerplate_and_preserves_technical_structure():
    parsed = parse_document(
        (FIXTURES / "database.html").read_bytes(), DocumentFormat.HTML
    )
    assert parsed.title == "Quartz database"
    assert "The tiny_db driver" in parsed.text
    assert "Navigation text" not in parsed.text
    assert "ignored-script-content" not in parsed.text
    assert "Mode | Isolation" in parsed.text
    section = next(s for s in parsed.sections if s.heading == "Examples")
    start, end = section.code_spans[0]
    assert section.text[start:end] == "SELECT\n    1;\n"


def make_pdf() -> bytes:
    writer = PdfWriter()
    writer.add_metadata({"/Title": "Fixture PDF"})
    writer.add_blank_page(200, 200)
    for text in ("First visible page", "Second visible page"):
        page = writer.add_blank_page(200, 200)
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {
                NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
            }
        )
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 10 Tf 20 100 Td ({text}) Tj ET".encode())
        page.replace_contents(stream)
    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_pdf_uses_original_page_numbers_and_title():
    parsed = parse_document(make_pdf(), DocumentFormat.PDF)
    assert parsed.title == "Fixture PDF"
    assert [section.page for section in parsed.sections] == [2, 3]
    assert parsed.text == "First visible page\n\nSecond visible page"


def test_text_decodes_bom_and_invalid_text_is_rejected():
    assert parse_document(b"\xef\xbb\xbfA\r\nB", DocumentFormat.TEXT).text == "A\nB"
    with pytest.raises(ValueError, match="UTF-8"):
        parse_document(b"\xff", DocumentFormat.TEXT)
    with pytest.raises(ValueError, match="no extractable"):
        parse_document(b"<script>script</script>", DocumentFormat.HTML)


def test_markdown_preserves_nested_code_and_unicode_line_separator():
    raw = "Opening\u2028sentence\n\n> ```\n> example()\n> ```\n\n# Next\n"
    parsed = parse_document(raw.encode(), DocumentFormat.MARKDOWN)
    section = parsed.sections[0]
    start, end = section.code_spans[0]
    assert section.text[start:end] == "> ```\n> example()\n> ```"
    assert parsed.sections[1].heading == "Next"
