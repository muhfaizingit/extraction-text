"""
Minimal smoke tests. These focus on the parts that don't require a real
scanned document (native-text PDF path + schema), since OCR-path testing
needs a real image/model and is better run manually via the CLI while
you're setting up (see README).

Run: pytest tests/
"""

import io

import fitz  # PyMuPDF
import pytest

from pdf_extractor import Extractor
from pdf_extractor.schema import (
    ExtractionResult,
    PageData,
    TextItem,
    WordItem,
    TextPosition,
)


def _make_native_text_pdf_bytes(text: str) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue()


def test_native_text_pdf_extraction():
    pdf_bytes = _make_native_text_pdf_bytes("Halo dunia, ini teks asli PDF.")
    extractor = Extractor()
    result = extractor.extract_bytes(pdf_bytes, "sample.pdf")

    assert isinstance(result, ExtractionResult)
    assert result.filename == "sample.pdf"
    assert result.extraction_type == "pdf_objects"
    assert result.total_pages == 1
    assert result.page_count == 1
    assert result.processing_type == "immediate"
    assert result.password_protected is False
    assert len(result.data) == 1

    page = result.data[0]
    assert page.page == 1
    assert len(page.texts) > 0
    assert "Halo dunia" in page.texts[0].text

    # Verify position structure
    pos = page.texts[0].position
    assert hasattr(pos, "x0")
    assert hasattr(pos, "y0")
    assert hasattr(pos, "x1")
    assert hasattr(pos, "y1")
    assert hasattr(pos, "width")
    assert hasattr(pos, "height")


def test_schema_round_trip():
    pos = TextPosition(x0=0, y0=0, x1=10, y1=10, width=10, height=10)
    word = WordItem(uuid="test-uuid", text="contoh", position=pos)
    text = TextItem(uuid="test-uuid-2", text="contoh kalimat", position=pos)
    page = PageData(page=1, texts=[text], words=[word], images=[], drawings=[])
    result = ExtractionResult(
        filename="x.jpg",
        extraction_type="image_ocr",
        total_pages=1,
        page_count=1,
        processing_type="immediate",
        password_protected=False,
        data=[page],
    )

    d = result.to_dict()
    assert d["filename"] == "x.jpg"
    assert d["extraction_type"] == "image_ocr"
    assert d["page_count"] == 1
    assert d["data"][0]["words"][0]["text"] == "contoh"
    assert d["data"][0]["texts"][0]["text"] == "contoh kalimat"
    assert d["data"][0]["texts"][0]["position"]["width"] == 10


def test_unsupported_extension_raises():
    extractor = Extractor()
    with pytest.raises(ValueError):
        extractor.extract_bytes(b"not a real file", "document.docx")


def test_to_dict_matches_sample_json_structure():
    """Verify the output structure matches sample.json keys."""
    pdf_bytes = _make_native_text_pdf_bytes("Test text here for structure verification.")
    extractor = Extractor()
    result = extractor.extract_bytes(pdf_bytes, "test.pdf")

    d = result.to_dict()

    # Top-level keys must match sample.json
    expected_top_keys = {
        "filename", "extraction_type", "total_pages", "page_count",
        "processing_type", "password_protected", "data",
    }
    assert set(d.keys()) == expected_top_keys

    # Page-level keys
    page = d["data"][0]
    expected_page_keys = {"page", "texts", "words", "images", "drawings"}
    assert set(page.keys()) == expected_page_keys

    # Text item keys
    if page["texts"]:
        text_item = page["texts"][0]
        expected_text_keys = {"uuid", "text", "position"}
        assert set(text_item.keys()) == expected_text_keys

        # Position keys
        pos = text_item["position"]
        expected_pos_keys = {"x0", "y0", "x1", "y1", "width", "height"}
        assert set(pos.keys()) == expected_pos_keys

    # Word item keys
    if page["words"]:
        word_item = page["words"][0]
        expected_word_keys = {"uuid", "text", "position"}
        assert set(word_item.keys()) == expected_word_keys


def test_password_protected_pdf():
    """Verify password_protected flag is set correctly."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Protected Test Protected Test Protected Test")
    buf = io.BytesIO()
    doc.save(buf, encryption=fitz.PDF_ENCRYPT_AES_128, user_pw="secret123")
    doc.close()

    extractor = Extractor()
    result = extractor.extract_bytes(buf.getvalue(), "protected.pdf", password="secret123")
    assert result.password_protected is True
    assert len(result.data) > 0


def test_password_protected_pdf_wrong_password():
    """Verify wrong password raises ValueError."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Protected Test Protected Test Protected Test")
    buf = io.BytesIO()
    doc.save(buf, encryption=fitz.PDF_ENCRYPT_AES_128, user_pw="secret123")
    doc.close()

    extractor = Extractor()
    with pytest.raises(ValueError, match="password"):
        extractor.extract_bytes(buf.getvalue(), "protected.pdf", password="wrong")


def test_ocr_path_texts_words_relationship():
    """Verify OCR path produces texts (per-region) and words (per-token)."""
    from pdf_extractor.ocr_engine import run_ocr

    # Create a simple test image with text
    import cv2
    import numpy as np

    img = np.zeros((200, 400, 3), dtype=np.uint8)
    img[50:150, 50:350] = 255
    cv2.putText(img, "Hello World Test", (60, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)

    words, texts = run_ocr(img, lang="en")

    # Should have at least 1 text region
    assert len(texts) >= 1
    # Should have at least 1 word token
    assert len(words) >= 1

    # Texts should contain the full phrase
    assert "Hello" in texts[0].text
    assert "World" in texts[0].text
    assert "Test" in texts[0].text

    # Words should be individual tokens (no spaces)
    for word in words:
        assert len(word.text.split()) == 1
