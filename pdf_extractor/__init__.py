"""
pdf_extractor
=============
Lightweight, CPU-only PDF/image text extraction library.

Design goals:
- Extract native text from digital PDFs without any OCR (near-zero cost).
- Fall back to OCR only for scanned pages / photos / images.
- Stay usable on small VPS instances (1-2GB RAM) by processing one page
  at a time and using "mobile" (lite) OCR models.

Public API:
    from pdf_extractor import Extractor

    ex = Extractor()
    result = ex.extract_file("document.pdf")     # PDF (mixed native/scanned)
    result = ex.extract_file("photo.jpg")         # standalone image

    result.to_dict()  # uniform JSON-serializable structure matching sample.json
"""

from .core import Extractor
from .schema import (
    ExtractionResult,
    PageData,
    TextItem,
    WordItem,
    ImageItem,
    DrawingItem,
    TextPosition,
)

__all__ = [
    "Extractor",
    "ExtractionResult",
    "PageData",
    "TextItem",
    "WordItem",
    "ImageItem",
    "DrawingItem",
    "TextPosition",
]
__version__ = "0.1.0"
