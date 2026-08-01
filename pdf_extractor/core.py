"""
Core orchestration: routes each page to the cheapest path that works.

    native text layer available?  -> use it (no OCR, ~free)
    otherwise (scanned/photo)     -> preprocess + OCR
    standalone image file         -> preprocess + OCR directly

Pages are processed strictly one at a time (no multiprocessing) by design:
on a 1-2GB RAM VPS, running two OCR workers in parallel is more likely to
OOM than to save real wall-clock time. If you later move to a bigger box,
this is the place to parallelize (see README "Scaling up").
"""

from __future__ import annotations

import logging
import os
from typing import List, Optional

import cv2
import numpy as np

from . import ocr_engine, text_layer
from .preprocess import preprocess_for_ocr
from .schema import (
    ExtractionResult,
    PageData,
    TextItem,
    WordItem,
    bbox_to_position,
    make_uuid,
)

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


class Extractor:
    def __init__(self, lang: str = "en", ocr_binarize: bool = False):
        """
        lang: OCR language pack. "en" (Latin script) covers Indonesian +
              English documents — see ocr_engine.py for why.
        ocr_binarize: whether to hard-threshold images before OCR. Off by
              default; try True if you see poor results on low-contrast
              scans (e.g. faded thermal-printer receipts).
        """
        self.lang = lang
        self.ocr_binarize = ocr_binarize

    # ---- public API ---------------------------------------------------

    def extract_file(
        self, path: str, password: Optional[str] = None
    ) -> ExtractionResult:
        ext = os.path.splitext(path)[1].lower()
        file_name = os.path.basename(path)

        if ext == ".pdf":
            return self._extract_pdf(path, file_name, password)
        elif ext in IMAGE_EXTENSIONS:
            return self._extract_image(path, file_name)
        else:
            raise ValueError(f"Unsupported file type: {ext}")

    def extract_bytes(
        self, data: bytes, file_name: str, password: Optional[str] = None
    ) -> ExtractionResult:
        """Same as extract_file but from in-memory bytes (for the API)."""
        ext = os.path.splitext(file_name)[1].lower()
        if ext == ".pdf":
            return self._extract_pdf_bytes(data, file_name, password)
        elif ext in IMAGE_EXTENSIONS:
            arr = np.frombuffer(data, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError("Could not decode image bytes")
            return self._extract_image_array(img, file_name)
        else:
            raise ValueError(f"Unsupported file type: {ext}")

    # ---- PDF path -------------------------------------------------------

    def _extract_pdf(
        self, path: str, file_name: str, password: Optional[str] = None
    ) -> ExtractionResult:
        doc = text_layer.open_pdf(path)
        password_protected = text_layer.is_password_protected(doc)
        if password_protected and password:
            if not doc.authenticate(password):
                raise ValueError("Incorrect password")
        return self._process_pdf_doc(doc, file_name, password_protected)

    def _extract_pdf_bytes(
        self, data: bytes, file_name: str, password: Optional[str] = None
    ) -> ExtractionResult:
        import fitz

        doc = fitz.open(stream=data, filetype="pdf")
        password_protected = text_layer.is_password_protected(doc)
        if password_protected and password:
            if not doc.authenticate(password):
                raise ValueError("Incorrect password")
        return self._process_pdf_doc(doc, file_name, password_protected)

    def _process_pdf_doc(
        self, doc, file_name: str, password_protected: bool
    ) -> ExtractionResult:
        pages: List[PageData] = []
        for i, page in enumerate(doc, start=1):
            native = text_layer.extract_native_page(doc, page, page_number=i)
            if native is not None:
                logger.info(
                    "Page %d: native text layer (%d texts, %d words)",
                    i, len(native.texts), len(native.words),
                )
                pages.append(native)
                continue

            logger.info("Page %d: no usable text layer, falling back to OCR", i)
            img = text_layer.render_page_to_image(page)
            pages.append(self._ocr_page(img, page_number=i))

        total_pages = doc.page_count
        doc.close()
        return ExtractionResult(
            filename=file_name,
            extraction_type="pdf_objects",
            total_pages=total_pages,
            page_count=len(pages),
            processing_type="immediate",
            password_protected=password_protected,
            data=pages,
        )

    # ---- standalone image path ------------------------------------------

    def _extract_image(self, path: str, file_name: str) -> ExtractionResult:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Could not read image: {path}")
        return self._extract_image_array(img, file_name)

    def _extract_image_array(self, img: np.ndarray, file_name: str) -> ExtractionResult:
        page = self._ocr_page(img, page_number=1)
        return ExtractionResult(
            filename=file_name,
            extraction_type="image_ocr",
            total_pages=1,
            page_count=1,
            processing_type="immediate",
            password_protected=False,
            data=[page],
        )

    # ---- shared OCR step --------------------------------------------------

    def _ocr_page(self, img: np.ndarray, page_number: int) -> PageData:
        h, w = img.shape[:2]
        processed = preprocess_for_ocr(img, binarize=self.ocr_binarize)
        words, texts = ocr_engine.run_ocr(processed, lang=self.lang)

        # For OCR pages, images and drawings come from the rendered image
        # itself — there are no embedded PDF objects to extract.
        return PageData(
            page=page_number,
            texts=texts,
            words=words,
            images=[],
            drawings=[],
        )
