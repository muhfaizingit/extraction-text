"""
OCR fallback engine, used only for pages/images without a usable native
text layer (scanned documents, photos of documents, standalone images).

Uses PaddleOCR's PP-OCRv4 "mobile" detection + recognition models:
- Combined model size ~15-20MB (vs ~150MB+ for "server" models)
- Runs fine on CPU-only, low-RAM VPS instances
- Supports Latin-script languages (covers Indonesian + English) via the
  "latin" language pack — Indonesian has no OCR-specific dictionary need
  since it uses the same alphabet as English.

The model is loaded once (lazily, on first use) and reused — reloading
per request would be the single biggest avoidable cost on a small VPS.

PaddleOCR returns results per-region: each detected text element is a
bounding box + recognized text + confidence. A region's text can contain
multiple words (e.g. "Hello World Test" as one detection). We convert
each region to a TextItem, then split the text into individual words
for WordItem objects — matching the sample.json format where texts are
per-region and words are per-token.
"""

from __future__ import annotations

import logging
from typing import List, Tuple

import numpy as np

from .schema import WordItem, TextItem, bbox_to_position, make_uuid

logger = logging.getLogger(__name__)

_ocr_singleton = None


def _get_ocr(lang: str = "en"):
    """
    Lazily create and cache the PaddleOCR instance.

    lang="en" uses the Latin-script model, which covers both Indonesian
    and English text (OCR recognition is character-based, not dictionary
    based, so a dedicated "id" model isn't needed/available — "en"/"latin"
    is the standard choice for Indonesian documents in PaddleOCR).
    """
    global _ocr_singleton
    if _ocr_singleton is None:
        from paddleocr import PaddleOCR

        logger.info("Loading PaddleOCR mobile model (lang=%s)...", lang)
        _ocr_singleton = PaddleOCR(
            lang=lang,
            use_angle_cls=False,  # skip angle classification: we already
                                   # deskew in preprocess.py; saves ~20-30%
                                   # inference time and some RAM.
            det_model_dir=None,   # use default PP-OCRv4 mobile det model
            rec_model_dir=None,   # use default PP-OCRv4 mobile rec model
            use_gpu=False,
            show_log=False,
            cpu_threads=2,        # tune to your VPS core count
            enable_mkldnn=True,   # faster CPU inference via oneDNN
        )
    return _ocr_singleton


def run_ocr(image: np.ndarray, lang: str = "en") -> Tuple[List[WordItem], List[TextItem]]:
    """
    Run OCR on a preprocessed image (grayscale or BGR numpy array).

    Returns:
        words: List of WordItem (one per word token, with bbox)
        texts: List of TextItem (per-region OCR detection, can contain
               multiple words)

    PaddleOCR's raw output is a list (one entry per image) of:
        [box, (text, confidence)]
    where box is [[x1,y1],[x2,y2],[x3,y3],[x4,y4]] (4 corner points).

    Each PaddleOCR result is treated as one text region. We then split
    the text into individual word tokens and compute each word's bbox
    by proportionally dividing the region's bbox across the text length.
    """
    ocr = _get_ocr(lang=lang)
    raw_result = ocr.ocr(image, cls=False)

    words: List[WordItem] = []
    texts: List[TextItem] = []
    order = 0

    # raw_result is a list (one entry per image) of [box, (text, confidence)]
    for page_result in raw_result or []:
        for box, (text, confidence) in page_result or []:
            text = text.strip()
            if not text:
                continue

            # Convert 4-point box to axis-aligned bbox
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            bbox = (min(xs), min(ys), max(xs), max(ys))

            # Create a TextItem for this OCR region
            texts.append(TextItem(
                uuid=make_uuid(),
                text=text,
                position=bbox_to_position(bbox),
            ))

            # Split text into individual words and compute each word's bbox
            _extract_words_from_text(text, bbox, words)
            order += 1

    if not words:
        logger.warning("OCR returned no words — check image quality/DPI")

    return words, texts


def _extract_words_from_text(text: str, bbox: Tuple[float, float, float, float], words: List[WordItem]) -> None:
    """
    Split OCR text into individual word tokens and compute each word's bbox
    by proportionally dividing the region's bbox across the text length.

    This mirrors the approach used by the reference pdf_scan pipeline:
    the OCR region's bbox is divided proportionally based on character
    counts, with spacing proportional to the whitespace between words.
    """
    x0, y0, x1, y1 = bbox
    region_width = x1 - x0

    # Split into words by whitespace
    raw_words = text.split()
    if not raw_words:
        return

    # Estimate character width (proportional to text length)
    total_chars = sum(len(w) for w in raw_words)
    if total_chars == 0:
        return

    char_width = region_width / total_chars
    current_x = x0

    for word in raw_words:
        word_width = char_width * len(word)
        word_bbox = (
            current_x,
            y0,
            current_x + word_width,
            y1,
        )
        words.append(WordItem(
            uuid=make_uuid(),
            text=word,
            position=bbox_to_position(word_bbox),
        ))
        # Advance past this word + a small gap for the whitespace
        current_x += word_width + char_width  # add one char width as gap


def unload_model() -> None:
    """
    Free the cached model. Useful in the API server if you want to trade
    a bit of latency on the next request for lower idle RAM usage during
    quiet periods (e.g. call this after N seconds of inactivity).
    """
    global _ocr_singleton
    _ocr_singleton = None
