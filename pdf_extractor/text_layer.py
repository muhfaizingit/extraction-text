"""
Native text-layer extraction via PyMuPDF (fitz).

Fast path: if a PDF page already has a text layer (digital PDF, not just
scanned images), we extract text, words, images, and drawings directly
with no OCR — essentially free in CPU/RAM terms.

We also use PyMuPDF to rasterize pages to images for the OCR fallback path,
so the whole PDF side of the pipeline only needs one dependency.
"""

from __future__ import annotations

import logging
from typing import List, Tuple, Optional

import fitz  # PyMuPDF
import numpy as np

from .schema import (
    PageData,
    TextItem,
    WordItem,
    ImageItem,
    DrawingItem,
    bbox_to_position,
    make_uuid,
)

logger = logging.getLogger(__name__)

# Heuristic: if a page's native text layer has fewer than this many
# non-whitespace characters, treat it as "effectively empty" and assume
# it's a scanned/image page that needs OCR instead.
MIN_CHARS_FOR_NATIVE = 20

# Render scanned pages at this DPI before OCR. 200-250 is a good tradeoff
# between legibility and memory use on small VPS instances.
RENDER_DPI = 220


def open_pdf(path: str) -> fitz.Document:
    return fitz.open(path)


def is_password_protected(doc: fitz.Document) -> bool:
    """Check if a PDF document is password-protected."""
    return bool(doc.needs_pass)


def extract_native_page(
    doc: fitz.Document, page: fitz.Page, page_number: int
) -> Optional[PageData]:
    """
    Returns a PageData built from the native text layer, or None if the
    page doesn't have a usable text layer (caller should fall back to OCR).

    Requires the parent `doc` to extract image dimensions via doc.extract_image().
    """
    text_dict = page.get_text("dict")
    texts: List[TextItem] = []
    words: List[WordItem] = []
    total_chars = 0

    # --- Extract texts (spans) ---
    for block in text_dict.get("blocks", []):
        if block.get("type") != 0:  # 0 = text block, 1 = image block
            continue
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                span_text = span.get("text", "")
                if not span_text.strip():
                    continue
                total_chars += len(span_text)

                # Create a TextItem for the span
                bbox = span.get("bbox")
                if bbox:
                    texts.append(TextItem(
                        uuid=make_uuid(),
                        text=span_text.strip(),
                        position=bbox_to_position(bbox),
                    ))

    if total_chars < MIN_CHARS_FOR_NATIVE:
        return None

    # --- Extract words via get_text('words') for accurate per-word bboxes ---
    raw_words = page.get_text("words")
    for w in raw_words:
        # w = (x0, y0, x1, y1, "word text", block_no, line_no, word_no)
        word_text = w[4]
        if not word_text.strip():
            continue
        bbox = (w[0], w[1], w[2], w[3])
        words.append(WordItem(
            uuid=make_uuid(),
            text=word_text,
            position=bbox_to_position(bbox),
        ))

    # --- Extract images ---
    images: List[ImageItem] = []
    page_rect = page.rect
    for img in page.get_images(full=True):
        xref = img[0]  # image XREF number
        name = img[8] if len(img) > 8 and img[8] else f"Im{xref}"

        # Get image bbox on page
        try:
            image_rects = page.get_image_rects(xref)
            if image_rects:
                rect = image_rects[0]
                bbox = (rect.x0, rect.y0, rect.x1, rect.y1)
            else:
                bbox = (0, 0, page_rect.width, page_rect.height)
        except Exception:
            bbox = (0, 0, page_rect.width, page_rect.height)

        # Get original image dimensions via doc.extract_image
        orig_w, orig_h = 0, 0
        try:
            img_data = doc.extract_image(xref)
            orig_w = img_data.get("width", 0)
            orig_h = img_data.get("height", 0)
        except Exception:
            pass

        images.append(ImageItem(
            uuid=make_uuid(),
            id_object=xref,
            name=name,
            position=bbox_to_position(bbox),
            image_size_px={"width": orig_w, "height": orig_h},
        ))

    # --- Extract drawings ---
    drawings: List[DrawingItem] = []
    for d in page.get_drawings():
        rect = d.get("rect")
        if rect:
            bbox = (rect.x0, rect.y0, rect.x1, rect.y1)
        else:
            bbox = (0, 0, page_rect.width, page_rect.height)

        # Convert color/fill tuples to hex strings (matching sample.json format)
        color = _color_to_hex(d.get("color"))
        fill = _color_to_hex(d.get("fill"))

        drawings.append(DrawingItem(
            uuid=make_uuid(),
            type=_map_drawing_type(d.get("type", "unknown")),
            color=color,
            fill=fill,
            position=bbox_to_position(bbox),
        ))

    return PageData(
        page=page_number,
        texts=texts,
        words=words,
        images=images,
        drawings=drawings,
    )


def _color_to_hex(color) -> Optional[str]:
    """
    Convert a PyMuPDF color value to a hex string.

    PyMuPDF returns colors as:
    - Tuple of floats (e.g. (1.0, 0.0, 0.0) for RGB red)
    - None (no color)
    - String (already hex, e.g. "#FF0000")

    Returns hex string like "#FF0000" or None.
    """
    if color is None:
        return None
    if isinstance(color, str):
        return color
    if isinstance(color, (tuple, list)):
        # Convert float RGB (0.0-1.0) to hex
        if len(color) >= 3:
            r = int(round(float(color[0]) * 255))
            g = int(round(float(color[1]) * 255))
            b = int(round(float(color[2]) * 255))
            return f"#{r:02X}{g:02X}{b:02X}"
    return None


def _map_drawing_type(pymupdf_type: str) -> str:
    """
    Map PyMuPDF drawing type codes to descriptive names.

    PyMuPDF uses short codes:
    - "s"  = stroke (line/rectangle outline)
    - "fs" = fill + stroke (filled shape with outline)
    - "f"  = fill only

    We map these to more descriptive names similar to what other PDF
    libraries (e.g. pdfplumber) use.
    """
    mapping = {
        "fs": "filled_shape",
        "f": "filled_shape",
        "s": "stroke",
    }
    return mapping.get(pymupdf_type, pymupdf_type)


def render_page_to_image(page: fitz.Page, dpi: int = RENDER_DPI) -> np.ndarray:
    """Rasterize a PDF page to a BGR numpy array (for OpenCV/OCR)."""
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=matrix, colorspace=fitz.csRGB)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
        pix.height, pix.width, pix.n
    )
    if pix.n == 4:
        img = img[:, :, :3]
    # PyMuPDF gives RGB; OpenCV expects BGR.
    return img[:, :, ::-1].copy()
