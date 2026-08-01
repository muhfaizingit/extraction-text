"""
Uniform output schema matching the sample.json format.

Output structure:
{
  "filename": "...",
  "extraction_type": "pdf_objects" | "image_ocr",
  "total_pages": N,
  "page_count": N,
  "processing_type": "immediate" | "async",
  "password_protected": bool,
  "data": [
    {
      "page": 1,
      "texts": [{uuid, text, position: {x0,y0,x1,y1,width,height}}],
      "words": [{uuid, text, position: {...}}],
      "images": [{uuid, id_object, name, position, image_size_px: {width,height}}],
      "drawings": [{uuid, type, color, fill, position}]
    }
  ]
}
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Tuple, Dict, Any


def make_uuid() -> str:
    """Generate a UUID4 string for any extracted element."""
    return str(uuid.uuid4())


@dataclass
class TextPosition:
    """Geometric position of a text/image/drawing element on a PDF page."""

    x0: float
    y0: float
    x1: float
    y1: float
    width: float
    height: float

    def to_dict(self) -> dict:
        return asdict(self)


def bbox_to_position(bbox: Tuple[float, float, float, float]) -> TextPosition:
    """Convert a (x0, y0, x1, y1) tuple into a TextPosition with width/height."""
    x0, y0, x1, y1 = bbox
    return TextPosition(
        x0=round(float(x0), 2),
        y0=round(float(y0), 2),
        x1=round(float(x1), 2),
        y1=round(float(y1), 2),
        width=round(float(x1 - x0), 2),
        height=round(float(y1 - y0), 2),
    )


@dataclass
class TextItem:
    """A recognized text element (line/phrase) on a page."""

    uuid: str
    text: str
    position: TextPosition

    def to_dict(self) -> dict:
        return {"uuid": self.uuid, "text": self.text, "position": self.position.to_dict()}


@dataclass
class WordItem:
    """A single recognized word on a page."""

    uuid: str
    text: str
    position: TextPosition

    def to_dict(self) -> dict:
        return {"uuid": self.uuid, "text": self.text, "position": self.position.to_dict()}


@dataclass
class ImageItem:
    """An image object embedded in a PDF page."""

    uuid: str
    id_object: int
    name: str
    position: TextPosition
    image_size_px: Dict[str, int]

    def to_dict(self) -> dict:
        return {
            "uuid": self.uuid,
            "id_object": self.id_object,
            "name": self.name,
            "position": self.position.to_dict(),
            "image_size_px": self.image_size_px,
        }


@dataclass
class DrawingItem:
    """A vector drawing element (line, rectangle, curve, etc.) on a page."""

    uuid: str
    type: str
    color: Optional[str]
    fill: Optional[str]
    position: TextPosition

    def to_dict(self) -> dict:
        return {
            "uuid": self.uuid,
            "type": self.type,
            "color": self.color,
            "fill": self.fill,
            "position": self.position.to_dict(),
        }


@dataclass
class PageData:
    """All extracted objects for a single page (or standalone image)."""

    page: int
    texts: List[TextItem] = field(default_factory=list)
    words: List[WordItem] = field(default_factory=list)
    images: List[ImageItem] = field(default_factory=list)
    drawings: List[DrawingItem] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "page": self.page,
            "texts": [t.to_dict() for t in self.texts],
            "words": [w.to_dict() for w in self.words],
            "images": [i.to_dict() for i in self.images],
            "drawings": [d.to_dict() for d in self.drawings],
        }

    @property
    def text(self) -> str:
        """Convenience: full page text, texts joined in order."""
        return "\n".join(t.text for t in self.texts)


@dataclass
class ExtractionResult:
    """Complete extraction result for an entire file."""

    filename: str
    extraction_type: str  # "pdf_objects" | "image_ocr"
    total_pages: int
    page_count: int
    processing_type: str  # "immediate" | "async"
    password_protected: bool
    data: List[PageData] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "filename": self.filename,
            "extraction_type": self.extraction_type,
            "total_pages": self.total_pages,
            "page_count": self.page_count,
            "processing_type": self.processing_type,
            "password_protected": self.password_protected,
            "data": [p.to_dict() for p in self.data],
        }

    @property
    def text(self) -> str:
        """Convenience: all text across all pages."""
        return "\n\n".join(p.text for p in self.data)
