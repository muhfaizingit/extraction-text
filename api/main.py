"""
Thin REST API around pdf_extractor, meant to be called from a Go service
(or any other backend) over HTTP instead of embedding Python directly.

Run (production, low-RAM VPS):
    uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers 1

IMPORTANT: keep --workers 1 on a 1-2GB VPS. Each worker loads its own
copy of the OCR model (~a few hundred MB resident); a second worker can
easily push you into swap/OOM. If you need more throughput, scale by
adding a request queue in front of a single worker, or upgrade the VPS
before adding workers.
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from pdf_extractor import Extractor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="pdf-extractor API", version="0.1.0")

# One Extractor instance, one cached OCR model, reused across requests.
_extractor = Extractor(lang="en")

ALLOWED_EXTENSIONS = {".pdf", ".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/extract")
async def extract(
    file: UploadFile = File(...),
    password: str = Form(None),
):
    import os

    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}")

    data = await file.read()
    try:
        result = _extractor.extract_bytes(data, file.filename or "upload", password=password)
    except ValueError as exc:
        if "password" in str(exc).lower():
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - surface a clean 500 to the caller
        logger.exception("Extraction failed for %s", file.filename)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return JSONResponse(content=result.to_dict())
