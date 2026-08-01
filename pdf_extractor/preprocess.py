"""
Cheap-but-effective preprocessing before OCR.

Everything here is plain OpenCV/NumPy (no ML model), so it costs almost
nothing on CPU compared to the OCR step itself, but meaningfully improves
recognition accuracy on scanned/photographed documents.
"""

from __future__ import annotations

import cv2
import numpy as np

# Cap the longest image side. OCR accuracy gains flatten out above ~2000px,
# while CPU time and RAM keep growing roughly quadratically. This is the
# main lever for staying inside a 1-2GB RAM budget.
MAX_SIDE = 2000


def resize_cap(img: np.ndarray, max_side: int = MAX_SIDE) -> np.ndarray:
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return img
    scale = max_side / longest
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def to_grayscale(img: np.ndarray) -> np.ndarray:
    if len(img.shape) == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def denoise(gray: np.ndarray) -> np.ndarray:
    # Fast, light denoise. Avoid fastNlMeansDenoising — it's much heavier
    # for barely-noticeable gains on document scans.
    return cv2.medianBlur(gray, 3)


def deskew(gray: np.ndarray) -> np.ndarray:
    """
    Detect and correct small rotation (common with phone-photographed
    documents). Uses the minAreaRect of non-zero (ink) pixels — cheap,
    no model required.
    """
    inverted = cv2.bitwise_not(gray)
    thresh = cv2.threshold(inverted, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    coords = cv2.findNonZero(thresh)
    if coords is None or len(coords) < 50:
        return gray  # not enough signal, skip

    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    # Skip correction for negligible or clearly-wrong angles (avoid
    # flipping upright text upside down on noisy inputs).
    if abs(angle) < 0.3 or abs(angle) > 15:
        return gray

    (h, w) = gray.shape[:2]
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(
        gray, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )


def adaptive_binarize(gray: np.ndarray) -> np.ndarray:
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15
    )


def preprocess_for_ocr(img: np.ndarray, binarize: bool = False) -> np.ndarray:
    """
    Full pipeline. binarize=False by default because most modern OCR
    (e.g. PaddleOCR) works better on grayscale than hard-thresholded
    images; enable it only if you observe better results for your
    specific document type (e.g. very low-contrast scans).
    """
    img = resize_cap(img)
    gray = to_grayscale(img)
    gray = denoise(gray)
    gray = deskew(gray)
    if binarize:
        gray = adaptive_binarize(gray)
    return gray
