"""
Command-line interface.

Usage:
    python -m pdf_extractor.cli document.pdf
    python -m pdf_extractor.cli scan.jpg --out result.json
    python -m pdf_extractor.cli document.pdf --binarize --lang en
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from .core import Extractor


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract text from PDF/image files.")
    parser.add_argument("input", help="Path to a .pdf or image file (.jpg, .png, ...)")
    parser.add_argument("--out", help="Write JSON output to this path (default: stdout)")
    parser.add_argument("--lang", default="en", help="OCR language pack (default: en)")
    parser.add_argument("--password", default=None, help="PDF password (for encrypted PDFs)")
    parser.add_argument(
        "--binarize", action="store_true", help="Hard-threshold images before OCR"
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose logging")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )

    extractor = Extractor(lang=args.lang, ocr_binarize=args.binarize)
    result = extractor.extract_file(args.input, password=args.password)
    output = json.dumps(result.to_dict(), ensure_ascii=False, indent=2)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(output)
        print(f"Wrote {args.out}", file=sys.stderr)
    else:
        print(output)


if __name__ == "__main__":
    main()
