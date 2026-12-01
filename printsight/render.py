"""Load the reference (PDF page or image) and the scan."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

MM_PER_INCH = 25.4


def render_pdf(data: bytes, page: int = 0, dpi: int = 100) -> tuple[np.ndarray, float]:
    """Render one PDF page to RGB. Returns (image, pixels per mm)."""
    import pymupdf

    with pymupdf.open(stream=data, filetype="pdf") as doc:
        if not 0 <= page < doc.page_count:
            raise ValueError(f"The PDF has {doc.page_count} page(s).")
        pix = doc[page].get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
        img = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, 3).copy()
    return img, dpi / MM_PER_INCH


def load_image(data: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


def load_reference(data: bytes, name: str, page: int = 0, dpi: int = 100) -> tuple[np.ndarray, float | None]:
    if name.lower().endswith(".pdf") or data[:4] == b"%PDF":
        return render_pdf(data, page, dpi)
    return load_image(data), None
