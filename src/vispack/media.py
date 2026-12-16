"""Multi-frame media utilities (Animated GIF/WebP recordings, optional PDF, WebP/PNG encoding)."""

from __future__ import annotations

import io
from pathlib import Path
from typing import List, Literal, Tuple, Union

from PIL import Image, ImageSequence

from vispack.cv_engine import ensure_rgb

OutputFormat = Literal["png", "webp", "jpeg"]


def extract_animation_frames(
    source: Union[str, Path],
    max_frames: int = 60,
    sample_stride: int = 1,
) -> List[Image.Image]:
    """Extract RGB frames from an animated GIF or WebP screen recording."""
    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Media file not found: {path}")

    frames: List[Image.Image] = []
    with Image.open(path) as im:
        for idx, frame in enumerate(ImageSequence.Iterator(im)):
            if idx % max(1, sample_stride) != 0:
                continue
            frames.append(ensure_rgb(frame.copy()))
            if len(frames) >= max_frames:
                break
    return frames


def extract_pdf_pages(
    source: Union[str, Path],
    dpi: int = 150,
    max_pages: int = 30,
) -> List[Image.Image]:
    """Render PDF pages into RGB PIL images using optional pypdfium2 or PyMuPDF."""
    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    scale = dpi / 72.0

    # Try pypdfium2 first (lightweight, Apache/BSD)
    try:
        import pypdfium2 as pdfium  # type: ignore

        doc = pdfium.PdfDocument(str(path))
        pages: List[Image.Image] = []
        for idx in range(min(len(doc), max_pages)):
            page = doc[idx]
            pil_img = page.render(scale=scale).to_pil()
            pages.append(ensure_rgb(pil_img))
        return pages
    except ImportError:
        pass

    # Try PyMuPDF (fitz)
    try:
        import fitz  # type: ignore

        doc = fitz.open(str(path))
        pages = []
        mat = fitz.Matrix(scale, scale)
        for idx in range(min(len(doc), max_pages)):
            pix = doc[idx].get_pixmap(matrix=mat, alpha=False)
            pil_img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            pages.append(pil_img)
        return pages
    except ImportError as exc:
        raise RuntimeError(
            "PDF rendering requires either 'pypdfium2' or 'pymupdf'. "
            "Install with: pip install pypdfium2"
        ) from exc


def encode_image_bytes(
    img: Image.Image,
    fmt: OutputFormat = "png",
    quality: int = 88,
) -> Tuple[bytes, str]:
    """Encode an RGB image cleanly to PNG, WebP, or JPEG and return (bytes, mime_type)."""
    rgb = ensure_rgb(img)
    buf = io.BytesIO()
    fmt_lower = fmt.lower()
    if fmt_lower == "webp":
        rgb.save(buf, format="WEBP", quality=quality, method=4)
        return buf.getvalue(), "image/webp"
    if fmt_lower in ("jpeg", "jpg"):
        rgb.save(buf, format="JPEG", quality=quality, optimize=True)
        return buf.getvalue(), "image/jpeg"
    rgb.save(buf, format="PNG", optimize=True)
    return buf.getvalue(), "image/png"
