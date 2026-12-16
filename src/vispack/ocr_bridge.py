"""Optional OCR bridge and NLP layout compression utilities.

Fuses CV region detections with optional local OCR engines (RapidOCR / EasyOCR /
PyTesseract) and emits a compact, token-efficient semantic layout representation
that multimodal & GUI agents can consume alongside compressed imagery.
"""

from __future__ import annotations

import re
from typing import Callable, List, Optional, Sequence

import numpy as np
from PIL import Image

from vispack.cv_engine import Region, ensure_rgb

OCRCallback = Callable[[Image.Image], str]


class OptionalOCRBridge:
    """Lazy, pluggable local OCR adapter with zero required runtime dependencies."""

    def __init__(self, custom_ocr: Optional[OCRCallback] = None) -> None:
        self._custom_ocr = custom_ocr
        self._backend_name: Optional[str] = "custom" if custom_ocr else None
        self._engine = None
        self._probed = custom_ocr is not None

    @property
    def backend_name(self) -> str:
        if not self._probed:
            self._probe_backends()
        return self._backend_name or "none"

    @property
    def available(self) -> bool:
        return self.backend_name != "none"

    def _probe_backends(self) -> None:
        self._probed = True
        # 1. RapidOCR (fast local ONNX runtime)
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore

            self._engine = RapidOCR()
            self._backend_name = "rapidocr"
            return
        except Exception:
            pass

        # 2. PyTesseract
        try:
            import pytesseract  # type: ignore

            self._engine = pytesseract
            self._backend_name = "pytesseract"
            return
        except Exception:
            pass

        self._backend_name = "none"

    def extract_text(self, crop: Image.Image) -> str:
        """Extract and clean text from a single region crop."""
        if self._custom_ocr is not None:
            return normalize_ui_text(self._custom_ocr(crop))

        if not self._probed:
            self._probe_backends()

        if self._backend_name == "rapidocr" and self._engine is not None:
            arr = np.asarray(ensure_rgb(crop))
            result, _ = self._engine(arr)
            if not result:
                return ""
            lines = [item[1] for item in result if len(item) >= 2 and item[1]]
            return normalize_ui_text(" ".join(lines))

        if self._backend_name == "pytesseract" and self._engine is not None:
            text = self._engine.image_to_string(ensure_rgb(crop))
            return normalize_ui_text(text)

        return ""

    def enrich_regions(
        self,
        img: Image.Image,
        regions: Sequence[Region],
        max_chars_per_region: int = 160,
    ) -> List[Region]:
        """Run OCR on detected regions and attach deduplicated compact text."""
        rgb = ensure_rgb(img)
        seen_boilerplate: set[str] = set()

        for r in regions:
            if r.text:
                r.text = truncate_clean(normalize_ui_text(r.text), max_chars_per_region)
                continue
            if not self.available:
                continue
            crop = rgb.crop((r.orig_bbox.x1, r.orig_bbox.y1, r.orig_bbox.x2, r.orig_bbox.y2))
            extracted = self.extract_text(crop)
            if not extracted:
                continue
            # Deduplicate repeated boilerplate chrome strings across identical regions
            key = extracted.lower()
            if len(key) > 40 and key in seen_boilerplate:
                r.text = "[repeated UI text]"
            else:
                seen_boilerplate.add(key)
                r.text = truncate_clean(extracted, max_chars_per_region)

        return list(regions)


def normalize_ui_text(text: str) -> str:
    """Clean OCR artifacts, collapse redundant whitespace, and strip noise."""
    if not text:
        return ""
    cleaned = re.sub(r"[\r\t]+", " ", text)
    cleaned = re.sub(r"\s*\n\s*", " | ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.strip(" |")


def truncate_clean(text: str, max_chars: int = 160) -> str:
    """Truncate long region text cleanly on word boundaries."""
    if len(text) <= max_chars:
        return text
    cut = text[: max_chars - 3].rsplit(" ", 1)[0]
    return (cut if cut else text[: max_chars - 3]) + "..."


def format_compact_layout(
    regions: Sequence[Region],
    orig_size: tuple[int, int],
    comp_size: tuple[int, int],
    mode: str,
) -> str:
    """Emit an ultra-compact NLP layout summary for VLM prompt injection.

    Example line:
      #1 [header_or_nav] @(640,32) box=[0,0,1280,64] "Dashboard | Settings"
    """
    lines = [
        f"VISPACK LAYOUT ({mode}) orig={orig_size[0]}x{orig_size[1]} -> comp={comp_size[0]}x{comp_size[1]} regions={len(regions)}"
    ]
    for r in regions:
        cx, cy = r.orig_bbox.center
        b = r.orig_bbox.to_list()
        entry = f"#{r.id} [{r.kind_hint}] @({cx},{cy}) box={b}"
        if r.text:
            entry += f' "{r.text}"'
        lines.append(entry)
    return "\n".join(lines)
