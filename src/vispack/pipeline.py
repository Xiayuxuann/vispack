"""High-level visual context compression pipeline for multimodal & GUI agents."""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

from PIL import Image

from vispack.cv_engine import (
    CoordinateMapper,
    Region,
    adaptive_scale_to_budget,
    compute_visual_diff,
    detect_ui_regions,
    dhash,
    ensure_rgb,
    hamming_distance,
    pack_regions_atlas,
    render_som_overlay,
    trim_and_collapse_whitespace,
)
from vispack.ocr_bridge import OCRCallback, OptionalOCRBridge, format_compact_layout
from vispack.tokens import ProviderName, compute_savings, estimate_tokens

ImageInput = Union[str, Path, Image.Image]
CompressionMode = Literal["auto", "trim", "atlas", "som", "adaptive"]


def load_image(source: ImageInput) -> Image.Image:
    """Load an image from disk path or PIL Image and normalize to RGB."""
    if isinstance(source, Image.Image):
        return ensure_rgb(source)
    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    with Image.open(path) as img:
        return ensure_rgb(img.copy())


def image_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def image_to_base64(img: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    if fmt.upper() == "JPEG":
        ensure_rgb(img).save(buf, format="JPEG", quality=88, optimize=True)
    else:
        img.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


@dataclass
class CompressionResult:
    """Complete output of a visual context compression run."""

    mode: str
    original_size: Tuple[int, int]
    compressed_size: Tuple[int, int]
    image: Image.Image
    regions: List[Region]
    mapper: CoordinateMapper
    token_savings: Dict[str, Dict[str, float | int]]
    compact_layout: str
    ocr_backend: str = "none"
    changed_ratio: Optional[float] = None

    def map_to_original(self, x: float, y: float) -> Optional[Tuple[int, int]]:
        """Map a click coordinate on the compressed image back to original pixels."""
        return self.mapper.to_original(x, y)

    def map_to_compressed(self, x: float, y: float) -> Optional[Tuple[int, int]]:
        """Map an original screen coordinate onto the compressed image."""
        return self.mapper.to_compressed(x, y)

    def to_manifest(self) -> Dict[str, Any]:
        """Serialize regions, mapper, and token savings to a JSON-friendly dict."""
        data: Dict[str, Any] = {
            "mode": self.mode,
            "original_size": list(self.original_size),
            "compressed_size": list(self.compressed_size),
            "pixel_reduction_pct": round(
                (1.0 - (self.compressed_size[0] * self.compressed_size[1]) / max(1, self.original_size[0] * self.original_size[1]))
                * 100.0,
                2,
            ),
            "ocr_backend": self.ocr_backend,
            "token_savings": self.token_savings,
            "region_count": len(self.regions),
            "regions": [r.to_dict() for r in self.regions],
            "coordinate_mapper": self.mapper.to_dict(),
            "compact_layout": self.compact_layout,
        }
        if self.changed_ratio is not None:
            data["changed_pixel_ratio"] = round(self.changed_ratio, 4)
        return data


@dataclass
class SequenceItem:
    """One kept keyframe/delta inside a compressed image sequence."""

    index: int
    kind: Literal["keyframe", "delta"]
    result: CompressionResult


@dataclass
class SequenceResult:
    """Output of compressing a multi-step GUI trace or video frame sequence."""

    total_frames: int
    kept_frames: int
    dropped_duplicates: int
    items: List[SequenceItem]
    total_original_tokens: Dict[str, int]
    total_compressed_tokens: Dict[str, int]
    reduction_pct: Dict[str, float]


def compress_image(
    source: ImageInput,
    mode: CompressionMode = "auto",
    provider: ProviderName = "claude",
    target_tokens: Optional[int] = None,
    max_edge: Optional[int] = None,
    som: bool = False,
    enable_ocr: bool = False,
    custom_ocr: Optional[OCRCallback] = None,
    max_regions: int = 24,
) -> CompressionResult:
    """Compress a single image/screenshot into a token-efficient visual context.

    Modes:
    - ``trim``: Prune outer margins & collapse wide uniform internal bands.
    - ``atlas``: Detect high-entropy UI/content ROIs and 2D-pack them into a dense sprite atlas.
    - ``som``: Trim whitespace, detect UI regions, and draw Set-of-Mark ID tags.
    - ``adaptive``: Entropy-aware scaling to fit ``target_tokens`` or ``max_edge``.
    - ``auto``: Evaluates ``trim`` vs ``atlas`` and picks the strategy with higher token savings
      while preserving structural readability.
    """
    orig_img = load_image(source)
    orig_size = orig_img.size

    regions = detect_ui_regions(orig_img, max_regions=max_regions)

    ocr_bridge = OptionalOCRBridge(custom_ocr=custom_ocr) if (enable_ocr or custom_ocr) else None
    if ocr_bridge is not None:
        regions = ocr_bridge.enrich_regions(orig_img, regions)
    ocr_backend = ocr_bridge.backend_name if ocr_bridge is not None else "none"

    chosen_mode: str = mode
    if mode == "adaptive":
        comp_img = orig_img.copy()
        mapper = CoordinateMapper(mode="identity", orig_size=orig_size, comp_size=orig_size)
        if target_tokens is None and max_edge is None:
            max_edge = 1024
        comp_img, mapper = adaptive_scale_to_budget(
            comp_img, mapper, target_tokens=target_tokens, provider=provider, max_edge=max_edge
        )
        if som and regions:
            comp_img = render_som_overlay(comp_img, regions, mapper=mapper, use_packed=False)
    elif mode == "trim":
        comp_img, mapper = trim_and_collapse_whitespace(orig_img)
        if target_tokens is not None or max_edge is not None:
            comp_img, mapper = adaptive_scale_to_budget(
                comp_img, mapper, target_tokens=target_tokens, provider=provider, max_edge=max_edge
            )
        if som and regions:
            comp_img = render_som_overlay(comp_img, regions, mapper=mapper, use_packed=False)
    elif mode == "som":
        comp_img, mapper = trim_and_collapse_whitespace(orig_img)
        if target_tokens is not None or max_edge is not None:
            comp_img, mapper = adaptive_scale_to_budget(
                comp_img, mapper, target_tokens=target_tokens, provider=provider, max_edge=max_edge
            )
        if regions:
            comp_img = render_som_overlay(comp_img, regions, mapper=mapper, use_packed=False)
    elif mode == "atlas":
        comp_img, mapper, regions = pack_regions_atlas(orig_img, regions, draw_badges=True)
        if target_tokens is not None or max_edge is not None:
            comp_img, mapper = adaptive_scale_to_budget(
                comp_img, mapper, target_tokens=target_tokens, provider=provider, max_edge=max_edge
            )
    elif mode == "auto":
        orig_tok = estimate_tokens(*orig_size, provider=provider).tokens
        trim_img, trim_mapper = trim_and_collapse_whitespace(orig_img)
        trim_tok = estimate_tokens(*trim_img.size, provider=provider).tokens

        atlas_img, atlas_mapper, atlas_regions = pack_regions_atlas(
            orig_img, regions, draw_badges=True
        )
        atlas_tok = estimate_tokens(*atlas_img.size, provider=provider).tokens

        # Prefer atlas when it saves meaningfully more tokens than whitespace trim
        if regions and atlas_tok < trim_tok * 0.88:
            chosen_mode = "auto:atlas"
            comp_img, mapper, regions = atlas_img, atlas_mapper, atlas_regions
        else:
            chosen_mode = "auto:trim"
            comp_img, mapper = trim_img, trim_mapper
            if som and regions:
                comp_img = render_som_overlay(comp_img, regions, mapper=mapper, use_packed=False)

        # Guard against aspect-ratio token inflation or dense screens where structural
        # pruning alone saves < 25%: apply gentle entropy-aware scaling within legible bounds.
        cur_tok = estimate_tokens(*comp_img.size, provider=provider).tokens
        if target_tokens is not None or max_edge is not None:
            comp_img, mapper = adaptive_scale_to_budget(
                comp_img, mapper, target_tokens=target_tokens, provider=provider, max_edge=max_edge
            )
        elif cur_tok > orig_tok * 0.75:
            auto_budget = max(256, int(orig_tok * 0.65))
            comp_img, mapper = adaptive_scale_to_budget(
                comp_img, mapper, target_tokens=auto_budget, provider=provider, max_edge=1280
            )
            chosen_mode = f"{chosen_mode}+adaptive"
    else:
        raise ValueError(f"Unsupported compression mode: {mode!r}")

    savings = compute_savings(orig_size, comp_img.size)
    compact_layout = format_compact_layout(regions, orig_size, comp_img.size, chosen_mode)

    return CompressionResult(
        mode=chosen_mode,
        original_size=orig_size,
        compressed_size=comp_img.size,
        image=comp_img,
        regions=regions,
        mapper=mapper,
        token_savings=savings,
        compact_layout=compact_layout,
        ocr_backend=ocr_backend,
    )


def compress_diff(
    prev_source: ImageInput,
    curr_source: ImageInput,
    provider: ProviderName = "claude",
    pixel_threshold: int = 20,
    min_area: int = 256,
    enable_ocr: bool = False,
    custom_ocr: Optional[OCRCallback] = None,
) -> CompressionResult:
    """Pack only the changed visual regions between two consecutive screenshots.

    Ideal for multi-step GUI / browser agents where 85-98% of the screen stays
    unchanged across actions.
    """
    prev_img = load_image(prev_source)
    curr_img = load_image(curr_source)
    orig_size = curr_img.size

    changed_regions, changed_ratio = compute_visual_diff(
        prev_img, curr_img, pixel_threshold=pixel_threshold, min_area=min_area
    )

    ocr_bridge = OptionalOCRBridge(custom_ocr=custom_ocr) if (enable_ocr or custom_ocr) else None
    if ocr_bridge is not None and changed_regions:
        changed_regions = ocr_bridge.enrich_regions(curr_img, changed_regions)
    ocr_backend = ocr_bridge.backend_name if ocr_bridge is not None else "none"

    if not changed_regions:
        # Tiny 64x32 unchanged placeholder image
        placeholder = Image.new("RGB", (64, 32), (24, 24, 28))
        mapper = CoordinateMapper(mode="atlas", orig_size=orig_size, comp_size=(64, 32), atlas_entries=[])
        savings = compute_savings(orig_size, placeholder.size)
        layout = f"VISPACK DIFF unchanged orig={orig_size[0]}x{orig_size[1]} changed=0.00%"
        return CompressionResult(
            mode="diff:unchanged",
            original_size=orig_size,
            compressed_size=placeholder.size,
            image=placeholder,
            regions=[],
            mapper=mapper,
            token_savings=savings,
            compact_layout=layout,
            ocr_backend=ocr_backend,
            changed_ratio=0.0,
        )

    # If >55% of the screen changed, fall back to full auto compression on curr_img
    if changed_ratio > 0.55:
        res = compress_image(
            curr_img,
            mode="auto",
            provider=provider,
            enable_ocr=enable_ocr,
            custom_ocr=custom_ocr,
        )
        res.mode = f"diff:full({res.mode})"
        res.changed_ratio = changed_ratio
        return res

    delta_img, mapper, packed_regions = pack_regions_atlas(
        curr_img, changed_regions, draw_badges=True
    )
    savings = compute_savings(orig_size, delta_img.size)
    layout = format_compact_layout(packed_regions, orig_size, delta_img.size, "diff:delta")

    return CompressionResult(
        mode="diff:delta",
        original_size=orig_size,
        compressed_size=delta_img.size,
        image=delta_img,
        regions=packed_regions,
        mapper=mapper,
        token_savings=savings,
        compact_layout=layout,
        ocr_backend=ocr_backend,
        changed_ratio=changed_ratio,
    )


def compress_sequence(
    sources: Sequence[ImageInput],
    provider: ProviderName = "claude",
    dedup_hamming: int = 3,
    use_diff: bool = True,
    mode: CompressionMode = "auto",
) -> SequenceResult:
    """Deduplicate and compress a multi-frame GUI trace or video frame sequence."""
    if not sources:
        zero = {p: 0 for p in ("claude", "openai", "gemini", "qwen")}
        return SequenceResult(
            total_frames=0,
            kept_frames=0,
            dropped_duplicates=0,
            items=[],
            total_original_tokens=zero,
            total_compressed_tokens=dict(zero),
            reduction_pct={p: 0.0 for p in zero},
        )

    images = [load_image(s) for s in sources]
    items: List[SequenceItem] = []
    dropped = 0
    prev_kept_img: Optional[Image.Image] = None
    prev_kept_hash: Optional[int] = None

    orig_totals = {p: 0 for p in ("claude", "openai", "gemini", "qwen")}
    comp_totals = {p: 0 for p in ("claude", "openai", "gemini", "qwen")}

    for idx, img in enumerate(images):
        frame_savings = compute_savings(img.size, img.size)
        for p in orig_totals:
            orig_totals[p] += int(frame_savings[p]["original_tokens"])

        cur_hash = dhash(img)
        if prev_kept_hash is not None and hamming_distance(prev_kept_hash, cur_hash) <= dedup_hamming:
            # Verify via pixel diff to avoid accidentally dropping subtle important popups
            changed_regions, _ = compute_visual_diff(prev_kept_img, img, min_area=400)  # type: ignore[arg-type]
            if not changed_regions:
                dropped += 1
                continue

        if prev_kept_img is None or not use_diff:
            res = compress_image(img, mode=mode, provider=provider)
            items.append(SequenceItem(index=idx, kind="keyframe", result=res))
        else:
            res = compress_diff(prev_kept_img, img, provider=provider)
            kind: Literal["keyframe", "delta"] = "delta" if res.mode == "diff:delta" else "keyframe"
            items.append(SequenceItem(index=idx, kind=kind, result=res))

        for p in comp_totals:
            comp_totals[p] += int(res.token_savings[p]["compressed_tokens"])

        prev_kept_img = img
        prev_kept_hash = cur_hash

    reduction_pct: Dict[str, float] = {}
    for p in orig_totals:
        o = orig_totals[p]
        c = comp_totals[p]
        reduction_pct[p] = round(((o - c) / o) * 100.0, 2) if o > 0 else 0.0

    return SequenceResult(
        total_frames=len(images),
        kept_frames=len(items),
        dropped_duplicates=dropped,
        items=items,
        total_original_tokens=orig_totals,
        total_compressed_tokens=comp_totals,
        reduction_pct=reduction_pct,
    )


def inspect_region_crop(
    source: ImageInput,
    manifest: Dict[str, Any],
    region_id: int,
    pad: int = 8,
) -> Image.Image:
    """Progressive zoom: crop a full-resolution region #id from the original image."""
    orig = load_image(source)
    w, h = orig.size
    for reg in manifest.get("regions", []):
        if int(reg["id"]) == int(region_id):
            x1, y1, x2, y2 = reg["orig_bbox"]
            return orig.crop(
                (max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad))
            )
    raise KeyError(f"Region #{region_id} not found in manifest.")
