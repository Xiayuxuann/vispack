"""High-level visual context compression pipeline for multimodal & GUI agents."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image

from vispack.cv_engine import (
    CoordinateMapper,
    Region,
    adaptive_scale_to_budget,
    compute_visual_diff,
    detect_ui_regions,
    dhash,
    ensure_rgb,
    fuse_external_regions,
    gradient_energy,
    hamming_distance,
    pack_regions_atlas,
    render_som_overlay,
    snap_to_provider_tile_boundary,
    to_gray_array,
    trim_and_collapse_whitespace,
)
from vispack.media import (
    OutputFormat,
    encode_image_bytes,
    extract_animation_frames,
    extract_pdf_pages,
    extract_video_frames,
)
from vispack.ocr_bridge import OCRCallback, OptionalOCRBridge, format_compact_layout
from vispack.quality import QualityReport, evaluate_visual_quality
from vispack.report import render_html_report
from vispack.salience import score_regions_for_query
from vispack.tokens import ProviderName, compute_savings, estimate_tokens

ImageInput = Union[str, Path, Image.Image]
CompressionMode = Literal["auto", "trim", "atlas", "som", "adaptive"]
GranularityMode = Literal["coarse", "fine"]


def load_image(source: ImageInput) -> Image.Image:
    """Load an image from disk path or PIL Image and normalize to RGB."""
    if isinstance(source, Image.Image):
        return ensure_rgb(source)
    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    with Image.open(path) as img:
        return ensure_rgb(img.copy())


def image_to_base64(img: Image.Image, fmt: OutputFormat = "png", quality: int = 88) -> str:
    raw, _ = encode_image_bytes(img, fmt=fmt, quality=quality)
    return base64.b64encode(raw).decode("ascii")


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
    quality: Optional[QualityReport] = None
    byte_stats: Optional[Dict[str, float | int | str]] = None
    query: Optional[str] = None
    query_scores: Optional[Dict[int, float]] = None

    def map_to_original(self, x: float, y: float) -> Optional[Tuple[int, int]]:
        """Map a click coordinate on the compressed image back to original pixels."""
        return self.mapper.to_original(x, y)

    def map_to_compressed(self, x: float, y: float) -> Optional[Tuple[int, int]]:
        """Map an original screen coordinate onto the compressed image."""
        return self.mapper.to_compressed(x, y)

    def to_html_report(self, orig_source: ImageInput) -> str:
        """Render a self-contained interactive HTML coordinate-mapping inspection report."""
        return render_html_report(load_image(orig_source), self)

    def to_manifest(self) -> Dict[str, Any]:
        """Serialize regions, mapper, quality, and token savings to a JSON-friendly dict."""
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
        if self.quality is not None:
            data["quality"] = self.quality.to_dict()
        if self.byte_stats is not None:
            data["byte_stats"] = self.byte_stats
        if self.query:
            data["query"] = self.query
        if self.query_scores:
            data["query_scores"] = {str(k): v for k, v in self.query_scores.items()}
        return data


@dataclass
class SequenceItem:
    """One kept keyframe/delta inside a compressed image sequence."""

    index: int
    kind: Literal["keyframe", "delta"]
    result: CompressionResult


@dataclass
class SequenceResult:
    """Output of compressing a multi-step GUI trace, animated GIF, PDF, or video frames."""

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
    granularity: GranularityMode = "coarse",
    salience_scaling: bool = False,
    query: Optional[str] = None,
    external_regions: Optional[Sequence[Any]] = None,
    fuse_with_cv: bool = True,
    tile_align: bool = False,
    compute_quality: bool = True,
    compute_bytes: bool = False,
    output_format: OutputFormat = "png",
) -> CompressionResult:
    """Compress a single image/screenshot into a token-efficient visual context.

    Modes:
    - ``trim``: Prune outer margins & collapse wide uniform internal bands.
    - ``atlas``: Detect high-entropy UI/content ROIs and 2D-pack them into a dense sprite atlas.
    - ``som``: Trim whitespace, detect UI regions, and draw Set-of-Mark ID tags.
    - ``adaptive``: Entropy-aware scaling to fit ``target_tokens`` or ``max_edge``.
    - ``auto``: Evaluates ``trim`` vs ``atlas`` and picks the lowest-token strategy while
      protecting text legibility.

    When ``query`` is supplied (e.g. ``"click Save button"``), regions matching the
    NLP/UI intent stay at 1.0x sharpness while large off-task panels downscale.
    """
    orig_img = load_image(source)
    orig_size = orig_img.size

    # Precompute array + gradient once and share across trim & region detection
    orig_arr = np.asarray(orig_img)
    orig_grad = gradient_energy(to_gray_array(orig_arr))
    precomp = (orig_arr, orig_grad)

    detect_granularity: GranularityMode = (
        "coarse" if mode == "atlas" else granularity
    )
    if external_regions is not None:
        cv_fallback = (
            detect_ui_regions(
                orig_img,
                max_regions=max_regions,
                granularity=detect_granularity,
                _precomputed=precomp,
            )
            if fuse_with_cv
            else None
        )
        regions = fuse_external_regions(
            orig_img,
            external_regions,
            cv_regions=cv_fallback,
            max_regions=max_regions,
        )
    else:
        regions = detect_ui_regions(
            orig_img,
            max_regions=max_regions,
            granularity=detect_granularity,
            _precomputed=precomp,
        )

    ocr_bridge = OptionalOCRBridge(custom_ocr=custom_ocr) if (enable_ocr or custom_ocr) else None
    if ocr_bridge is not None:
        regions = ocr_bridge.enrich_regions(orig_img, regions)
    ocr_backend = ocr_bridge.backend_name if ocr_bridge is not None else "none"

    query_scores = score_regions_for_query(regions, query, orig_size) if query else None
    effective_salience = salience_scaling or (query_scores is not None)

    chosen_mode: str = mode
    eval_img: Optional[Image.Image] = None
    if mode == "adaptive":
        comp_img = orig_img.copy()
        mapper = CoordinateMapper(mode="identity", orig_size=orig_size, comp_size=orig_size)
        if target_tokens is None and max_edge is None:
            max_edge = 1024
        comp_img, mapper = adaptive_scale_to_budget(
            comp_img, mapper, target_tokens=target_tokens, provider=provider, max_edge=max_edge
        )
        eval_img = comp_img
        if som and regions:
            comp_img = render_som_overlay(comp_img, regions, mapper=mapper, use_packed=False)
    elif mode == "trim":
        comp_img, mapper = trim_and_collapse_whitespace(orig_img, _precomputed=precomp)
        if target_tokens is not None or max_edge is not None:
            comp_img, mapper = adaptive_scale_to_budget(
                comp_img, mapper, target_tokens=target_tokens, provider=provider, max_edge=max_edge
            )
        eval_img = comp_img
        if som and regions:
            comp_img = render_som_overlay(comp_img, regions, mapper=mapper, use_packed=False)
    elif mode == "som":
        comp_img, mapper = trim_and_collapse_whitespace(orig_img, _precomputed=precomp)
        if target_tokens is not None or max_edge is not None:
            comp_img, mapper = adaptive_scale_to_budget(
                comp_img, mapper, target_tokens=target_tokens, provider=provider, max_edge=max_edge
            )
        eval_img = comp_img
        if regions:
            comp_img = render_som_overlay(comp_img, regions, mapper=mapper, use_packed=False)
    elif mode == "atlas":
        comp_img, mapper, regions = pack_regions_atlas(
            orig_img,
            regions,
            draw_badges=True,
            salience_scaling=effective_salience,
            query_scores=query_scores,
        )
        if target_tokens is not None or max_edge is not None:
            comp_img, mapper = adaptive_scale_to_budget(
                comp_img, mapper, target_tokens=target_tokens, provider=provider, max_edge=max_edge
            )
        eval_img = comp_img
    elif mode == "auto":
        orig_tok = estimate_tokens(*orig_size, provider=provider).tokens
        trim_img, trim_mapper = trim_and_collapse_whitespace(orig_img, _precomputed=precomp)
        trim_tok = estimate_tokens(*trim_img.size, provider=provider).tokens

        coarse_regions = (
            regions
            if detect_granularity == "coarse"
            else detect_ui_regions(
                orig_img,
                max_regions=max_regions,
                granularity="coarse",
                _precomputed=precomp,
            )
        )
        coarse_q_scores = (
            score_regions_for_query(coarse_regions, query, orig_size) if query else None
        )
        atlas_img, atlas_mapper, atlas_regions = pack_regions_atlas(
            orig_img,
            coarse_regions,
            draw_badges=True,
            salience_scaling=effective_salience,
            query_scores=coarse_q_scores,
        )
        atlas_tok = estimate_tokens(*atlas_img.size, provider=provider).tokens

        if coarse_regions and (atlas_tok < trim_tok * 0.88 or query is not None):
            if query:
                chosen_mode = "auto:query_atlas"
            elif salience_scaling:
                chosen_mode = "auto:salience_atlas"
            else:
                chosen_mode = "auto:atlas"
            comp_img, mapper, regions = atlas_img, atlas_mapper, atlas_regions
            query_scores = coarse_q_scores
            eval_img = comp_img
        else:
            chosen_mode = "auto:trim"
            comp_img, mapper = trim_img, trim_mapper
            eval_img = comp_img
            if som and regions:
                comp_img = render_som_overlay(comp_img, regions, mapper=mapper, use_packed=False)

        cur_tok = estimate_tokens(*comp_img.size, provider=provider).tokens
        if target_tokens is not None or max_edge is not None:
            comp_img, mapper = adaptive_scale_to_budget(
                comp_img, mapper, target_tokens=target_tokens, provider=provider, max_edge=max_edge
            )
            eval_img = comp_img
        elif cur_tok > orig_tok * 0.75:
            auto_budget = max(256, int(orig_tok * 0.65))
            comp_img, mapper = adaptive_scale_to_budget(
                comp_img, mapper, target_tokens=auto_budget, provider=provider, max_edge=1280
            )
            eval_img = comp_img
            chosen_mode = f"{chosen_mode}+adaptive"
    else:
        raise ValueError(f"Unsupported compression mode: {mode!r}")

    if tile_align or (mode == "auto" and provider in ("openai", "gemini")):
        snapped_img, snapped_mapper = snap_to_provider_tile_boundary(
            comp_img, mapper, provider=provider
        )
        if snapped_img.size != comp_img.size:
            comp_img, mapper = snapped_img, snapped_mapper
            if eval_img is not None and eval_img.size != comp_img.size:
                eval_img = eval_img.resize(comp_img.size, Image.Resampling.LANCZOS)
            chosen_mode = f"{chosen_mode}+tile_snap"

    savings = compute_savings(orig_size, comp_img.size)
    compact_layout = format_compact_layout(regions, orig_size, comp_img.size, chosen_mode)
    qual = (
        evaluate_visual_quality(orig_img, eval_img or comp_img, regions, mapper)
        if compute_quality
        else None
    )

    byte_stats: Optional[Dict[str, float | int | str]] = None
    if compute_bytes:
        if isinstance(source, (str, Path)) and Path(source).exists():
            orig_byte_len = Path(source).stat().st_size
        else:
            orig_bytes, _ = encode_image_bytes(orig_img, fmt="png")
            orig_byte_len = len(orig_bytes)
        comp_bytes, comp_mime = encode_image_bytes(comp_img, fmt=output_format)
        byte_red = round((1.0 - len(comp_bytes) / max(1, orig_byte_len)) * 100.0, 2)
        byte_stats = {
            "format": output_format,
            "mime_type": comp_mime,
            "original_bytes": orig_byte_len,
            "compressed_bytes": len(comp_bytes),
            "byte_reduction_pct": byte_red,
        }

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
        quality=qual,
        byte_stats=byte_stats,
        query=query,
        query_scores=query_scores,
    )


def compress_diff(
    prev_source: ImageInput,
    curr_source: ImageInput,
    provider: ProviderName = "claude",
    pixel_threshold: int = 20,
    min_area: int = 256,
    enable_ocr: bool = False,
    custom_ocr: Optional[OCRCallback] = None,
    compute_quality: bool = True,
) -> CompressionResult:
    """Pack only the changed visual regions between two consecutive screenshots."""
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

    if changed_ratio > 0.55:
        res = compress_image(
            curr_img,
            mode="auto",
            provider=provider,
            enable_ocr=enable_ocr,
            custom_ocr=custom_ocr,
            compute_quality=compute_quality,
        )
        res.mode = f"diff:full({res.mode})"
        res.changed_ratio = changed_ratio
        return res

    delta_img, mapper, packed_regions = pack_regions_atlas(
        curr_img, changed_regions, draw_badges=True
    )
    savings = compute_savings(orig_size, delta_img.size)
    layout = format_compact_layout(packed_regions, orig_size, delta_img.size, "diff:delta")
    qual = evaluate_visual_quality(curr_img, delta_img, packed_regions, mapper) if compute_quality else None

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
        quality=qual,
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
            changed_regions, _ = compute_visual_diff(prev_kept_img, img, min_area=400)  # type: ignore[arg-type]
            if not changed_regions:
                dropped += 1
                continue

        if prev_kept_img is None or not use_diff:
            res = compress_image(img, mode=mode, provider=provider, compute_quality=False)
            items.append(SequenceItem(index=idx, kind="keyframe", result=res))
        else:
            res = compress_diff(prev_kept_img, img, provider=provider, compute_quality=False)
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


def compress_recording(
    source: Union[str, Path],
    provider: ProviderName = "claude",
    max_frames: int = 60,
    sample_stride: int = 1,
    dedup_hamming: int = 3,
    mode: CompressionMode = "auto",
) -> SequenceResult:
    """Compress an animated GIF or WebP screen recording into deduplicated keyframes + deltas."""
    frames = extract_animation_frames(source, max_frames=max_frames, sample_stride=sample_stride)
    return compress_sequence(
        frames,
        provider=provider,
        dedup_hamming=dedup_hamming,
        use_diff=True,
        mode=mode,
    )


def compress_pdf(
    source: Union[str, Path],
    provider: ProviderName = "claude",
    dpi: int = 150,
    max_pages: int = 30,
    mode: CompressionMode = "auto",
) -> SequenceResult:
    """Render and visually compress PDF pages (requires optional pypdfium2 or PyMuPDF)."""
    pages = extract_pdf_pages(source, dpi=dpi, max_pages=max_pages)
    return compress_sequence(
        pages,
        provider=provider,
        dedup_hamming=1,
        use_diff=False,
        mode=mode,
    )


def compress_video(
    source: Union[str, Path],
    provider: ProviderName = "claude",
    max_frames: int = 60,
    sample_fps: float = 1.0,
    dedup_hamming: int = 3,
    mode: CompressionMode = "auto",
) -> SequenceResult:
    """Sample, deduplicate, and delta-compress an .mp4/.mov/.mkv screen recording."""
    frames = extract_video_frames(source, max_frames=max_frames, sample_fps=sample_fps)
    return compress_sequence(
        frames,
        provider=provider,
        dedup_hamming=dedup_hamming,
        use_diff=True,
        mode=mode,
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
