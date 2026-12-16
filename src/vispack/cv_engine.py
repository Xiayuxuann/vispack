"""Core Computer Vision engine for visual context compression.

Provides fast, vectorized NumPy + Pillow primitives for:
- Adaptive outer margin & internal dead-band whitespace pruning
- UI / semantic region segmentation with reading-order sorting
- 2D Shelf ROI Atlas bin packing
- Set-of-Mark (SoM) visual grounding overlays
- Temporal screenshot diffing & perceptual dHash frame deduplication
- Exact bidirectional coordinate mapping back to original screen pixels
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from vispack.tokens import ProviderName, estimate_tokens


@dataclass
class BBox:
    """Axis-aligned bounding box in pixel coordinates [x1, y1, x2, y2)."""

    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def center(self) -> Tuple[int, int]:
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)

    def expand(self, pad: int, max_w: int, max_h: int) -> "BBox":
        return BBox(
            max(0, self.x1 - pad),
            max(0, self.y1 - pad),
            min(max_w, self.x2 + pad),
            min(max_h, self.y2 + pad),
        )

    def iou(self, other: "BBox") -> float:
        ix1 = max(self.x1, other.x1)
        iy1 = max(self.y1, other.y1)
        ix2 = min(self.x2, other.x2)
        iy2 = min(self.y2, other.y2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if inter <= 0:
            return 0.0
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0

    def intersects(self, other: "BBox", gap: int = 0) -> bool:
        return not (
            self.x2 + gap < other.x1
            or other.x2 + gap < self.x1
            or self.y2 + gap < other.y1
            or other.y2 + gap < self.y1
        )

    def union(self, other: "BBox") -> "BBox":
        return BBox(
            min(self.x1, other.x1),
            min(self.y1, other.y1),
            max(self.x2, other.x2),
            max(self.y2, other.y2),
        )

    def contains_point(self, x: float, y: float) -> bool:
        return self.x1 <= x < self.x2 and self.y1 <= y < self.y2

    def to_list(self) -> List[int]:
        return [int(self.x1), int(self.y1), int(self.x2), int(self.y2)]

    @classmethod
    def from_list(cls, vals: Sequence[int]) -> "BBox":
        return cls(int(vals[0]), int(vals[1]), int(vals[2]), int(vals[3]))


@dataclass
class Region:
    """Detected visual/UI region with metadata and optional OCR text."""

    id: int
    orig_bbox: BBox
    packed_bbox: Optional[BBox] = None
    kind_hint: str = "panel"
    edge_density: float = 0.0
    area_ratio: float = 0.0
    text: str = ""

    def to_dict(self) -> Dict[str, Any]:
        cx, cy = self.orig_bbox.center
        data: Dict[str, Any] = {
            "id": self.id,
            "kind": self.kind_hint,
            "orig_bbox": self.orig_bbox.to_list(),
            "orig_center": [cx, cy],
            "area_ratio": round(self.area_ratio, 4),
            "edge_density": round(self.edge_density, 4),
        }
        if self.packed_bbox is not None:
            data["packed_bbox"] = self.packed_bbox.to_list()
        if self.text:
            data["text"] = self.text
        return data


@dataclass
class SpanMap:
    """1D coordinate mapping segment between original and compressed axes."""

    orig_start: int
    orig_end: int
    comp_start: int
    comp_end: int

    def to_dict(self) -> Dict[str, int]:
        return {
            "orig_start": self.orig_start,
            "orig_end": self.orig_end,
            "comp_start": self.comp_start,
            "comp_end": self.comp_end,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, int]) -> "SpanMap":
        return cls(**data)


@dataclass
class CoordinateMapper:
    """Maps (x, y) coordinates between compressed images and original screens."""

    mode: Literal["identity", "seam_collapse", "atlas"]
    orig_size: Tuple[int, int]
    comp_size: Tuple[int, int]
    scale_x: float = 1.0
    scale_y: float = 1.0
    x_spans: List[SpanMap] = field(default_factory=list)
    y_spans: List[SpanMap] = field(default_factory=list)
    atlas_entries: List[Dict[str, Any]] = field(default_factory=list)

    def with_scale(self, new_comp_size: Tuple[int, int]) -> "CoordinateMapper":
        """Return a new mapper incorporating an additional resize step."""
        old_w, old_h = self.comp_size
        new_w, new_h = new_comp_size
        if old_w <= 0 or old_h <= 0:
            return self
        sx = new_w / old_w
        sy = new_h / old_h
        return CoordinateMapper(
            mode=self.mode,
            orig_size=self.orig_size,
            comp_size=new_comp_size,
            scale_x=self.scale_x * sx,
            scale_y=self.scale_y * sy,
            x_spans=list(self.x_spans),
            y_spans=list(self.y_spans),
            atlas_entries=list(self.atlas_entries),
        )

    @staticmethod
    def _map_1d_to_orig(val: float, spans: Sequence[SpanMap], max_orig: int) -> int:
        for sp in spans:
            if sp.comp_start <= val <= sp.comp_end:
                comp_len = max(1, sp.comp_end - sp.comp_start)
                orig_len = max(1, sp.orig_end - sp.orig_start)
                ratio = (val - sp.comp_start) / comp_len
                mapped = sp.orig_start + ratio * orig_len
                return int(max(0, min(max_orig - 1, round(mapped))))
        # Snap to nearest span if falling in a synthetic gap
        if not spans:
            return int(max(0, min(max_orig - 1, round(val))))
        best = min(
            spans,
            key=lambda s: min(abs(val - s.comp_start), abs(val - s.comp_end)),
        )
        if val < best.comp_start:
            return best.orig_start
        return max(0, best.orig_end - 1)

    @staticmethod
    def _map_1d_to_comp(val: float, spans: Sequence[SpanMap], max_comp: int) -> int:
        for sp in spans:
            if sp.orig_start <= val <= sp.orig_end:
                orig_len = max(1, sp.orig_end - sp.orig_start)
                comp_len = max(1, sp.comp_end - sp.comp_start)
                ratio = (val - sp.orig_start) / orig_len
                mapped = sp.comp_start + ratio * comp_len
                return int(max(0, min(max_comp - 1, round(mapped))))
        if not spans:
            return int(max(0, min(max_comp - 1, round(val))))
        best = min(
            spans,
            key=lambda s: min(abs(val - s.orig_start), abs(val - s.orig_end)),
        )
        if val < best.orig_start:
            return best.comp_start
        return max(0, best.comp_end - 1)

    def to_original(self, x: float, y: float) -> Optional[Tuple[int, int]]:
        """Convert (x, y) in the compressed image back to original screen pixels."""
        unscaled_x = x / self.scale_x if self.scale_x > 0 else x
        unscaled_y = y / self.scale_y if self.scale_y > 0 else y

        if self.mode == "identity":
            ox = int(max(0, min(self.orig_size[0] - 1, round(unscaled_x))))
            oy = int(max(0, min(self.orig_size[1] - 1, round(unscaled_y))))
            return (ox, oy)

        if self.mode == "seam_collapse":
            ox = self._map_1d_to_orig(unscaled_x, self.x_spans, self.orig_size[0])
            oy = self._map_1d_to_orig(unscaled_y, self.y_spans, self.orig_size[1])
            return (ox, oy)

        if self.mode == "atlas":
            for entry in self.atlas_entries:
                pb = BBox.from_list(entry["packed_bbox"])
                if pb.contains_point(unscaled_x, unscaled_y):
                    ob = BBox.from_list(entry["orig_bbox"])
                    rx = (unscaled_x - pb.x1) / max(1, pb.width)
                    ry = (unscaled_y - pb.y1) / max(1, pb.height)
                    ox = int(max(0, min(self.orig_size[0] - 1, round(ob.x1 + rx * ob.width))))
                    oy = int(max(0, min(self.orig_size[1] - 1, round(ob.y1 + ry * ob.height))))
                    return (ox, oy)
            return None

        return None

    def to_compressed(self, x: float, y: float) -> Optional[Tuple[int, int]]:
        """Convert (x, y) in the original image into compressed image pixels."""
        if self.mode == "identity":
            cx = int(max(0, min(self.comp_size[0] - 1, round(x * self.scale_x))))
            cy = int(max(0, min(self.comp_size[1] - 1, round(y * self.scale_y))))
            return (cx, cy)

        if self.mode == "seam_collapse":
            pre_w = max(1, int(round(self.comp_size[0] / self.scale_x)))
            pre_h = max(1, int(round(self.comp_size[1] / self.scale_y)))
            ux = self._map_1d_to_comp(x, self.x_spans, pre_w)
            uy = self._map_1d_to_comp(y, self.y_spans, pre_h)
            cx = int(max(0, min(self.comp_size[0] - 1, round(ux * self.scale_x))))
            cy = int(max(0, min(self.comp_size[1] - 1, round(uy * self.scale_y))))
            return (cx, cy)

        if self.mode == "atlas":
            for entry in self.atlas_entries:
                ob = BBox.from_list(entry["orig_bbox"])
                if ob.contains_point(x, y):
                    pb = BBox.from_list(entry["packed_bbox"])
                    rx = (x - ob.x1) / max(1, ob.width)
                    ry = (y - ob.y1) / max(1, ob.height)
                    ux = pb.x1 + rx * pb.width
                    uy = pb.y1 + ry * pb.height
                    cx = int(max(0, min(self.comp_size[0] - 1, round(ux * self.scale_x))))
                    cy = int(max(0, min(self.comp_size[1] - 1, round(uy * self.scale_y))))
                    return (cx, cy)
            return None

        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "orig_size": list(self.orig_size),
            "comp_size": list(self.comp_size),
            "scale_x": self.scale_x,
            "scale_y": self.scale_y,
            "x_spans": [s.to_dict() for s in self.x_spans],
            "y_spans": [s.to_dict() for s in self.y_spans],
            "atlas_entries": self.atlas_entries,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CoordinateMapper":
        return cls(
            mode=data["mode"],
            orig_size=(int(data["orig_size"][0]), int(data["orig_size"][1])),
            comp_size=(int(data["comp_size"][0]), int(data["comp_size"][1])),
            scale_x=float(data.get("scale_x", 1.0)),
            scale_y=float(data.get("scale_y", 1.0)),
            x_spans=[SpanMap.from_dict(s) for s in data.get("x_spans", [])],
            y_spans=[SpanMap.from_dict(s) for s in data.get("y_spans", [])],
            atlas_entries=list(data.get("atlas_entries", [])),
        )


def ensure_rgb(img: Image.Image) -> Image.Image:
    """Convert any PIL image cleanly into RGB mode."""
    if img.mode == "RGB":
        return img
    if img.mode in ("RGBA", "LA"):
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[-1])
        return bg
    return img.convert("RGB")


def to_gray_array(rgb_arr: np.ndarray) -> np.ndarray:
    """Vectorized luminance conversion returning float32 grayscale (H, W)."""
    return (
        0.299 * rgb_arr[..., 0].astype(np.float32)
        + 0.587 * rgb_arr[..., 1].astype(np.float32)
        + 0.114 * rgb_arr[..., 2].astype(np.float32)
    )


def gradient_energy(gray: np.ndarray) -> np.ndarray:
    """Fast Sobel-like gradient magnitude map (H, W) in float32."""
    h, w = gray.shape
    grad = np.zeros_like(gray, dtype=np.float32)
    if w > 1:
        grad[:, 1:] += np.abs(gray[:, 1:] - gray[:, :-1])
    if h > 1:
        grad[1:, :] += np.abs(gray[1:, :] - gray[:-1, :])
    return grad


def estimate_background_rgb(rgb_arr: np.ndarray) -> np.ndarray:
    """Estimate dominant background color from image borders (supports dark/light UI)."""
    h, w, _ = rgb_arr.shape
    borders = np.concatenate(
        [
            rgb_arr[0, :, :],
            rgb_arr[h - 1, :, :],
            rgb_arr[:, 0, :],
            rgb_arr[:, w - 1, :],
        ],
        axis=0,
    )
    # Quantize to buckets of 8 to find dominant mode cleanly
    quantized = (borders // 8) * 8
    # Pack RGB into a single int for fast unique counting
    packed = (
        quantized[:, 0].astype(np.int32) * 65536
        + quantized[:, 1].astype(np.int32) * 256
        + quantized[:, 2].astype(np.int32)
    )
    vals, counts = np.unique(packed, return_counts=True)
    dominant = int(vals[int(np.argmax(counts))])
    r = (dominant >> 16) & 255
    g = (dominant >> 8) & 255
    b = dominant & 255
    return np.array([r, g, b], dtype=np.float32)


def _find_active_spans(
    active_1d: np.ndarray,
    min_dead_band: int,
    pad: int,
) -> List[Tuple[int, int]]:
    """Find contiguous active [start, end) spans, keeping gaps shorter than min_dead_band."""
    length = len(active_1d)
    indices = np.flatnonzero(active_1d)
    if len(indices) == 0:
        return [(0, length)]

    spans: List[Tuple[int, int]] = []
    start = max(0, int(indices[0]) - pad)
    prev = int(indices[0])

    for idx_val in indices[1:]:
        idx = int(idx_val)
        if idx - prev > min_dead_band + 2 * pad:
            end = min(length, prev + pad + 1)
            spans.append((start, end))
            start = max(0, idx - pad)
        prev = idx

    end = min(length, prev + pad + 1)
    spans.append((start, end))

    # Merge any overlapping spans after padding
    merged: List[Tuple[int, int]] = []
    for s, e in spans:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def _detect_scrollbar_crop_x(arr: np.ndarray, grad: np.ndarray) -> int:
    """Detect a desktop browser vertical scrollbar along the far-right edge (<= 20px).

    Checks the page body (15%-85% height, avoiding top header icons) for a blank
    margin adjacent to a high-contrast vertical scrollbar track.
    """
    h, w, _ = arr.shape
    if w < 320 or h < 200:
        return w
    sb_w = 18
    y1, y2 = int(h * 0.15), int(h * 0.85)
    margin_slice = grad[y1:y2, max(0, w - sb_w - 36) : w - sb_w]
    edge_slice = grad[y1:y2, w - sb_w :]
    if margin_slice.size == 0 or edge_slice.size == 0:
        return w
    margin_density = float((margin_slice > 14.0).mean())
    edge_density = float((edge_slice > 14.0).mean())
    if margin_density < 0.015 and edge_density > 0.025:
        return w - sb_w
    return w


def _compute_realworld_activity_mask(
    arr: np.ndarray,
    grad: np.ndarray,
    grad_threshold: float = 12.0,
    color_threshold: float = 20.0,
) -> Tuple[np.ndarray, int]:
    """Compute a robust foreground activity mask that handles real multi-tone web pages.

    Handles:
    - Multi-band page backgrounds (e.g., darker body + slightly lighter header/hero)
    - Full-width 1-3px CSS hairline horizontal dividers
    - Isolated browser scrollbars on the far-right edge
    """
    h, w, _ = arr.shape
    eff_w = _detect_scrollbar_crop_x(arr, grad)

    arr_f = arr[:, :eff_w, :].astype(np.float32)
    grad_c = grad[:, :eff_w]

    # Per-row background estimate from left/right border strips (robust to multi-tone bands)
    strip = max(4, min(16, eff_w // 40))
    border_px = np.concatenate([arr_f[:, :strip, :], arr_f[:, eff_w - strip :, :]], axis=1)
    row_bg = np.median(border_px, axis=1, keepdims=True)  # (H, 1, 3)
    row_dist = np.max(np.abs(arr_f - row_bg), axis=-1)

    mask = (grad_c > grad_threshold) | (row_dist > color_threshold)

    # Suppress 1-3px full-width CSS hairline horizontal rules (active across >75% of width
    # with almost zero vertical neighbors active on the margins)
    row_ratio = mask.mean(axis=1)
    hairline_rows = np.flatnonzero(row_ratio > 0.78)
    for ry in hairline_rows:
        # Check if this row is part of a thin 1-3px divider rather than a tall busy banner
        lo = max(0, int(ry) - 3)
        hi = min(h, int(ry) + 4)
        thick_count = int((row_ratio[lo:hi] > 0.78).sum())
        if thick_count <= 3:
            mask[int(ry), :] = False

    # Suppress isolated full-height 1-2px vertical hairlines
    col_ratio = mask.mean(axis=0)
    hairline_cols = np.flatnonzero(col_ratio > 0.85)
    for cx in hairline_cols:
        lo = max(0, int(cx) - 2)
        hi = min(eff_w, int(cx) + 3)
        if int((col_ratio[lo:hi] > 0.85).sum()) <= 2:
            mask[:, int(cx)] = False

    if eff_w < w:
        full_mask = np.zeros((h, w), dtype=bool)
        full_mask[:, :eff_w] = mask
        return full_mask, eff_w
    return mask, eff_w


def trim_and_collapse_whitespace(
    img: Image.Image,
    min_dead_band: int = 44,
    keep_gap: int = 10,
    pad: int = 8,
    grad_threshold: float = 12.0,
    color_threshold: float = 20.0,
    _precomputed: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[Image.Image, CoordinateMapper]:
    """Prune outer empty margins and collapse large uniform internal dead bands.

    Preserves reading order and visual alignment while removing wasted pixels
    that inflate VLM tile counts. Handles multi-tone web backgrounds, CSS
    hairlines, and browser scrollbars cleanly.
    """
    rgb_img = ensure_rgb(img)
    if _precomputed is not None:
        arr, grad = _precomputed
    else:
        arr = np.asarray(rgb_img)
        grad = gradient_energy(to_gray_array(arr))
    h, w, _ = arr.shape
    bg = estimate_background_rgb(arr)

    informative, eff_w = _compute_realworld_activity_mask(
        arr, grad, grad_threshold=grad_threshold, color_threshold=color_threshold
    )

    row_min_px = max(2, int(eff_w * 0.003))
    col_min_px = max(2, int(h * 0.004))
    row_active = informative.sum(axis=1) >= row_min_px
    col_active = informative.sum(axis=0) >= col_min_px

    # First trim outer bounding box, then collapse internal dead bands
    y_spans_raw = _find_active_spans(row_active, min_dead_band=min_dead_band, pad=pad)
    x_spans_raw = _find_active_spans(col_active, min_dead_band=min_dead_band, pad=pad)

    # Avoid degenerate tiny output if image is nearly blank
    total_y = sum(e - s for s, e in y_spans_raw)
    total_x = sum(e - s for s, e in x_spans_raw)
    if total_y < 16 or total_x < 16:
        mapper = CoordinateMapper(mode="identity", orig_size=(w, h), comp_size=(w, h))
        return rgb_img.copy(), mapper

    bg_tuple = tuple(int(c) for c in np.clip(bg, 0, 255))
    # Subtle seam separator color so VLMs recognize collapsed breaks
    seam_color = tuple(
        max(0, min(255, c + (18 if c < 128 else -18))) for c in bg_tuple
    )

    # Assemble horizontally collapsed slices first, then vertically collapsed slices
    x_maps: List[SpanMap] = []
    x_chunks: List[np.ndarray] = []
    cur_x = 0
    for i, (xs, xe) in enumerate(x_spans_raw):
        if i > 0 and keep_gap > 0:
            gap_arr = np.full((h, keep_gap, 3), bg_tuple, dtype=np.uint8)
            gap_arr[:, keep_gap // 2, :] = seam_color
            x_chunks.append(gap_arr)
            cur_x += keep_gap
        chunk = arr[:, xs:xe, :]
        x_chunks.append(chunk)
        x_maps.append(SpanMap(xs, xe, cur_x, cur_x + (xe - xs)))
        cur_x += xe - xs

    h_collapsed = np.concatenate(x_chunks, axis=1)
    new_w = h_collapsed.shape[1]

    y_maps: List[SpanMap] = []
    y_chunks: List[np.ndarray] = []
    cur_y = 0
    for i, (ys, ye) in enumerate(y_spans_raw):
        if i > 0 and keep_gap > 0:
            gap_arr = np.full((keep_gap, new_w, 3), bg_tuple, dtype=np.uint8)
            gap_arr[keep_gap // 2, :, :] = seam_color
            y_chunks.append(gap_arr)
            cur_y += keep_gap
        chunk = h_collapsed[ys:ye, :, :]
        y_chunks.append(chunk)
        y_maps.append(SpanMap(ys, ye, cur_y, cur_y + (ye - ys)))
        cur_y += ye - ys

    out_arr = np.concatenate(y_chunks, axis=0)
    out_img = Image.fromarray(out_arr, mode="RGB")
    mapper = CoordinateMapper(
        mode="seam_collapse",
        orig_size=(w, h),
        comp_size=out_img.size,
        x_spans=x_maps,
        y_spans=y_maps,
    )
    return out_img, mapper


def _binary_dilate_separable(mask: np.ndarray, rx: int, ry: int) -> np.ndarray:
    """Fast vectorized separable binary dilation on a 2D bool array."""
    out = mask.copy()
    if rx > 0:
        padded = np.pad(out, ((0, 0), (rx, rx)), mode="constant", constant_values=False)
        acc = np.zeros_like(out, dtype=bool)
        for shift in range(2 * rx + 1):
            acc |= padded[:, shift : shift + out.shape[1]]
        out = acc
    if ry > 0:
        padded = np.pad(out, ((ry, ry), (0, 0)), mode="constant", constant_values=False)
        acc = np.zeros_like(out, dtype=bool)
        for shift in range(2 * ry + 1):
            acc |= padded[shift : shift + out.shape[0], :]
        out = acc
    return out


def _connected_components_bboxes(mask: np.ndarray) -> List[BBox]:
    """Fast 4-connected component bounding box extraction on a small 2D bool grid."""
    h, w = mask.shape
    visited = np.zeros((h, w), dtype=bool)
    boxes: List[BBox] = []

    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return boxes

    for idx in range(len(ys)):
        sy = int(ys[idx])
        sx = int(xs[idx])
        if visited[sy, sx]:
            continue
        # Iterative flood fill
        stack = [(sy, sx)]
        visited[sy, sx] = True
        min_x = max_x = sx
        min_y = max_y = sy
        while stack:
            cy, cx = stack.pop()
            if cx < min_x:
                min_x = cx
            if cx > max_x:
                max_x = cx
            if cy < min_y:
                min_y = cy
            if cy > max_y:
                max_y = cy
            if cy > 0 and mask[cy - 1, cx] and not visited[cy - 1, cx]:
                visited[cy - 1, cx] = True
                stack.append((cy - 1, cx))
            if cy + 1 < h and mask[cy + 1, cx] and not visited[cy + 1, cx]:
                visited[cy + 1, cx] = True
                stack.append((cy + 1, cx))
            if cx > 0 and mask[cy, cx - 1] and not visited[cy, cx - 1]:
                visited[cy, cx - 1] = True
                stack.append((cy, cx - 1))
            if cx + 1 < w and mask[cy, cx + 1] and not visited[cy, cx + 1]:
                visited[cy, cx + 1] = True
                stack.append((cy, cx + 1))

        boxes.append(BBox(min_x, min_y, max_x + 1, max_y + 1))

    return boxes


def _classify_region_kind(
    bbox: BBox,
    img_w: int,
    img_h: int,
    edge_density: float,
    color_std: float,
) -> str:
    """Heuristic UI/content semantic classification from CV features."""
    aspect = bbox.width / max(1, bbox.height)
    rel_w = bbox.width / max(1, img_w)
    rel_h = bbox.height / max(1, img_h)

    if bbox.y1 < img_h * 0.14 and rel_w > 0.45 and rel_h < 0.14:
        return "header_or_nav"
    if bbox.height <= 64 and 1.4 <= aspect <= 8.0 and rel_w < 0.35:
        return "button_or_control"
    if color_std > 48.0 and bbox.area > (img_w * img_h * 0.03):
        return "chart_or_media"
    if edge_density > 0.16 and aspect >= 1.2:
        return "text_or_code"
    return "panel_or_card"


def _split_sparse_chrome_bars(
    boxes: List[BBox],
    arr: np.ndarray,
    grad: np.ndarray,
    img_w: int,
    img_h: int,
    min_gap: int = 64,
) -> List[BBox]:
    """Split wide navbars or tall sidebars along empty internal bar background.

    Prevents a 1920px header bar (with logo on left, button on right, and 1100px
    of empty space in between) or a 1080px sidebar (with menu at top and 700px
    of blank space below) from bloating the bounding box and ROI atlas width.
    """
    out: List[BBox] = []
    for b in boxes:
        near_top_or_bottom = b.y1 < img_h * 0.15 or b.y2 > img_h * 0.88
        is_wide_bar = (
            near_top_or_bottom
            and b.width > img_w * 0.65
            and b.height <= max(96, int(img_h * 0.12))
        )
        near_left_or_right = b.x1 < img_w * 0.12 or b.x2 > img_w * 0.88
        is_tall_sidebar = (
            near_left_or_right
            and b.height > img_h * 0.65
            and b.width <= max(320, int(img_w * 0.25))
        )
        if not (is_wide_bar or is_tall_sidebar):
            out.append(b)
            continue

        sub_arr = arr[b.y1 : b.y2, b.x1 : b.x2]
        sub_grad = grad[b.y1 : b.y2, b.x1 : b.x2]
        if sub_arr.size == 0:
            out.append(b)
            continue

        # Local dominant bar background (median color along bar interior)
        local_bg = np.median(sub_arr.reshape(-1, 3), axis=0).astype(np.float32)
        local_dist = np.max(np.abs(sub_arr.astype(np.float32) - local_bg), axis=-1)
        inner_active = (sub_grad > 14.0) | (local_dist > 18.0)

        if is_wide_bar:
            # Mask out full-width hairline borders/dividers spanning >80% of bar width
            row_span_ratio = inner_active.mean(axis=1)
            inner_active[row_span_ratio > 0.80, :] = False
            col_active = inner_active.sum(axis=0) >= 2
            spans = _find_active_spans(col_active, min_dead_band=min_gap, pad=10)
            if len(spans) > 1 or (len(spans) == 1 and (spans[0][1] - spans[0][0]) < b.width * 0.75):
                kept = [
                    BBox(b.x1 + xs, b.y1, b.x1 + xe, b.y2)
                    for xs, xe in spans
                    if (xe - xs) >= 20 and (xe - xs) * b.height >= 300
                ]
                if kept:
                    out.extend(kept)
                    continue

        if is_tall_sidebar:
            # Mask out full-height vertical border lines spanning >80% of sidebar height
            col_span_ratio = inner_active.mean(axis=0)
            inner_active[:, col_span_ratio > 0.80] = False
            row_active = inner_active.sum(axis=1) >= 2
            spans = _find_active_spans(row_active, min_dead_band=min_gap, pad=10)
            if len(spans) > 1 or (len(spans) == 1 and (spans[0][1] - spans[0][0]) < b.height * 0.75):
                kept = [
                    BBox(b.x1, b.y1 + ys, b.x2, b.y1 + ye)
                    for ys, ye in spans
                    if (ye - ys) >= 20 and b.width * (ye - ys) >= 300
                ]
                if kept:
                    out.extend(kept)
                    continue

        out.append(b)
    return out


def _extract_fine_inner_controls(
    boxes: List[BBox],
    arr: np.ndarray,
    grad: np.ndarray,
    img_w: int,
    img_h: int,
) -> List[BBox]:
    """Second-pass detector that finds clickable controls/inputs inside large UI cards."""
    out: List[BBox] = []
    total_area = max(1, img_w * img_h)

    for b in boxes:
        out.append(b)
        # Only subdivide substantial panel/card containers
        if (b.area / total_area) < 0.04 or b.width < 220 or b.height < 140:
            continue

        sub_arr = arr[b.y1 : b.y2, b.x1 : b.x2]
        sub_grad = grad[b.y1 : b.y2, b.x1 : b.x2]
        if sub_arr.size == 0:
            continue

        card_bg = np.median(sub_arr.reshape(-1, 3), axis=0).astype(np.float32)
        local_dist = np.max(np.abs(sub_arr.astype(np.float32) - card_bg), axis=-1)
        inner_mask = (sub_grad > 16.0) | (local_dist > 22.0)

        # Strip card border frame so outer stroke does not merge interior widgets
        border = min(10, max(4, min(b.width, b.height) // 20))
        inner_mask[:border, :] = False
        inner_mask[-border:, :] = False
        inner_mask[:, :border] = False
        inner_mask[:, -border:] = False

        stride = 4
        sh, sw = inner_mask.shape
        gh = math.ceil(sh / stride)
        gw = math.ceil(sw / stride)
        padded = np.pad(
            inner_mask,
            ((0, gh * stride - sh), (0, gw * stride - sw)),
            mode="constant",
            constant_values=False,
        )
        coarse = padded.reshape(gh, stride, gw, stride).any(axis=(1, 3))
        coarse = _binary_dilate_separable(coarse, rx=1, ry=0)
        sub_boxes = _connected_components_bboxes(coarse)

        for sb in sub_boxes:
            child = BBox(
                b.x1 + sb.x1 * stride,
                b.y1 + sb.y1 * stride,
                min(b.x2, b.x1 + sb.x2 * stride),
                min(b.y2, b.y1 + sb.y2 * stride),
            )
            # Keep meaningful interior widgets (buttons, inputs, text headings)
            if child.area >= 480 and child.width >= 36 and child.height >= 16:
                if child.area < b.area * 0.75:
                    out.append(child)

    return out


def detect_ui_regions(
    img: Image.Image,
    min_area: int = 600,
    max_regions: int = 28,
    grid_stride: int = 6,
    merge_gap: int = 10,
    granularity: Literal["coarse", "fine"] = "coarse",
    _precomputed: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> List[Region]:
    """Segment distinct semantic/UI blocks and sort them in natural reading order.

    - ``coarse``: Outer cards, navbars, panels, toasts (best for 2D ROI atlas packing).
    - ``fine``: Also extracts inner buttons, inputs, and controls inside large cards
      (best for Set-of-Mark GUI click grounding).
    """
    rgb_img = ensure_rgb(img)
    if _precomputed is not None:
        arr, grad = _precomputed
    else:
        arr = np.asarray(rgb_img)
        grad = gradient_energy(to_gray_array(arr))
    h, w, _ = arr.shape
    total_area = max(1, w * h)

    active, _ = _compute_realworld_activity_mask(
        arr, grad, grad_threshold=14.0, color_threshold=22.0
    )

    # Downsample to a coarse grid via block-max pooling for fast connected components
    stride = max(2, min(grid_stride, max(2, min(w, h) // 64)))
    gh = math.ceil(h / stride)
    gw = math.ceil(w / stride)
    pad_h = gh * stride - h
    pad_w = gw * stride - w
    padded = np.pad(active, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=False)
    coarse = padded.reshape(gh, stride, gw, stride).any(axis=(1, 3))

    # Light morphological closing horizontally to connect characters into lines/widgets
    # without accidentally fusing vertically separated sections.
    coarse = _binary_dilate_separable(coarse, rx=1, ry=0)
    coarse_boxes = _connected_components_bboxes(coarse)

    # Map back to pixel coordinates
    raw_boxes: List[BBox] = []
    for cb in coarse_boxes:
        bx = BBox(
            max(0, cb.x1 * stride),
            max(0, cb.y1 * stride),
            min(w, cb.x2 * stride),
            min(h, cb.y2 * stride),
        )
        if bx.area >= min_area and bx.width >= 16 and bx.height >= 12:
            raw_boxes.append(bx)

    # Merge overlapping or nearly touching boxes iteratively
    merged = list(raw_boxes)
    changed = True
    while changed and len(merged) > 1:
        changed = False
        next_boxes: List[BBox] = []
        used = [False] * len(merged)
        for i in range(len(merged)):
            if used[i]:
                continue
            cur = merged[i]
            used[i] = True
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                if cur.intersects(merged[j], gap=merge_gap):
                    cur = cur.union(merged[j])
                    used[j] = True
                    changed = True
            next_boxes.append(cur)
        merged = next_boxes

    # Split wide navbars / tall sidebars along empty internal bar background
    merged = _split_sparse_chrome_bars(merged, arr, grad, w, h)

    if granularity == "fine":
        merged = _extract_fine_inner_controls(merged, arr, grad, w, h)

    # Compute CV stats per region and discard overly huge full-canvas boxes if sub-boxes exist
    if len(merged) > 1:
        merged = [b for b in merged if (b.area / total_area) < 0.92] or merged

    # Sort by visual importance if exceeding max_regions, then sort in reading order
    scored: List[Tuple[float, BBox, float, str]] = []
    for b in merged:
        sub_grad = grad[b.y1 : b.y2, b.x1 : b.x2]
        sub_rgb = arr[b.y1 : b.y2, b.x1 : b.x2]
        edge_dens = float((sub_grad > 14.0).mean()) if sub_grad.size else 0.0
        color_std = float(sub_rgb.std()) if sub_rgb.size else 0.0
        kind = _classify_region_kind(b, w, h, edge_dens, color_std)
        score = b.area * (0.4 + edge_dens)
        scored.append((score, b, edge_dens, kind))

    scored.sort(key=lambda item: item[0], reverse=True)
    scored = scored[:max_regions]

    # Natural reading order (top-to-bottom bands of 32px, then left-to-right)
    scored.sort(key=lambda item: (item[1].y1 // 32, item[1].x1))

    regions: List[Region] = []
    for idx, (_, bbox, edge_dens, kind) in enumerate(scored, start=1):
        regions.append(
            Region(
                id=idx,
                orig_bbox=bbox.expand(4, w, h),
                kind_hint=kind,
                edge_density=edge_dens,
                area_ratio=bbox.area / total_area,
            )
        )
    return regions


def fuse_external_regions(
    img: Image.Image,
    external_regions: Sequence[Any],
    cv_regions: Optional[Sequence[Region]] = None,
    iou_dedup: float = 0.55,
    max_regions: int = 36,
) -> List[Region]:
    """Fuse external UI detections (Playwright DOM, Accessibility Tree, YOLO, OmniParser)
    with optional CV-detected regions into a clean reading-order Region list.

    Each item in ``external_regions`` may be either a ``Region`` instance or a dict:
      ``{"bbox": [x1, y1, x2, y2], "kind": "button_or_control", "text": "Submit"}``
    """
    rgb_img = ensure_rgb(img)
    arr = np.asarray(rgb_img)
    h, w, _ = arr.shape
    total_area = max(1, w * h)
    grad = gradient_energy(to_gray_array(arr))

    parsed: List[Region] = []
    for item in external_regions:
        if isinstance(item, Region):
            b = BBox(
                max(0, min(w - 1, item.orig_bbox.x1)),
                max(0, min(h - 1, item.orig_bbox.y1)),
                max(1, min(w, item.orig_bbox.x2)),
                max(1, min(h, item.orig_bbox.y2)),
            )
            if b.width < 4 or b.height < 4:
                continue
            sub_g = grad[b.y1 : b.y2, b.x1 : b.x2]
            ed = item.edge_density or (float((sub_g > 14.0).mean()) if sub_g.size else 0.0)
            parsed.append(
                Region(
                    id=0,
                    orig_bbox=b,
                    kind_hint=item.kind_hint,
                    edge_density=ed,
                    area_ratio=b.area / total_area,
                    text=item.text,
                )
            )
        elif isinstance(item, dict) and ("bbox" in item or "orig_bbox" in item):
            raw_b = item.get("bbox", item.get("orig_bbox"))
            b = BBox(
                max(0, min(w - 1, int(raw_b[0]))),
                max(0, min(h - 1, int(raw_b[1]))),
                max(1, min(w, int(raw_b[2]))),
                max(1, min(h, int(raw_b[3]))),
            )
            if b.width < 4 or b.height < 4:
                continue
            sub_g = grad[b.y1 : b.y2, b.x1 : b.x2]
            ed = float((sub_g > 14.0).mean()) if sub_g.size else 0.0
            parsed.append(
                Region(
                    id=0,
                    orig_bbox=b,
                    kind_hint=str(item.get("kind", item.get("kind_hint", "button_or_control"))),
                    edge_density=ed,
                    area_ratio=b.area / total_area,
                    text=str(item.get("text", "")),
                )
            )

    # Append non-overlapping CV regions so visual-only elements (canvas/charts/images) aren't missed
    if cv_regions:
        for cv_r in cv_regions:
            if any(cv_r.orig_bbox.iou(ext.orig_bbox) >= iou_dedup for ext in parsed):
                continue
            parsed.append(
                Region(
                    id=0,
                    orig_bbox=cv_r.orig_bbox,
                    kind_hint=cv_r.kind_hint,
                    edge_density=cv_r.edge_density,
                    area_ratio=cv_r.area_ratio,
                    text=cv_r.text,
                )
            )

    parsed.sort(key=lambda r: (r.orig_bbox.y1 // 32, r.orig_bbox.x1))
    parsed = parsed[:max_regions]
    for idx, r in enumerate(parsed, start=1):
        r.id = idx
    return parsed


def _draw_badge(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    label: str,
    bg_color: Tuple[int, int, int] = (239, 68, 68),
    text_color: Tuple[int, int, int] = (255, 255, 255),
) -> None:
    """Draw a compact high-contrast Set-of-Mark ID badge."""
    font = ImageFont.load_default()
    bbox = draw.textbbox((0, 0), label, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    pad_x, pad_y = 4, 2
    rect = [x, y, x + tw + 2 * pad_x, y + th + 2 * pad_y]
    draw.rectangle(rect, fill=bg_color, outline=(255, 255, 255), width=1)
    draw.text((x + pad_x, y + pad_y - 1), label, fill=text_color, font=font)


_KIND_COLORS: Dict[str, Tuple[int, int, int]] = {
    "header_or_nav": (59, 130, 246),      # blue
    "button_or_control": (239, 68, 68),   # red
    "text_or_code": (16, 185, 129),       # emerald
    "chart_or_media": (168, 85, 247),     # purple
    "panel_or_card": (245, 158, 11),      # amber
}


def render_som_overlay(
    img: Image.Image,
    regions: Sequence[Region],
    mapper: Optional[CoordinateMapper] = None,
    use_packed: bool = False,
) -> Image.Image:
    """Draw crisp Set-of-Mark bounding boxes and numbered ID tags onto an image."""
    out = ensure_rgb(img).copy()
    draw = ImageDraw.Draw(out)
    w, h = out.size

    for region in regions:
        if use_packed and region.packed_bbox is not None:
            bx = region.packed_bbox
            if mapper is not None:
                bx = BBox(
                    int(round(bx.x1 * mapper.scale_x)),
                    int(round(bx.y1 * mapper.scale_y)),
                    int(round(bx.x2 * mapper.scale_x)),
                    int(round(bx.y2 * mapper.scale_y)),
                )
        elif mapper is not None:
            p1 = mapper.to_compressed(region.orig_bbox.x1, region.orig_bbox.y1)
            p2 = mapper.to_compressed(
                max(region.orig_bbox.x1, region.orig_bbox.x2 - 1),
                max(region.orig_bbox.y1, region.orig_bbox.y2 - 1),
            )
            if p1 is None or p2 is None:
                continue
            bx = BBox(p1[0], p1[1], max(p1[0] + 1, p2[0]), max(p1[1] + 1, p2[1]))
        else:
            bx = region.orig_bbox

        color = _KIND_COLORS.get(region.kind_hint, (239, 68, 68))
        draw.rectangle([bx.x1, bx.y1, min(w - 1, bx.x2), min(h - 1, bx.y2)], outline=color, width=2)
        tag_x = max(0, min(w - 28, bx.x1))
        tag_y = max(0, min(h - 18, bx.y1))
        _draw_badge(draw, tag_x, tag_y, f"#{region.id}", bg_color=color)

    return out


def _salience_tile_scale(region: Region, query_score: Optional[float] = None) -> float:
    """Compute per-tile scale factor for mixed-resolution salience atlas packing.

    Preserves 1.0x sharpness on query-relevant regions, text, code, buttons,
    and small widgets while gently downscaling large off-task or low-edge panels.
    """
    area = region.orig_bbox.area
    if query_score is not None:
        if query_score >= 0.55:
            return 1.0
        if area > 120_000 and query_score < 0.35:
            return 0.58
        if area > 50_000 and query_score < 0.45:
            return 0.72

    if region.kind_hint in ("button_or_control", "header_or_nav", "text_or_code"):
        return 1.0
    if area < 90_000 or region.edge_density >= 0.11:
        return 1.0
    if region.edge_density < 0.04 and area > 220_000:
        return 0.65
    if region.edge_density < 0.08 and area > 140_000:
        return 0.78
    return 0.88


def pack_regions_atlas(
    img: Image.Image,
    regions: Sequence[Region],
    max_width: Optional[int] = None,
    pad: int = 8,
    draw_badges: bool = True,
    bg_color: Tuple[int, int, int] = (20, 22, 28),
    salience_scaling: bool = False,
    query_scores: Optional[Dict[int, float]] = None,
) -> Tuple[Image.Image, CoordinateMapper, List[Region]]:
    """Pack high-entropy ROI crops into a dense 2D sprite atlas via Shelf Bin Packing.

    When ``salience_scaling=True`` or ``query_scores`` is supplied, uses
    Mixed-Resolution Salience Packing: high-detail or query-matched tiles stay
    at 1.0x while large low-priority panels downscale gently before packing —
    preserving exact coordinate mapping.
    """
    rgb_img = ensure_rgb(img)
    orig_w, orig_h = rgb_img.size

    if not regions:
        mapper = CoordinateMapper(mode="identity", orig_size=(orig_w, orig_h), comp_size=(orig_w, orig_h))
        return rgb_img.copy(), mapper, []

    use_mixed = salience_scaling or (query_scores is not None)
    tile_specs: List[Tuple[Region, int, int]] = []
    for r in regions:
        q_score = query_scores.get(r.id) if query_scores is not None else None
        s = _salience_tile_scale(r, query_score=q_score) if use_mixed else 1.0
        tw = max(16, int(round(r.orig_bbox.width * s)))
        th = max(16, int(round(r.orig_bbox.height * s)))
        tile_specs.append((r, tw, th))

    # Determine an efficient target atlas width close to square aspect ratio
    total_roi_area = sum((tw + pad) * (th + pad) for _, tw, th in tile_specs)
    widest_roi = max(tw for _, tw, _ in tile_specs) + 2 * pad
    if max_width is None:
        ideal = int(math.sqrt(total_roi_area) * 1.15)
        max_width = max(widest_roi, min(orig_w, max(512, ideal)))
    else:
        max_width = max(max_width, widest_roi)

    # Sort descending by height for tight shelf packing
    ordered = sorted(tile_specs, key=lambda item: (item[2], item[1]), reverse=True)

    placements: List[Tuple[Region, BBox, int, int]] = []
    cur_x = pad
    cur_y = pad
    shelf_h = 0
    used_w = pad

    for r, rw, rh in ordered:
        if cur_x + rw + pad > max_width and cur_x > pad:
            cur_y += shelf_h + pad
            cur_x = pad
            shelf_h = 0
        packed = BBox(cur_x, cur_y, cur_x + rw, cur_y + rh)
        placements.append((r, packed, rw, rh))
        cur_x += rw + pad
        used_w = max(used_w, cur_x)
        shelf_h = max(shelf_h, rh)

    atlas_w = max(1, used_w)
    atlas_h = max(1, cur_y + shelf_h + pad)
    atlas = Image.new("RGB", (atlas_w, atlas_h), bg_color)
    draw = ImageDraw.Draw(atlas)

    updated_regions: List[Region] = []
    atlas_entries: List[Dict[str, Any]] = []

    for r, pb, rw, rh in placements:
        crop = rgb_img.crop((r.orig_bbox.x1, r.orig_bbox.y1, r.orig_bbox.x2, r.orig_bbox.y2))
        if crop.size != (rw, rh):
            crop = crop.resize((rw, rh), Image.Resampling.LANCZOS)
        atlas.paste(crop, (pb.x1, pb.y1))
        color = _KIND_COLORS.get(r.kind_hint, (59, 130, 246))
        draw.rectangle([pb.x1 - 1, pb.y1 - 1, pb.x2, pb.y2], outline=color, width=1)
        if draw_badges:
            _draw_badge(draw, pb.x1, pb.y1, f"#{r.id}", bg_color=color)

        updated = Region(
            id=r.id,
            orig_bbox=r.orig_bbox,
            packed_bbox=pb,
            kind_hint=r.kind_hint,
            edge_density=r.edge_density,
            area_ratio=r.area_ratio,
            text=r.text,
        )
        updated_regions.append(updated)
        atlas_entries.append(
            {
                "id": r.id,
                "orig_bbox": r.orig_bbox.to_list(),
                "packed_bbox": pb.to_list(),
            }
        )

    # Restore reading-order ID sorting on returned region list
    updated_regions.sort(key=lambda r: r.id)
    mapper = CoordinateMapper(
        mode="atlas",
        orig_size=(orig_w, orig_h),
        comp_size=(atlas_w, atlas_h),
        atlas_entries=atlas_entries,
    )
    return atlas, mapper, updated_regions


def compute_visual_diff(
    prev_img: Image.Image,
    curr_img: Image.Image,
    pixel_threshold: int = 20,
    min_area: int = 256,
    pad: int = 12,
    grid_stride: int = 6,
) -> Tuple[List[Region], float]:
    """Detect changed visual regions between consecutive screenshots.

    Returns (changed_regions, changed_area_ratio).
    """
    p_rgb = ensure_rgb(prev_img)
    c_rgb = ensure_rgb(curr_img)
    if p_rgb.size != c_rgb.size:
        p_rgb = p_rgb.resize(c_rgb.size, Image.Resampling.BILINEAR)

    p_arr = np.asarray(p_rgb, dtype=np.int16)
    c_arr = np.asarray(c_rgb, dtype=np.int16)
    h, w, _ = c_arr.shape

    diff_mag = np.max(np.abs(c_arr - p_arr), axis=-1)
    diff_mask = diff_mag > pixel_threshold
    changed_ratio = float(diff_mask.mean())

    if changed_ratio < 1e-5:
        return [], 0.0

    stride = max(2, min(grid_stride, max(2, min(w, h) // 64)))
    gh = math.ceil(h / stride)
    gw = math.ceil(w / stride)
    padded = np.pad(
        diff_mask,
        ((0, gh * stride - h), (0, gw * stride - w)),
        mode="constant",
        constant_values=False,
    )
    coarse = padded.reshape(gh, stride, gw, stride).any(axis=(1, 3))
    coarse = _binary_dilate_separable(coarse, rx=1, ry=1)
    coarse_boxes = _connected_components_bboxes(coarse)

    min_changed_pixels = max(36, min_area // 8)
    boxes: List[BBox] = []
    for cb in coarse_boxes:
        raw_bx = BBox(
            max(0, cb.x1 * stride),
            max(0, cb.y1 * stride),
            min(w, cb.x2 * stride),
            min(h, cb.y2 * stride),
        )
        # Filter out tiny cursor blinks / compression jitter using actual changed pixel count
        if int(diff_mask[raw_bx.y1 : raw_bx.y2, raw_bx.x1 : raw_bx.x2].sum()) < min_changed_pixels:
            continue
        bx = raw_bx.expand(pad, w, h)
        if bx.area >= min_area:
            boxes.append(bx)

    # Merge overlapping diff boxes
    merged = list(boxes)
    changed = True
    while changed and len(merged) > 1:
        changed = False
        next_boxes: List[BBox] = []
        used = [False] * len(merged)
        for i in range(len(merged)):
            if used[i]:
                continue
            cur = merged[i]
            used[i] = True
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                if cur.intersects(merged[j], gap=8):
                    cur = cur.union(merged[j])
                    used[j] = True
                    changed = True
            next_boxes.append(cur)
        merged = next_boxes

    merged.sort(key=lambda b: (b.y1 // 32, b.x1))
    total_area = max(1, w * h)
    c_gray = to_gray_array(np.asarray(c_rgb))
    c_grad = gradient_energy(c_gray)

    regions: List[Region] = []
    for idx, b in enumerate(merged, start=1):
        sub_g = c_grad[b.y1 : b.y2, b.x1 : b.x2]
        ed = float((sub_g > 14.0).mean()) if sub_g.size else 0.0
        regions.append(
            Region(
                id=idx,
                orig_bbox=b,
                kind_hint="changed_region",
                edge_density=ed,
                area_ratio=b.area / total_area,
            )
        )
    return regions, changed_ratio


def dhash(img: Image.Image, hash_size: int = 8) -> int:
    """Compute 64-bit perceptual difference hash for fast duplicate frame detection."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = diff.flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    return value


def hamming_distance(h1: int, h2: int) -> int:
    """Return Hamming distance between two integer perceptual hashes."""
    return (h1 ^ h2).bit_count()


def snap_to_provider_tile_boundary(
    img: Image.Image,
    mapper: CoordinateMapper,
    provider: ProviderName = "openai",
    max_shrink_pct: float = 0.14,
) -> Tuple[Image.Image, CoordinateMapper]:
    """Snap dimensions cleanly below a VLM tile boundary when just slightly over.

    For tile-billed VLMs (OpenAI 512px tiles, Gemini 768px/384px tiles), a tiny
    <=14% aspect-preserving downscale across a tile boundary drops an entire
    row or column of paid tiles with minimal perceptual impact.
    """
    rgb_img = ensure_rgb(img)
    w, h = rgb_img.size
    if provider == "openai":
        tile = 512
    elif provider == "gemini":
        tile = 768 if max(w, h) > 440 else 384
    else:
        return rgb_img, mapper

    cur_tok = estimate_tokens(w, h, provider=provider).tokens
    candidates: List[float] = []

    for dim in (w, h):
        if dim > tile:
            lower_mult = (dim // tile) * tile
            if lower_mult >= tile:
                s = lower_mult / dim
                if 1.0 - s <= max_shrink_pct:
                    candidates.append(s)

    best_scale = 1.0
    best_tok = cur_tok
    for s in sorted(candidates, reverse=True):
        nw = max(32, int(math.floor(w * s)))
        nh = max(32, int(math.floor(h * s)))
        tok = estimate_tokens(nw, nh, provider=provider).tokens
        if tok < best_tok:
            best_tok = tok
            best_scale = s

    if best_scale >= 0.999:
        return rgb_img, mapper

    new_w = max(32, int(math.floor(w * best_scale)))
    new_h = max(32, int(math.floor(h * best_scale)))
    resized = rgb_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    return resized, mapper.with_scale((new_w, new_h))


def adaptive_scale_to_budget(
    img: Image.Image,
    mapper: CoordinateMapper,
    target_tokens: Optional[int] = None,
    provider: ProviderName = "claude",
    max_edge: Optional[int] = None,
    min_scale: float = 0.35,
) -> Tuple[Image.Image, CoordinateMapper]:
    """Scale an image cleanly to respect token budget or max_edge while protecting legibility."""
    rgb_img = ensure_rgb(img)
    w, h = rgb_img.size

    # Measure edge density to protect fine text from over-downscaling
    gray = to_gray_array(np.asarray(rgb_img))
    edge_density = float((gradient_energy(gray) > 16.0).mean())
    effective_min_scale = max(min_scale, 0.55 if edge_density > 0.14 else min_scale)

    scale = 1.0
    if max_edge is not None and max(w, h) > max_edge:
        scale = min(scale, max_edge / max(w, h))

    if target_tokens is not None and target_tokens > 0:
        cur_tokens = estimate_tokens(int(w * scale), int(h * scale), provider=provider).tokens
        if cur_tokens > target_tokens:
            # Binary search for highest scale within target_tokens
            lo, hi = effective_min_scale, scale
            best = lo
            for _ in range(12):
                mid = (lo + hi) / 2.0
                mw = max(32, int(round(w * mid)))
                mh = max(32, int(round(h * mid)))
                tok = estimate_tokens(mw, mh, provider=provider).tokens
                if tok <= target_tokens:
                    best = mid
                    lo = mid
                else:
                    hi = mid
            scale = best

    scale = max(effective_min_scale, min(1.0, scale))
    if scale >= 0.99:
        return rgb_img, mapper

    new_w = max(32, int(round(w * scale)))
    new_h = max(32, int(round(h * scale)))
    resized = rgb_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    return resized, mapper.with_scale((new_w, new_h))
