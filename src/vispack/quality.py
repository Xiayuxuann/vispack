"""Quantitative visual quality & legibility verification metrics.

Measures how well compressed images preserve fine edges, text sharpness, and
structural similarity relative to the original high-resolution screenshot.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Sequence

import numpy as np
from PIL import Image

from vispack.cv_engine import CoordinateMapper, Region, ensure_rgb, gradient_energy, to_gray_array


@dataclass(frozen=True)
class QualityReport:
    """Visual fidelity metrics comparing compressed output to original regions."""

    edge_preservation_ratio: float
    ssim_score: float
    psnr_db: float
    text_legibility_grade: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "edge_preservation_ratio": round(self.edge_preservation_ratio, 4),
            "ssim_score": round(self.ssim_score, 4),
            "psnr_db": round(self.psnr_db, 2),
            "text_legibility_grade": self.text_legibility_grade,
        }


def _ssim_pair(a: np.ndarray, b: np.ndarray) -> float:
    """Fast global-window SSIM approximation between two float32 [0..255] grayscale arrays."""
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu_a = float(a.mean())
    mu_b = float(b.mean())
    var_a = float(((a - mu_a) ** 2).mean())
    var_b = float(((b - mu_b) ** 2).mean())
    cov_ab = float(((a - mu_a) * (b - mu_b)).mean())
    num = (2.0 * mu_a * mu_b + c1) * (2.0 * cov_ab + c2)
    den = (mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2)
    return max(0.0, min(1.0, num / den)) if den > 0 else 1.0


def _psnr_pair(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    if mse <= 1e-6:
        return 60.0
    return min(60.0, 20.0 * math.log10(255.0 / math.sqrt(mse)))


def _grade_legibility(edge_ratio: float, ssim: float) -> str:
    if edge_ratio >= 0.90 and ssim >= 0.92:
        return "A+ (lossless / razor-sharp)"
    if edge_ratio >= 0.78 and ssim >= 0.85:
        return "A (high legibility)"
    if edge_ratio >= 0.62 and ssim >= 0.75:
        return "B (good legibility)"
    return "C (aggressive compression)"


def evaluate_visual_quality(
    orig_img: Image.Image,
    comp_img: Image.Image,
    regions: Sequence[Region],
    mapper: CoordinateMapper,
) -> QualityReport:
    """Evaluate how faithfully detected ROIs survive compression.

    For atlas/trimmed outputs, compares each original ROI crop against its
    mapped crop in the compressed image (resized back to original ROI size when
    downscaled) so layout rearrangement is not falsely penalized.
    """
    orig_rgb = ensure_rgb(orig_img)
    comp_rgb = ensure_rgb(comp_img)
    cw, ch = comp_rgb.size

    ssims = []
    psnrs = []
    edge_ratios = []

    if regions and mapper.mode == "atlas":
        for r in regions:
            if r.packed_bbox is None:
                continue
            ob = r.orig_bbox
            pb = r.packed_bbox
            px1 = max(0, min(cw - 1, int(round(pb.x1 * mapper.scale_x))))
            py1 = max(0, min(ch - 1, int(round(pb.y1 * mapper.scale_y))))
            px2 = max(px1 + 1, min(cw, int(round(pb.x2 * mapper.scale_x))))
            py2 = max(py1 + 1, min(ch, int(round(pb.y2 * mapper.scale_y))))

            o_crop = orig_rgb.crop((ob.x1, ob.y1, ob.x2, ob.y2))
            c_crop = comp_rgb.crop((px1, py1, px2, py2))
            if o_crop.size[0] < 4 or o_crop.size[1] < 4 or c_crop.size[0] < 4 or c_crop.size[1] < 4:
                continue
            # Exclude top-left badge corner (28x18) so SoM badges don't distort pixel fidelity
            c_res = c_crop.resize(o_crop.size, Image.Resampling.LANCZOS) if c_crop.size != o_crop.size else c_crop
            og = to_gray_array(np.asarray(o_crop))
            cg = to_gray_array(np.asarray(c_res))

            # Mask out badge area (top-left 36x22) if crop is larger than badge
            if og.shape[0] > 28 and og.shape[1] > 44:
                og_eval = og[22:, :]
                cg_eval = cg[22:, :]
            else:
                og_eval, cg_eval = og, cg

            ssims.append(_ssim_pair(og_eval, cg_eval))
            psnrs.append(_psnr_pair(og_eval, cg_eval))
            o_edge = float(gradient_energy(og_eval).mean())
            c_edge = float(gradient_energy(cg_eval).mean())
            edge_ratios.append(min(1.0, c_edge / o_edge) if o_edge > 0.5 else 1.0)

    if not ssims:
        # Compare seam_collapse outputs strictly on aligned uncollapsed 2D spans
        # so collapsed whitespace seams never falsely penalize lossless crops.
        if mapper.mode == "seam_collapse" and mapper.x_spans and mapper.y_spans:
            for xs in mapper.x_spans:
                for ys in mapper.y_spans:
                    ow = xs.orig_end - xs.orig_start
                    oh = ys.orig_end - ys.orig_start
                    if ow < 12 or oh < 12:
                        continue
                    cx1 = max(0, min(cw - 1, int(round(xs.comp_start * mapper.scale_x))))
                    cy1 = max(0, min(ch - 1, int(round(ys.comp_start * mapper.scale_y))))
                    cx2 = max(cx1 + 1, min(cw, int(round(xs.comp_end * mapper.scale_x))))
                    cy2 = max(cy1 + 1, min(ch, int(round(ys.comp_end * mapper.scale_y))))

                    o_crop = orig_rgb.crop((xs.orig_start, ys.orig_start, xs.orig_end, ys.orig_end))
                    c_crop = comp_rgb.crop((cx1, cy1, cx2, cy2))
                    if o_crop.size[0] < 8 or o_crop.size[1] < 8 or c_crop.size[0] < 8 or c_crop.size[1] < 8:
                        continue
                    c_res = c_crop.resize(o_crop.size, Image.Resampling.LANCZOS) if c_crop.size != o_crop.size else c_crop
                    og = to_gray_array(np.asarray(o_crop))
                    cg = to_gray_array(np.asarray(c_res))
                    ssims.append(_ssim_pair(og, cg))
                    psnrs.append(_psnr_pair(og, cg))
                    o_edge = float(gradient_energy(og).mean())
                    c_edge = float(gradient_energy(cg).mean())
                    edge_ratios.append(min(1.0, c_edge / o_edge) if o_edge > 0.5 else 1.0)

    if not ssims:
        c_res = comp_rgb.resize(orig_rgb.size, Image.Resampling.LANCZOS) if comp_rgb.size != orig_rgb.size else comp_rgb
        og = to_gray_array(np.asarray(orig_rgb))
        cg = to_gray_array(np.asarray(c_res))
        ssims.append(_ssim_pair(og, cg))
        psnrs.append(_psnr_pair(og, cg))
        o_edge = float(gradient_energy(og).mean())
        c_edge = float(gradient_energy(cg).mean())
        edge_ratios.append(min(1.0, c_edge / o_edge) if o_edge > 0.5 else 1.0)

    mean_ssim = float(np.mean(ssims))
    mean_psnr = float(np.mean(psnrs))
    mean_edge = float(np.mean(edge_ratios))
    return QualityReport(
        edge_preservation_ratio=mean_edge,
        ssim_score=mean_ssim,
        psnr_db=mean_psnr,
        text_legibility_grade=_grade_legibility(mean_edge, mean_ssim),
    )
