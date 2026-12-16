"""vispack — Visual Context Compressor & MCP Server for Multimodal and GUI Agents."""

from vispack.cv_engine import BBox, CoordinateMapper, Region, fuse_external_regions
from vispack.pipeline import (
    CompressionResult,
    SequenceItem,
    SequenceResult,
    compress_diff,
    compress_image,
    compress_pdf,
    compress_recording,
    compress_sequence,
    compress_video,
    inspect_region_crop,
)
from vispack.quality import QualityReport, evaluate_visual_quality
from vispack.salience import score_regions_for_query
from vispack.tokens import compute_savings, estimate_all_providers, estimate_tokens

__version__ = "0.5.0"

__all__ = [
    "__version__",
    "BBox",
    "CoordinateMapper",
    "Region",
    "QualityReport",
    "CompressionResult",
    "SequenceItem",
    "SequenceResult",
    "fuse_external_regions",
    "compress_image",
    "compress_diff",
    "compress_sequence",
    "compress_recording",
    "compress_video",
    "compress_pdf",
    "inspect_region_crop",
    "evaluate_visual_quality",
    "score_regions_for_query",
    "estimate_tokens",
    "estimate_all_providers",
    "compute_savings",
]
