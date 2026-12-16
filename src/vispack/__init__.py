"""vispack — Visual Context Compressor & MCP Server for Multimodal and GUI Agents."""

from vispack.cv_engine import BBox, CoordinateMapper, Region
from vispack.pipeline import (
    CompressionResult,
    SequenceItem,
    SequenceResult,
    compress_diff,
    compress_image,
    compress_sequence,
    inspect_region_crop,
)
from vispack.tokens import compute_savings, estimate_all_providers, estimate_tokens

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BBox",
    "CoordinateMapper",
    "Region",
    "CompressionResult",
    "SequenceItem",
    "SequenceResult",
    "compress_image",
    "compress_diff",
    "compress_sequence",
    "inspect_region_crop",
    "estimate_tokens",
    "estimate_all_providers",
    "compute_savings",
]
