"""MCP Server for vispack — brings visual context compression to any MCP-compatible AI agent.

Compatible with both ``mcp >= 2.0`` (``MCPServer``) and ``mcp 1.x`` (``FastMCP``).
Exposes a progressive "Glance -> Zoom -> Act" visual workflow:
  1. compress_visual_context: compress screenshot/image + emit Set-of-Mark layout manifest
  2. diff_screenshots: return only changed visual regions between two steps
  3. compress_recording_tool: deduplicate & delta-compress an animated GIF/WebP recording
  4. inspect_region: progressive full-resolution zoom into any region #id
  5. map_coordinates: translate (x, y) from compressed image back to original screen pixels
  6. estimate_vision_tokens: inspect token costs across Claude / OpenAI / Gemini / Qwen
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from vispack.cv_engine import CoordinateMapper
from vispack.pipeline import (
    CompressionMode,
    GranularityMode,
    compress_diff,
    compress_image,
    compress_recording,
    image_to_base64,
    inspect_region_crop,
    load_image,
)
from vispack.tokens import ProviderName, estimate_all_providers

_SESSION_CACHE: Dict[str, Dict[str, Any]] = {}
_MAX_CACHE_ENTRIES = 64


def _store_session(source_path: str, manifest: Dict[str, Any]) -> str:
    if len(_SESSION_CACHE) >= _MAX_CACHE_ENTRIES:
        oldest_key = next(iter(_SESSION_CACHE))
        _SESSION_CACHE.pop(oldest_key, None)
    handle_id = uuid.uuid4().hex[:10]
    _SESSION_CACHE[handle_id] = {
        "source_path": str(Path(source_path).resolve()),
        "manifest": manifest,
    }
    return handle_id


def create_server():
    """Construct and configure the vispack MCP server instance."""
    try:
        from mcp.server.mcpserver import MCPServer  # mcp >= 2.0
    except ImportError:
        try:
            from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore[no-redef]
        except ImportError as exc:
            raise RuntimeError(
                "The 'mcp' package is required to run the vispack MCP server. "
                "Install it with: pip install 'vispack[mcp]'"
            ) from exc

    from mcp import types

    server = MCPServer("vispack")

    @server.tool()
    def compress_visual_context(
        image_path: str,
        mode: CompressionMode = "auto",
        provider: ProviderName = "claude",
        target_tokens: Optional[int] = None,
        som: bool = True,
        granularity: GranularityMode = "coarse",
        salience_scaling: bool = False,
        enable_ocr: bool = False,
        save_output_path: Optional[str] = None,
    ) -> List[Any]:
        """Compress a screenshot/image to cut vision tokens while preserving UI grounding.

        Returns the compressed PNG image plus a compact Set-of-Mark layout manifest,
        fidelity metrics, exact token savings, and a ``handle_id`` for follow-up
        ``inspect_region`` or ``map_coordinates`` calls.
        """
        result = compress_image(
            image_path,
            mode=mode,
            provider=provider,
            target_tokens=target_tokens,
            som=som,
            granularity=granularity,
            salience_scaling=salience_scaling,
            enable_ocr=enable_ocr,
        )
        if save_output_path:
            out = Path(save_output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            result.image.save(out, format="PNG", optimize=True)

        manifest = result.to_manifest()
        handle_id = _store_session(image_path, manifest)

        summary = {
            "handle_id": handle_id,
            "mode": result.mode,
            "original_size": list(result.original_size),
            "compressed_size": list(result.compressed_size),
            "pixel_reduction_pct": manifest["pixel_reduction_pct"],
            "token_savings": result.token_savings,
            "quality": manifest.get("quality"),
            "region_count": len(result.regions),
            "compact_layout": result.compact_layout,
            "tip": "Call inspect_region(handle_id, region_id) for full-res zoom, or map_coordinates(handle_id, x, y) for exact screen clicks.",
        }

        return [
            types.ImageContent(
                type="image",
                data=image_to_base64(result.image, fmt="png"),
                mimeType="image/png",
            ),
            types.TextContent(
                type="text",
                text=json.dumps(summary, indent=2, ensure_ascii=False),
            ),
        ]

    @server.tool()
    def diff_screenshots(
        prev_image_path: str,
        curr_image_path: str,
        provider: ProviderName = "claude",
        enable_ocr: bool = False,
    ) -> List[Any]:
        """Compare two consecutive screenshots and return only the changed visual regions."""
        result = compress_diff(
            prev_image_path,
            curr_image_path,
            provider=provider,
            enable_ocr=enable_ocr,
        )
        manifest = result.to_manifest()
        handle_id = _store_session(curr_image_path, manifest)

        summary = {
            "handle_id": handle_id,
            "mode": result.mode,
            "changed_pixel_ratio": round(result.changed_ratio or 0.0, 4),
            "original_size": list(result.original_size),
            "compressed_size": list(result.compressed_size),
            "token_savings": result.token_savings,
            "compact_layout": result.compact_layout,
        }
        return [
            types.ImageContent(
                type="image",
                data=image_to_base64(result.image, fmt="png"),
                mimeType="image/png",
            ),
            types.TextContent(
                type="text",
                text=json.dumps(summary, indent=2, ensure_ascii=False),
            ),
        ]

    @server.tool()
    def compress_recording_file(
        recording_path: str,
        provider: ProviderName = "claude",
        max_frames: int = 20,
        sample_stride: int = 1,
    ) -> List[Any]:
        """Deduplicate and delta-compress an animated GIF or WebP screen recording."""
        seq = compress_recording(
            recording_path,
            provider=provider,
            max_frames=max_frames,
            sample_stride=sample_stride,
        )
        blocks: List[Any] = []
        frame_summaries = []
        for item in seq.items[:8]:
            blocks.append(
                types.ImageContent(
                    type="image",
                    data=image_to_base64(item.result.image, fmt="png"),
                    mimeType="image/png",
                )
            )
            frame_summaries.append(
                {
                    "frame_index": item.index,
                    "kind": item.kind,
                    "mode": item.result.mode,
                    "compressed_size": list(item.result.compressed_size),
                    "layout": item.result.compact_layout,
                }
            )
        blocks.append(
            types.TextContent(
                type="text",
                text=json.dumps(
                    {
                        "total_frames": seq.total_frames,
                        "kept_frames": seq.kept_frames,
                        "dropped_duplicates": seq.dropped_duplicates,
                        "total_original_tokens": seq.total_original_tokens,
                        "total_compressed_tokens": seq.total_compressed_tokens,
                        "reduction_pct": seq.reduction_pct,
                        "returned_frames": frame_summaries,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
            )
        )
        return blocks

    @server.tool()
    def inspect_region(
        handle_id: str,
        region_id: int,
        pad: int = 8,
    ) -> List[Any]:
        """Progressive zoom: crop a specific region #id from the original high-res image."""
        entry = _SESSION_CACHE.get(handle_id)
        if entry is None:
            return [
                types.TextContent(
                    type="text",
                    text=json.dumps({"error": f"Unknown handle_id: {handle_id}"}),
                )
            ]

        crop = inspect_region_crop(entry["source_path"], entry["manifest"], region_id, pad=pad)
        reg_info = next(
            (r for r in entry["manifest"]["regions"] if int(r["id"]) == int(region_id)),
            {},
        )
        return [
            types.ImageContent(
                type="image",
                data=image_to_base64(crop, fmt="png"),
                mimeType="image/png",
            ),
            types.TextContent(
                type="text",
                text=json.dumps(
                    {
                        "handle_id": handle_id,
                        "region_id": region_id,
                        "crop_size": list(crop.size),
                        "region": reg_info,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
            ),
        ]

    @server.tool()
    def map_coordinates(handle_id: str, x: float, y: float) -> str:
        """Map an (x, y) point on a compressed image back to exact original screen pixels."""
        entry = _SESSION_CACHE.get(handle_id)
        if entry is None:
            return json.dumps({"error": f"Unknown handle_id: {handle_id}"})
        mapper = CoordinateMapper.from_dict(entry["manifest"]["coordinate_mapper"])
        mapped = mapper.to_original(x, y)
        return json.dumps(
            {
                "handle_id": handle_id,
                "compressed_xy": [x, y],
                "original_xy": list(mapped) if mapped is not None else None,
            },
            indent=2,
        )

    @server.tool()
    def estimate_vision_tokens(image_path: str) -> str:
        """Estimate vision token cost for an image across Claude, OpenAI, Gemini, and Qwen."""
        img = load_image(image_path)
        return json.dumps(
            {
                "image_path": image_path,
                "size": list(img.size),
                "tokens": estimate_all_providers(*img.size),
            },
            indent=2,
        )

    return server


def main() -> None:
    """Start the vispack MCP server over stdio."""
    server = create_server()
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
