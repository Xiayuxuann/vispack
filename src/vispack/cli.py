"""Command-line interface for vispack."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Optional

from vispack import __version__
from vispack.media import encode_image_bytes
from vispack.pipeline import (
    compress_diff,
    compress_image,
    compress_pdf,
    compress_recording,
    compress_sequence,
    compress_video,
    inspect_region_crop,
    load_image,
)
from vispack.tokens import estimate_all_providers


def _cmd_compress(args: argparse.Namespace) -> int:
    result = compress_image(
        args.input,
        mode=args.mode,
        provider=args.provider,
        target_tokens=args.target_tokens,
        max_edge=args.max_edge,
        som=args.som,
        enable_ocr=args.ocr,
        max_regions=args.max_regions,
        granularity=args.granularity,
        salience_scaling=args.salience,
        query=args.query,
        tile_align=args.tile_align,
        compute_bytes=True,
        output_format=args.format,
    )

    ext = "jpg" if args.format == "jpeg" else args.format
    out_path = Path(args.output) if args.output else Path(args.input).with_name(
        f"{Path(args.input).stem}.vispack.{ext}"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_bytes, _ = encode_image_bytes(result.image, fmt=args.format)
    out_path.write_bytes(raw_bytes)

    manifest = result.to_manifest()
    if args.manifest:
        mpath = Path(args.manifest)
        mpath.parent.mkdir(parents=True, exist_ok=True)
        mpath.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.html:
        hpath = Path(args.html)
        hpath.parent.mkdir(parents=True, exist_ok=True)
        hpath.write_text(result.to_html_report(args.input), encoding="utf-8")

    p_stats = result.token_savings[args.provider]
    if args.json:
        print(json.dumps({"output": str(out_path), "manifest": manifest}, indent=2, ensure_ascii=False))
    else:
        print(f"Saved compressed image -> {out_path}")
        print(
            f"Mode: {result.mode} | Size: {result.original_size[0]}x{result.original_size[1]} "
            f"-> {result.compressed_size[0]}x{result.compressed_size[1]} "
            f"(pixel reduction: {manifest['pixel_reduction_pct']}%)"
        )
        print(
            f"Tokens ({args.provider}): {p_stats['original_tokens']} -> {p_stats['compressed_tokens']} "
            f"(-{p_stats['reduction_pct']}%, saved {p_stats['saved_tokens']} tokens | "
            f"~${p_stats['saved_usd_per_1k_steps']:.2f} saved / 1k steps)"
        )
        if result.quality is not None:
            print(
                f"Quality: SSIM={result.quality.ssim_score:.3f} | "
                f"Edge preservation={result.quality.edge_preservation_ratio * 100:.1f}% | "
                f"{result.quality.text_legibility_grade}"
            )
        if result.byte_stats is not None:
            print(
                f"Payload ({result.byte_stats['format']}): {result.byte_stats['original_bytes']:,} B -> "
                f"{result.byte_stats['compressed_bytes']:,} B (-{result.byte_stats['byte_reduction_pct']}%)"
            )
        if args.html:
            print(f"Interactive HTML report -> {args.html}")
        if args.print_layout:
            print("\n" + result.compact_layout)
    return 0


def _cmd_diff(args: argparse.Namespace) -> int:
    result = compress_diff(
        args.prev,
        args.curr,
        provider=args.provider,
        pixel_threshold=args.threshold,
        min_area=args.min_area,
        enable_ocr=args.ocr,
    )

    out_path = Path(args.output) if args.output else Path(args.curr).with_name(
        f"{Path(args.curr).stem}.delta.png"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.image.save(out_path, format="PNG", optimize=True)

    manifest = result.to_manifest()
    if args.manifest:
        mpath = Path(args.manifest)
        mpath.parent.mkdir(parents=True, exist_ok=True)
        mpath.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    p_stats = result.token_savings[args.provider]
    if args.json:
        print(json.dumps({"output": str(out_path), "manifest": manifest}, indent=2, ensure_ascii=False))
    else:
        print(f"Saved visual diff -> {out_path}")
        print(
            f"Mode: {result.mode} | Changed pixels: {(result.changed_ratio or 0.0) * 100:.2f}% | "
            f"Regions: {len(result.regions)}"
        )
        print(
            f"Tokens ({args.provider}): {p_stats['original_tokens']} -> {p_stats['compressed_tokens']} "
            f"(-{p_stats['reduction_pct']}%)"
        )
    return 0


def _write_sequence_outputs(seq, out_dir: Path, provider: str, emit_json: bool) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_items = []
    for item in seq.items:
        fname = f"frame_{item.index:04d}_{item.kind}.png"
        fpath = out_dir / fname
        item.result.image.save(fpath, format="PNG", optimize=True)
        summary_items.append(
            {
                "index": item.index,
                "kind": item.kind,
                "file": str(fpath),
                "mode": item.result.mode,
                "compressed_size": list(item.result.compressed_size),
                "regions": len(item.result.regions),
            }
        )

    payload = {
        "total_frames": seq.total_frames,
        "kept_frames": seq.kept_frames,
        "dropped_duplicates": seq.dropped_duplicates,
        "total_original_tokens": seq.total_original_tokens,
        "total_compressed_tokens": seq.total_compressed_tokens,
        "reduction_pct": seq.reduction_pct,
        "items": summary_items,
    }
    (out_dir / "sequence_manifest.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if emit_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(
            f"Processed {seq.total_frames} frames -> kept {seq.kept_frames} "
            f"(dropped {seq.dropped_duplicates} duplicates)"
        )
        print(
            f"Total tokens ({provider}): {seq.total_original_tokens[provider]} -> "
            f"{seq.total_compressed_tokens[provider]} "
            f"(-{seq.reduction_pct[provider]}%)"
        )
        print(f"Outputs written to {out_dir}")
    return 0


def _cmd_sequence(args: argparse.Namespace) -> int:
    paths: List[Path] = []
    for raw in args.inputs:
        p = Path(raw)
        if p.is_dir():
            for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp"):
                paths.extend(sorted(p.glob(ext)))
        else:
            paths.append(p)

    if not paths:
        print("No images found.", file=sys.stderr)
        return 1

    seq = compress_sequence(
        paths,
        provider=args.provider,
        dedup_hamming=args.dedup_hamming,
        use_diff=not args.no_diff,
        mode=args.mode,
    )
    return _write_sequence_outputs(seq, Path(args.output_dir), args.provider, args.json)


def _cmd_recording(args: argparse.Namespace) -> int:
    src = Path(args.input)
    suffix = src.suffix.lower()
    if suffix == ".pdf":
        seq = compress_pdf(src, provider=args.provider, dpi=args.dpi, max_pages=args.max_frames, mode=args.mode)
    elif suffix in (".mp4", ".mov", ".mkv", ".avi", ".webm"):
        seq = compress_video(
            src,
            provider=args.provider,
            max_frames=args.max_frames,
            sample_fps=args.fps,
            dedup_hamming=args.dedup_hamming,
            mode=args.mode,
        )
    else:
        seq = compress_recording(
            src,
            provider=args.provider,
            max_frames=args.max_frames,
            sample_stride=args.stride,
            dedup_hamming=args.dedup_hamming,
            mode=args.mode,
        )
    return _write_sequence_outputs(seq, Path(args.output_dir), args.provider, args.json)


def _cmd_estimate(args: argparse.Namespace) -> int:
    img = load_image(args.input)
    est = estimate_all_providers(*img.size)
    payload = {"image": args.input, "size": list(img.size), "tokens": est}
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"{args.input} ({img.size[0]}x{img.size[1]}):")
        for prov, tok in est.items():
            print(f"  {prov:<8}: {tok} tokens")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    crop = inspect_region_crop(args.input, manifest, args.region_id, pad=args.pad)
    out_path = Path(args.output) if args.output else Path(args.input).with_name(
        f"{Path(args.input).stem}.region_{args.region_id}.png"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    crop.save(out_path, format="PNG", optimize=True)
    print(f"Saved region #{args.region_id} crop ({crop.size[0]}x{crop.size[1]}) -> {out_path}")
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    """Compare all compression modes side-by-side on a user's own image."""
    img = load_image(args.input)
    modes = [
        ("trim", "trim", False, None),
        ("som", "som", False, None),
        ("atlas", "atlas", False, None),
        ("atlas+salience", "atlas", True, None),
        ("auto", "auto", False, None),
    ]
    if args.query:
        modes.append(("query_atlas", "auto", True, args.query))

    rows = []
    for label, mode_name, sal, q in modes:
        t0 = time.perf_counter()
        res = compress_image(
            img,
            mode=mode_name,  # type: ignore[arg-type]
            provider=args.provider,
            salience_scaling=sal,
            query=q,
            tile_align=args.tile_align,
        )
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        ps = res.token_savings[args.provider]
        rows.append(
            {
                "preset": label,
                "mode": res.mode,
                "size": f"{res.compressed_size[0]}x{res.compressed_size[1]}",
                "original_tokens": ps["original_tokens"],
                "compressed_tokens": ps["compressed_tokens"],
                "reduction_pct": ps["reduction_pct"],
                "saved_usd_per_1k": ps["saved_usd_per_1k_steps"],
                "ssim": round(res.quality.ssim_score, 3) if res.quality else 1.0,
                "ms": ms,
            }
        )

    if args.json:
        print(json.dumps({"input": args.input, "orig_size": list(img.size), "provider": args.provider, "results": rows}, indent=2))
    else:
        print(f"Benchmarking {args.input} ({img.size[0]}x{img.size[1]}) for provider={args.provider}:\n")
        print(f"{'Preset':<16} {'Resolution':<13} {'Tokens':<18} {'Savings':<9} {'USD/1k':<8} {'SSIM':<7} {'Time'}")
        print("-" * 84)
        for r in rows:
            tok_str = f"{r['original_tokens']} -> {r['compressed_tokens']}"
            sav_str = f"-{r['reduction_pct']:.1f}%"
            usd_str = f"${r['saved_usd_per_1k']:.2f}"
            print(
                f"{r['preset']:<16} {r['size']:<13} {tok_str:<18} "
                f"{sav_str:<9} {usd_str:<8} "
                f"{r['ssim']:<7.3f} {r['ms']} ms"
            )
    return 0


def _cmd_setup(args: argparse.Namespace) -> int:
    snippet = {
        "mcpServers": {
            "vispack": {
                "command": sys.executable,
                "args": ["-m", "vispack.mcp_server"],
            }
        }
    }
    print(f"# vispack MCP configuration ({args.client})")
    print(json.dumps(snippet, indent=2))
    return 0


def _cmd_mcp(_args: argparse.Namespace) -> int:
    from vispack.mcp_server import main as mcp_main

    mcp_main()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vispack",
        description="Visual Context Compressor & MCP Server for Multimodal and GUI Agents.",
    )
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # compress
    p_comp = sub.add_parser("compress", help="Compress a screenshot or image for VLM input")
    p_comp.add_argument("input", help="Path to input image")
    p_comp.add_argument("-o", "--output", help="Path to output compressed image")
    p_comp.add_argument("-m", "--manifest", help="Optional path to save JSON layout & coordinate manifest")
    p_comp.add_argument("--html", help="Optional path to save interactive HTML coordinate-mapping report")
    p_comp.add_argument(
        "--mode",
        choices=["auto", "trim", "atlas", "som", "adaptive"],
        default="auto",
        help="Compression strategy (default: auto)",
    )
    p_comp.add_argument(
        "--granularity",
        choices=["coarse", "fine"],
        default="coarse",
        help="Region granularity: coarse (cards/panels) or fine (inner buttons/inputs)",
    )
    p_comp.add_argument(
        "--salience",
        action="store_true",
        help="Enable mixed-resolution salience scaling in ROI atlas mode",
    )
    p_comp.add_argument(
        "--query",
        default=None,
        help="Optional NLP task intent (e.g. 'click Save button') for query-aware ROI prioritization",
    )
    p_comp.add_argument(
        "--tile-align",
        action="store_true",
        help="Snap output dimensions below OpenAI/Gemini tile boundaries when within 14%%",
    )
    p_comp.add_argument(
        "--format",
        choices=["png", "webp", "jpeg"],
        default="png",
        help="Output image encoding format (default: png)",
    )
    p_comp.add_argument(
        "--provider",
        choices=["claude", "openai", "gemini", "qwen"],
        default="claude",
        help="Target VLM provider for token accounting (default: claude)",
    )
    p_comp.add_argument("--target-tokens", type=int, default=None, help="Optional token budget")
    p_comp.add_argument("--max-edge", type=int, default=None, help="Optional max edge in pixels")
    p_comp.add_argument("--som", action="store_true", help="Render Set-of-Mark numbered badges")
    p_comp.add_argument("--ocr", action="store_true", help="Enable optional local OCR enrichment")
    p_comp.add_argument("--max-regions", type=int, default=24, help="Max detected UI regions")
    p_comp.add_argument("--print-layout", action="store_true", help="Print compact text layout")
    p_comp.add_argument("--json", action="store_true", help="Emit JSON summary to stdout")
    p_comp.set_defaults(func=_cmd_compress)

    # diff
    p_diff = sub.add_parser("diff", help="Extract & pack only changed regions between two screenshots")
    p_diff.add_argument("prev", help="Previous screenshot path")
    p_diff.add_argument("curr", help="Current screenshot path")
    p_diff.add_argument("-o", "--output", help="Output delta PNG path")
    p_diff.add_argument("-m", "--manifest", help="Optional JSON manifest path")
    p_diff.add_argument("--provider", choices=["claude", "openai", "gemini", "qwen"], default="claude")
    p_diff.add_argument("--threshold", type=int, default=20, help="Per-pixel change threshold")
    p_diff.add_argument("--min-area", type=int, default=256, help="Minimum changed region area")
    p_diff.add_argument("--ocr", action="store_true", help="Enable optional local OCR")
    p_diff.add_argument("--json", action="store_true", help="Emit JSON summary")
    p_diff.set_defaults(func=_cmd_diff)

    # sequence
    p_seq = sub.add_parser("sequence", help="Deduplicate & delta-compress a sequence of screenshots/frames")
    p_seq.add_argument("inputs", nargs="+", help="Image files or directories")
    p_seq.add_argument("-o", "--output-dir", default="vispack_sequence_out", help="Output directory")
    p_seq.add_argument("--mode", choices=["auto", "trim", "atlas", "som", "adaptive"], default="auto")
    p_seq.add_argument("--provider", choices=["claude", "openai", "gemini", "qwen"], default="claude")
    p_seq.add_argument("--dedup-hamming", type=int, default=3, help="dHash Hamming dedup threshold")
    p_seq.add_argument("--no-diff", action="store_true", help="Disable delta packing between frames")
    p_seq.add_argument("--json", action="store_true", help="Emit JSON summary")
    p_seq.set_defaults(func=_cmd_sequence)

    # recording / pdf / video
    p_rec = sub.add_parser("recording", help="Compress an animated GIF/WebP, MP4/MOV video, or PDF document")
    p_rec.add_argument("input", help="Path to .gif, .webp, .mp4, .mov, or .pdf file")
    p_rec.add_argument("-o", "--output-dir", default="vispack_recording_out", help="Output directory")
    p_rec.add_argument("--mode", choices=["auto", "trim", "atlas", "som", "adaptive"], default="auto")
    p_rec.add_argument("--provider", choices=["claude", "openai", "gemini", "qwen"], default="claude")
    p_rec.add_argument("--max-frames", type=int, default=60, help="Max frames/pages to extract")
    p_rec.add_argument("--stride", type=int, default=1, help="Frame sampling stride for GIF/WebP")
    p_rec.add_argument("--fps", type=float, default=1.0, help="Sampling FPS for MP4/MOV video files")
    p_rec.add_argument("--dpi", type=int, default=150, help="Render DPI for PDF input")
    p_rec.add_argument("--dedup-hamming", type=int, default=3, help="dHash Hamming dedup threshold")
    p_rec.add_argument("--json", action="store_true", help="Emit JSON summary")
    p_rec.set_defaults(func=_cmd_recording)

    # estimate
    p_est = sub.add_parser("estimate", help="Estimate vision tokens across OpenAI/Claude/Gemini/Qwen")
    p_est.add_argument("input", help="Path to image")
    p_est.add_argument("--json", action="store_true", help="Emit JSON")
    p_est.set_defaults(func=_cmd_estimate)

    # inspect
    p_ins = sub.add_parser("inspect", help="Crop a full-res region #id from original image using manifest")
    p_ins.add_argument("input", help="Original high-resolution image path")
    p_ins.add_argument("manifest", help="JSON manifest generated by vispack compress/diff")
    p_ins.add_argument("region_id", type=int, help="1-based region ID to inspect")
    p_ins.add_argument("-o", "--output", help="Output crop path")
    p_ins.add_argument("--pad", type=int, default=8, help="Padding pixels around crop")
    p_ins.set_defaults(func=_cmd_inspect)

    # benchmark
    p_bench = sub.add_parser("benchmark", help="Compare all vispack modes side-by-side on your own screenshot")
    p_bench.add_argument("input", help="Path to screenshot or image")
    p_bench.add_argument("--provider", choices=["claude", "openai", "gemini", "qwen"], default="claude")
    p_bench.add_argument("--query", default=None, help="Optional NLP task intent to also benchmark query_atlas")
    p_bench.add_argument("--tile-align", action="store_true", help="Enable VLM tile-boundary snapping")
    p_bench.add_argument("--json", action="store_true", help="Emit JSON output")
    p_bench.set_defaults(func=_cmd_benchmark)

    # setup
    p_setup = sub.add_parser("setup", help="Print ready-to-paste MCP configuration for your coding agent")
    p_setup.add_argument(
        "--client",
        choices=["claude-code", "cursor", "antigravity", "codex", "generic"],
        default="claude-code",
    )
    p_setup.set_defaults(func=_cmd_setup)

    # mcp
    p_mcp = sub.add_parser("mcp", help="Run the vispack MCP server over stdio")
    p_mcp.set_defaults(func=_cmd_mcp)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
