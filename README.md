<div align="center">

# vispack

**Visual Context Compressor & MCP Server for Multimodal and GUI Agents**

*Cut vision token costs by **32% – 85%+** on real browser screens and GUI traces while preserving lossless text sharpness and 100% exact click coordinates.*

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Version](https://img.shields.io/badge/version-0.2.0-0f766e.svg)](https://github.com/Xiayuxuann/vispack/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![MCP Compatible](https://img.shields.io/badge/MCP-1.x%20%26%202.x-6366f1.svg)](https://modelcontextprotocol.io/)

[English](README.md) · [简体中文](README_CN.md)

</div>

---

## Why `vispack`?

Multimodal, browser, and GUI agents waste huge amounts of vision tokens on **outer page margins, empty hero padding, browser scrollbars, multi-tone chrome, and unchanged frames across steps**. Sending raw 1080p/4K screenshots also forces VLMs to downscale tiny UI labels and guess click coordinates.

**`vispack`** is a fast, CPU-only, local-first Python library, CLI, **MCP Server**, and **Agent Skill** (only NumPy + Pillow required) that compresses visual context before it reaches the model — with **exact bidirectional pixel coordinate mapping**:

<p align="center">
  <img src="docs/assets/demo_comparison.png" alt="Real GitHub screenshot compressed with vispack" width="100%" />
</p>

### Key Capabilities (`v0.2.0`)

- **Real-World Webpage CV Engine** — Per-row background modeling, 1–3px CSS hairline suppression, and browser scrollbar exclusion handle real multi-tone web pages cleanly.
- **2D ROI Atlas & Mixed-Resolution Salience Packing (`atlas`, `--salience`)** — Splits wide sparse navbars/sidebars along empty chrome and tightly packs high-entropy ROIs into a compact atlas, optionally downscaling large low-edge media blocks while keeping text/buttons razor-sharp.
- **Coarse & Fine-Grained Set-of-Mark Grounding (`--som --granularity fine`)** — Detects both top-level cards (`coarse`) and inner clickable buttons/inputs (`fine`), emitting numbered tags (`#1`, `#2`, …) plus a compact NLP layout summary.
- **Multi-Step Visual Diff & Animated Recording Compression (`diff`, `sequence`, `recording`)** — Ignores blinking cursor jitter, deduplicates frames via dHash, and packs only changed regions from screenshot traces, animated GIF/WebP screen recordings, or optional PDFs.
- **Quantitative Fidelity Verification & Interactive HTML Inspector (`--html`)** — Computes SSIM / PSNR / edge-preservation metrics and exports a standalone light-theme HTML report where hovering over the compressed image tracks the exact mapped pixel crosshair on the original screen.
- **Progressive "Glance → Zoom → Act" MCP Server + Agent Skill** — Ships with both an MCP 1.x/2.x server (`vispack-mcp`) and a cross-platform `SKILL.md` ([skills/vispack/SKILL.md](skills/vispack/SKILL.md)).

---

## Benchmark

All numbers below are reproducible locally on CPU via `python benchmarks/run_benchmark.py`:

<p align="center">
  <img src="docs/assets/benchmark_chart.svg" alt="vispack vision token benchmark" width="95%" />
</p>

| Scenario | Strategy | Resolution | Claude Tokens | OpenAI | Qwen-VL | Region SSIM |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Real GitHub Webpage (Browser) | `auto:atlas` | `1024x640 -> 738x600` | **874 → 591 (-32.4%)** | 0.0% | -30.1% | **1.000** |
| SaaS Settings UI (1080p) | `auto:atlas` | `1920x1080 -> 804x562` | **1844 → 603 (-67.3%)** | -30.8% | -77.3% | **1.000** |
| Technical Doc / Slide (1080p) | `auto:trim` | `1920x1080 -> 778x483` | **1844 → 502 (-72.8%)** | -61.5% | -81.2% | lossless crop |
| GUI Step Visual Diff (Modal) | `diff:delta` | `1024x640 -> 460x208` | **874 → 128 (-85.4%)** | -66.7% | -83.8% | **1.000** |
| 5-Step Browser Trace (Dedup+Diff) | `3/5 frames` | `5x 1024x640 -> 3 compact` | **4370 → 847 (-80.6%)** | -66.7% | -79.6% | **1.000** |

---

## Quickstart

### Install

```bash
# Core library + CLI (only NumPy & Pillow)
pip install -e .

# With MCP Server support (Claude Code, Cursor, Antigravity, Codex, etc.)
pip install -e ".[mcp]"

# Optional extras: local RapidOCR + PDF rendering
pip install -e ".[all]"
```

### CLI Usage

```bash
# 1. Auto-compress with Set-of-Mark + interactive HTML coordinate verifier
vispack compress screenshot.png -o compact.webp --format webp --som --html report.html

# 2. Fine-grained clickable UI element detection inside cards
vispack compress screenshot.png --mode som --granularity fine --print-layout

# 3. Mixed-resolution salience atlas (keeps text 1.0x, shrinks low-edge media)
vispack compress dashboard.png --mode atlas --salience

# 4. Extract only changed regions between consecutive GUI steps
vispack diff step_1.png step_2.png -o delta.png

# 5. Deduplicate & delta-compress an animated GIF/WebP recording or PDF
vispack recording screen_trace.gif -o ./compressed_trace/

# 6. Print ready-to-paste MCP config for Claude Code / Cursor / Antigravity
vispack setup --client claude-code
```

### Python SDK

```python
from vispack import compress_image, compress_diff, compress_recording

# Compress real webpage screenshot with automatic trim vs 2D ROI atlas selection
res = compress_image("github_trending.png", mode="auto", provider="claude", som=True)
res.image.save("compact.png")

print(res.token_savings["claude"])
print(res.quality)  # QualityReport(edge_preservation_ratio=1.0, ssim_score=1.0, ...)

# Map any click on the compressed image back to exact original screen pixels
orig_x, orig_y = res.map_to_original(412, 318)

# Export standalone interactive HTML coordinate-mapping report
open("report.html", "w", encoding="utf-8").write(res.to_html_report("github_trending.png"))

# Compress consecutive GUI steps or an animated GIF recording
delta = compress_diff("step_1.png", "step_2.png")
trace = compress_recording("agent_run.gif")
```

---

## MCP Server & Agent Skill

`vispack` works out of the box with **Claude Code**, **Cursor**, **Antigravity**, **Codex**, **Windsurf**, and any MCP 1.x / 2.x client.

Run `vispack setup` or add to your MCP config:

```json
{
  "mcpServers": {
    "vispack": {
      "command": "vispack-mcp"
    }
  }
}
```

### Exposed MCP Tools

| Tool | Purpose |
| :--- | :--- |
| `compress_visual_context` | Compress a screenshot (`auto`/`trim`/`atlas`/`som`/`adaptive`, `coarse`/`fine`, `salience_scaling`), returning compressed PNG, layout manifest, fidelity metrics, token savings, and `handle_id`. |
| `diff_screenshots` | Compare two consecutive screenshots and return only packed changed regions. |
| `compress_recording_file` | Deduplicate and delta-compress an animated GIF/WebP screen recording. |
| `inspect_region` | Progressive full-resolution crop of region `#id` from the original image via `handle_id`. |
| `map_coordinates` | Map `(x, y)` from a compressed/packed image back to exact original screen coordinates. |
| `estimate_vision_tokens` | Inspect vision token counts across Claude, OpenAI, Gemini, and Qwen-VL. |

You can also install the bundled Agent Skill at [skills/vispack/SKILL.md](skills/vispack/SKILL.md) so coding agents automatically follow the **Glance → Zoom → Act** workflow.

---

## Development & Testing

```bash
pip install -e ".[dev]"
pytest -v
python benchmarks/run_benchmark.py
```

## License

MIT License — see [LICENSE](LICENSE).
