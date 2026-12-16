<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/logo-light.svg" />
  <img src="docs/assets/logo-light.svg" alt="vispack logo" width="320" />
</picture>

<br />

**Visual Context Compressor & MCP Server for Multimodal and GUI Agents**

*Cut vision token costs by **49% – 86%** on real webpages and multi-step GUI traces on CPU while preserving crisp UI text and 100% exact click coordinates.*

[![CI](https://github.com/Xiayuxuann/vispack/actions/workflows/ci.yml/badge.svg)](https://github.com/Xiayuxuann/vispack/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Version](https://img.shields.io/badge/version-0.5.0-0f766e.svg)](https://github.com/Xiayuxuann/vispack/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![MCP Compatible](https://img.shields.io/badge/MCP-1.x%20%26%202.x-6366f1.svg)](https://modelcontextprotocol.io/)

[English](README.md) · [简体中文](README_CN.md) · [Secondary Development Guide](docs/DEVELOPMENT.md) · [Changelog](CHANGELOG.md)

</div>

---

## Why `vispack`?

Multimodal, browser, and GUI agents waste huge amounts of vision tokens on **outer page margins, empty hero padding, browser scrollbars, multi-tone chrome, and unchanged frames across steps**. Sending raw 1080p/4K screenshots also forces VLMs to downscale tiny UI labels and guess pixel coordinates.

**`vispack`** is a fast, CPU-only, local-first Python library, CLI, **MCP Server**, and **Agent Skill** (only **NumPy + Pillow** required) that compresses visual context before it reaches the model — with **exact bidirectional pixel coordinate mapping**.

---

## Visual Showcases (Real Public Open-Source Webpages)

### 1. End-to-End Visual Context Compression (`docs.python.org/3/`)
From raw dark-mode Python 3 documentation → CV semantic segmentation & Set-of-Mark grounding → Query-aware 2D ROI Atlas (**-66.1% Claude tokens**, **-66.7% OpenAI tokens**, **`SSIM 0.961`**):

<p align="center">
  <img src="docs/assets/demo_comparison.png" alt="Python 3 docs compression showcase" width="100%" />
</p>

### 2. Detailed CV UI Recognition, Compact NLP Layout & Progressive Zoom (`en.wikipedia.org/wiki/Computer_vision`)
Fine-grained UI & content detection (`--granularity fine`) identifies **23 semantic regions** (logos, search input, nav links, article sections, sidebar cards, and clickable `[show]` controls), emits a compact NLP layout manifest, packs a query-aware atlas (**-49.0% tokens**), and supports full-resolution `inspect_region(#id)` zooming on demand:

<p align="center">
  <img src="docs/assets/demo_recognition_som.png" alt="Wikipedia Computer Vision CV+NLP recognition showcase" width="100%" />
</p>

### 3. Multi-Step Browser Visual Diff (`vispack diff`)
During multi-step GUI workflows, `vispack diff` ignores blinking cursor jitter and packs **only the newly changed dialog/overlay** (**-85.9% Claude tokens**, `SSIM 1.000`, with exact original screen coordinates):

<p align="center">
  <img src="docs/assets/demo_diff_trace.png" alt="Multi-step GUI visual diff showcase" width="100%" />
</p>

### 4. Live Coordinate Mapping Demo (Animated GIF)
Every click or hover coordinate on a 2D-packed ROI atlas maps cleanly back to exact original screen pixels with zero drift — watch the synchronized crosshair track real regions across Wikipedia *Computer vision* (`-49.0%` Claude tokens):

<p align="center">
  <img src="docs/assets/demo_interactive.gif" alt="vispack live interactive coordinate mapping GIF" width="96%" />
</p>

---

## Compression Modes & Capabilities (`v0.5.0`)

| Mode / Command | Best For | How It Works |
| :--- | :--- | :--- |
| `auto` | General screenshots (default) | Evaluates `trim` vs 2D `atlas`, picks lowest-token strategy, and applies tile snapping / legible scaling when needed. |
| `trim` | Sparse docs, slides, wide margins | Per-row background modeling + 1–3px CSS hairline filter + scrollbar strip + uniform dead-band collapse. |
| `atlas` | Multi-panel web UIs & dashboards | Splits sparse navbars/sidebars along empty chrome and 2D-packs ROIs into a compact sprite atlas. |
| `som` | GUI clicking & visual grounding | Draws color-coded Set-of-Mark ID badges (`#1..#N`) with `coarse` (cards) or `fine` (buttons/inputs) granularity. |
| `--query "..."` | Task-focused NLP+CV compression | Scores regions by NLP intent + OCR overlap + spatial cues; keeps target controls at 1.0× while downscaling off-task panels. |
| `--tile-align` | OpenAI / Gemini cost optimization | Snaps dimensions just below 512px (OpenAI) or 768px/384px (Gemini) tile boundaries when within 14%. |
| `diff` / `sequence` / `recording` | Multi-step agents, GIFs, MP4/MOV videos, PDFs | dHash frame deduplication + pixel-delta ROI extraction (filters blinking-cursor noise). |
| `external_regions` | Playwright DOM / YOLO / OmniParser hybrid | Fuses external UI boxes with CV regions for 2D atlas packing, query salience, and coordinate mapping. |
| `--html report.html` / `gradio_app.py` | Visual inspection & HuggingFace Spaces | Standalone interactive HTML coordinate verifier + drop-in Gradio web playground (`examples/gradio_app.py`). |

---

## Benchmark

All numbers below are reproducible locally on CPU via `python benchmarks/run_benchmark.py` using the public sample screenshots bundled in `examples/samples/`:

<p align="center">
  <img src="docs/assets/benchmark_chart.svg" alt="vispack vision token benchmark" width="95%" />
</p>

| Scenario | Strategy | Resolution | Claude Tokens | OpenAI | Qwen-VL | SSIM |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Python 3 Docs (`docs.python.org`) | `auto:query_atlas` | `1024x640 -> 480x462` | **874 → 296 (-66.1%)** | **-66.7%** | **-63.9%** | **0.961** |
| Wikipedia CV Page (`en.wikipedia.org`) | `auto:query_atlas` | `1024x640 -> 678x493` | **874 → 446 (-49.0%)** | -44.4% | -47.0% | **0.917** |
| Technical Doc / Slide (1080p) | `auto:trim` | `1920x1080 -> 778x483` | **1844 → 502 (-72.8%)** | -61.5% | -81.2% | **1.000** |
| Browser Step Visual Diff (Popup) | `diff:delta` | `1024x640 -> 430x214` | **874 → 123 (-85.9%)** | **-66.7%** | **-84.8%** | **1.000** |
| 5-Step Browser Trace (Dedup+Diff) | `3/5 frames` | `5x 1024x640 -> 3 compact` | **4370 → 814 (-81.4%)** | **-66.7%** | **-80.5%** | **1.000** |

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
# 1. Query-aware NLP+CV compression + interactive HTML coordinate verifier
vispack compress examples/samples/python_docs.png --query "click Quick search" --som --html report.html

# 2. Fine-grained clickable UI recognition + WebP output
vispack compress examples/samples/wikipedia_computer_vision.png --mode som --granularity fine --format webp --print-layout

# 3. Benchmark all modes side-by-side on your own screenshot
vispack benchmark screenshot.png --query "click Save button" --tile-align

# 4. Extract only changed regions between consecutive GUI steps
vispack diff step_1.png step_2.png -o delta.png

# 5. Deduplicate & delta-compress an animated GIF/WebP recording or PDF
vispack recording screen_trace.gif -o ./compressed_trace/

# 6. Print ready-to-paste MCP config for Claude Code / Cursor / Antigravity
vispack setup --client claude-code
```

### Python SDK

```python
from vispack import compress_image, compress_diff, compress_recording, inspect_region_crop

# Query-aware NLP+CV compression
res = compress_image(
    "examples/samples/python_docs.png",
    mode="auto",
    query="click Quick search or Tutorial",
    provider="claude",
)
res.image.save("compact.png")

print(res.token_savings["claude"])
# {'original_tokens': 874, 'compressed_tokens': 296, 'saved_tokens': 578,
#  'reduction_pct': 66.13, 'saved_usd_per_1k_steps': 1.734}

# Map any click on the compressed image back to exact original screen pixels
orig_x, orig_y = res.map_to_original(210, 380)

# Progressive zoom into any detected region #id at full original resolution
zoom = inspect_region_crop("examples/samples/python_docs.png", res.to_manifest(), region_id=2)

# Export standalone interactive HTML coordinate-mapping report
open("report.html", "w", encoding="utf-8").write(res.to_html_report("examples/samples/python_docs.png"))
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

| MCP Tool | Purpose |
| :--- | :--- |
| `compress_visual_context` | Compress a screenshot (`auto`/`trim`/`atlas`/`som`/`adaptive`, `granularity`, `salience_scaling`, `query`), returning compressed PNG, layout manifest, SSIM fidelity, token/USD savings, and `handle_id`. |
| `diff_screenshots` | Compare two consecutive screenshots and return only packed changed regions. |
| `compress_recording_file` | Deduplicate and delta-compress an animated GIF/WebP screen recording. |
| `inspect_region` | Progressive full-resolution crop of region `#id` from the original image via `handle_id`. |
| `map_coordinates` | Map `(x, y)` from a compressed/packed image back to exact original screen coordinates. |
| `estimate_vision_tokens` | Inspect vision token counts across Claude, OpenAI, Gemini, and Qwen-VL. |

You can also install the bundled Agent Skill at [skills/vispack/SKILL.md](skills/vispack/SKILL.md) so coding agents automatically follow the **Glance → Zoom → Act** workflow.

---

## Secondary Development & Attribution (二次开发与署名说明)

`vispack` is designed to be modular and easy to extend — see the full **[Secondary Development & Architecture Guide](docs/DEVELOPMENT.md)** and **[CONTRIBUTING.md](CONTRIBUTING.md)** for step-by-step instructions on:

- Plugging in a custom OCR backend (`custom_ocr` callback)
- Swapping in external region detectors (YOLO, OmniParser, SAM, or Playwright DOM boxes) into `pack_regions_atlas` and `CoordinateMapper`
- Adding new VLM provider token formulas and tile boundaries (`src/vispack/tokens.py`)
- Customizing NLP + CV query salience scoring (`src/vispack/salience.py`)
- Registering new MCP server tools (`src/vispack/mcp_server.py`)

### Attribution Requirement for Derivative Works

This project is released under the **MIT License** by **[@Xiayuxuann](https://github.com/Xiayuxuann)**.
If you perform **secondary development, fork, redistribute, integrate into another open-source/commercial tool, or publish articles/demos** based on `vispack`, please:
1. Keep the original [LICENSE](LICENSE) copyright notice;
2. Explicitly credit / **`@Xiayuxuann`** in your `README.md`, release notes, or documentation with a link back to this repository:

```markdown
Based on [vispack](https://github.com/Xiayuxuann/vispack) by [@Xiayuxuann](https://github.com/Xiayuxuann).
```

---

## Development & Testing

```bash
pip install -e ".[dev]"
pytest -v
python benchmarks/run_benchmark.py
```

## License

MIT License — Copyright (c) 2026 [@Xiayuxuann](https://github.com/Xiayuxuann). See [LICENSE](LICENSE).
