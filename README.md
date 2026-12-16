<div align="center">

# vispack

**Visual Context Compressor & MCP Server for Multimodal and GUI Agents**

*Cut vision token costs by **55% – 91%** while keeping UI text crisp and click coordinates 100% exact.*

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![MCP Compatible](https://img.shields.io/badge/MCP-1.x%20%26%202.x-8b5cf6.svg)](https://modelcontextprotocol.io/)
[![Zero Cloud Telemetry](https://img.shields.io/badge/telemetry-zero-10b981.svg)](#)

[English](README.md) · [简体中文](README_CN.md)

</div>

---

## Why `vispack`?

Multimodal, browser, and GUI agents burn huge amounts of vision tokens on **empty margins, uniform backgrounds, wide sparse navbars, and unchanged frames across steps**. Worse, sending raw 1080p/4K screenshots forces VLMs to downscale tiny UI text and guess pixel coordinates.

**`vispack`** is a fast, local-first Python library, CLI, and **MCP Server** that compresses visual context before it enters your agent's context window — using pure Computer Vision + optional local OCR, with **zero heavy GPU dependencies** and **bidirectional pixel coordinate mapping**:

<p align="center">
  <img src="docs/assets/demo_comparison.png" alt="vispack visual comparison demo" width="100%" />
</p>

- **Whitespace & Dead-Band Collapse (`trim`)** — Trims outer margins and collapses uniform horizontal/vertical dead bands with subtle seam markers.
- **2D ROI Atlas Packing (`atlas`)** — Detects UI/content blocks, splits sparse navbars/sidebars along empty chrome, and tightly bin-packs only high-entropy regions into a compact sprite atlas.
- **Set-of-Mark Grounding (`som`)** — Draws crisp numbered region tags (`#1`, `#2`, …) and emits a compact NLP layout summary (`#3 [button_or_control] @(1825,28)`) for accurate VLM grounding.
- **Multi-Step Visual Diff (`diff`)** — Compares consecutive screenshots and sends **only changed regions** (popups, updated panes, toasts), cutting multi-step GUI trace tokens by **85% – 91%**.
- **Progressive "Glance → Zoom → Act" Workflow (MCP)** — Compress first, zoom into any `#id` at full resolution on demand (`inspect_region`), and map compressed click coordinates straight back to exact original screen pixels (`map_coordinates`).
- **Multi-Provider Token Accounting** — Exact vision token calculators for **Anthropic Claude**, **OpenAI GPT-4o/4.1**, **Google Gemini**, and **Qwen-VL**.

---

## Benchmark

All numbers below are reproducible locally via `python benchmarks/run_benchmark.py` (CPU-only, pure NumPy + Pillow):

<p align="center">
  <img src="docs/assets/benchmark_chart.png" alt="vispack token benchmark chart" width="90%" />
</p>

| Scenario | Strategy | Resolution | Claude Tokens | OpenAI Savings | Qwen-VL Savings | CPU Time |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| SaaS Web UI (1080p, auto) | `auto:atlas` | `1920x1080 -> 844x742` | **1844 → 835 (-54.7%)** | -30.8% | -68.9% | 206 ms |
| Analytics Dashboard (1080p) | `auto:atlas+adaptive` | `1920x1080 -> 1033x869` | **1844 → 1197 (-35.1%)** | -30.8% | -56.0% | 248 ms |
| Technical Doc / Slide (1080p) | `auto:trim` | `1920x1080 -> 698x457` | **1844 → 426 (-76.9%)** | -61.5% | -84.1% | 186 ms |
| GUI Step Visual Diff (Modal) | `diff:delta` | `1920x1080 -> 538x238` | **1844 → 171 (-90.7%)** | -61.5% | -93.2% | 81 ms |
| 5-Step Agent Trace (Dedup+Diff) | `3/5 frames` | `5x 1080p -> 3 compact` | **9220 → 1177 (-87.2%)** | -70.8% | -91.1% | 619 ms |

---

## Quickstart

### Install

```bash
# Core library + CLI (only NumPy & Pillow)
pip install -e .

# With MCP Server support (Claude Code, Cursor, Codex, Antigravity, etc.)
pip install -e ".[mcp]"

# Optional local ONNX OCR enrichment (RapidOCR)
pip install -e ".[all]"
```

### CLI Usage

```bash
# 1. Auto-compress a screenshot with Set-of-Mark badges + layout manifest
vispack compress screenshot.png -o compact.png -m manifest.json --som --print-layout

# 2. Extract only changed regions between consecutive GUI steps
vispack diff step_1.png step_2.png -o delta.png

# 3. Deduplicate & delta-compress a folder of screenshots / frames
vispack sequence ./agent_trace/ -o ./compressed_trace/

# 4. Progressive full-res zoom into region #4 from original screenshot
vispack inspect screenshot.png manifest.json 4 -o zoom_4.png

# 5. Estimate vision token cost across Claude, OpenAI, Gemini, and Qwen-VL
vispack estimate screenshot.png
```

### Python SDK

```python
from vispack import compress_image, compress_diff

# Compress with automatic trim vs 2D ROI atlas selection
res = compress_image("screenshot.png", mode="auto", provider="claude", som=True)
res.image.save("compact.png")

print(res.token_savings["claude"])
# {'original_tokens': 1844, 'compressed_tokens': 835, 'saved_tokens': 1009, 'reduction_pct': 54.72}

print(res.compact_layout)
# VISPACK LAYOUT (auto:atlas) orig=1920x1080 -> comp=844x742 regions=5
# #1 [header_or_nav] @(275,28) box=[16,0,534,56]
# #4 [panel_or_card] @(960,415) box=[576,166,1344,664]

# Translate any click coordinate on the compressed image back to exact original screen pixels
orig_x, orig_y = res.map_to_original(412, 318)

# Multi-step GUI diff (packs only newly changed dialogs/regions)
delta = compress_diff("step_1.png", "step_2.png", provider="claude")
delta.image.save("delta.png")
```

---

## MCP Server Integration

`vispack` ships with a standard stdio MCP server compatible with **Claude Code**, **Cursor**, **Antigravity**, **Codex**, **Windsurf**, and any MCP 1.x / 2.x client.

Add to your MCP configuration (e.g. `claude_desktop_config.json`, `.mcp.json`, or Cursor MCP settings):

```json
{
  "mcpServers": {
    "vispack": {
      "command": "vispack-mcp"
    }
  }
}
```

Or invoke directly via Python:

```json
{
  "mcpServers": {
    "vispack": {
      "command": "python",
      "args": ["-m", "vispack.mcp_server"]
    }
  }
}
```

### Exposed MCP Tools

| Tool | Purpose |
| :--- | :--- |
| `compress_visual_context` | Compress a screenshot (`auto`/`trim`/`atlas`/`som`/`adaptive`), returning the compressed PNG, SoM layout manifest, token savings, and a `handle_id`. |
| `diff_screenshots` | Compare two consecutive screenshots and return only the packed changed regions (85–91% token savings). |
| `inspect_region` | Progressive full-resolution crop of any region `#id` from the original image via `handle_id`. |
| `map_coordinates` | Map `(x, y)` coordinates from a compressed/packed image back to exact original screen coordinates. |
| `estimate_vision_tokens` | Inspect vision token counts across Claude, OpenAI, Gemini, and Qwen-VL before loading an image. |

---

## Architecture

```text
Raw Screenshot / Frame Sequence
        │
        ├──► 1. Background & Gradient Energy Map (vectorized NumPy)
        ├──► 2. Sparse Chrome Splitting (breaks wide navbars & tall sidebars)
        ├──► 3. Connected-Component UI Segmentation & Reading-Order Sort
        │          │
        │          ├──► trim: Whitespace & Dead-Band Collapse + SeamMap
        │          ├──► atlas: 2D Shelf Bin Packing + Per-Tile CoordinateMapper
        │          ├──► diff: Pixel-Delta ROI Extraction + dHash Frame Dedup
        │          └──► som + Optional OCR Bridge: Compact NLP Layout Tree
        │
        ▼
Compressed PNG + Compact Layout Text + Exact Bidirectional CoordinateMapper
```

---

## Development & Testing

```bash
pip install -e ".[dev]"
pytest -v
python benchmarks/run_benchmark.py
```

## License

MIT License — see [LICENSE](LICENSE).
