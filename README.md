<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/logo-light.svg" />
  <img src="docs/assets/logo-light.svg" alt="vispack logo" width="320" />
</picture>

<br />

**Visual Context Compressor & MCP Server for Multimodal and GUI Agents**

*Cut vision token costs by **32% – 85%+** in **<80 ms on CPU** while preserving crisp UI text and 100% exact click coordinates.*

[![CI](https://github.com/Xiayuxuann/vispack/actions/workflows/ci.yml/badge.svg)](https://github.com/Xiayuxuann/vispack/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Version](https://img.shields.io/badge/version-0.4.0-0f766e.svg)](https://github.com/Xiayuxuann/vispack/releases)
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

### Key Capabilities (`v0.4.0`)

- **Real-World Webpage CV Engine (<80 ms CPU)** — Per-row background modeling, 1–3px CSS hairline suppression, and browser scrollbar exclusion handle real multi-tone web pages cleanly (tested across 4K ultrawide, 1080p desktop, and portrait mobile screens).
- **NLP + CV Query-Aware Salience Compression (`--query`)** — Pass the agent's task intent (e.g. `--query "click top navigation search bar"`) to keep relevant controls/text at 1.0× sharpness while gently downscaling large off-task panels — cutting **68.4%** tokens on a real GitHub page at `SSIM 0.989`.
- **VLM Tile-Boundary Snapping (`--tile-align`)** — Automatically snaps output dimensions just below OpenAI (512px) and Gemini (768px/384px) paid tile boundaries when within 14%, dropping entire tile rows/columns with minimal perceptual impact.
- **2D ROI Atlas & Mixed-Resolution Packing (`atlas`, `--salience`)** — Splits wide sparse navbars/sidebars along empty chrome and tightly bin-packs high-entropy ROIs into a compact atlas.
- **Coarse & Fine-Grained Set-of-Mark Grounding (`--som --granularity fine`)** — Detects both top-level cards (`coarse`) and inner clickable buttons/inputs (`fine`), emitting numbered tags (`#1`, `#2`, …) plus a compact NLP layout summary.
- **Multi-Step Visual Diff & Animated Recording Compression (`diff`, `sequence`, `recording`)** — Filters blinking cursor jitter, deduplicates frames via dHash, and packs only changed regions from screenshot traces, animated GIF/WebP screen recordings, or optional PDFs.
- **Fidelity Verification, USD Cost Savings & Interactive HTML Inspector (`--html`)** — Reports SSIM / PSNR / edge-preservation metrics, USD savings per 1,000 agent steps, and exports a standalone light-theme HTML coordinate-mapping verifier.
- **Progressive "Glance → Zoom → Act" MCP Server + Agent Skill** — Ships with an MCP 1.x/2.x server (`vispack-mcp`) and cross-platform [skills/vispack/SKILL.md](skills/vispack/SKILL.md).

---

## Benchmark

All numbers below are reproducible locally on CPU via `python benchmarks/run_benchmark.py`:

<p align="center">
  <img src="docs/assets/benchmark_chart.svg" alt="vispack vision token benchmark" width="95%" />
</p>

| Scenario | Strategy | Resolution | Claude Tokens | OpenAI | Qwen-VL | SSIM | CPU Time |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Real GitHub Webpage (auto) | `auto:atlas` | `1024x640 -> 738x600` | **874 → 591 (-32.4%)** | 0.0% | -30.1% | **1.000** | 78 ms |
| Real GitHub Webpage (query-aware) | `auto:query_atlas` | `1024x640 -> 444x466` | **874 → 276 (-68.4%)** | **-66.7%** | **-67.9%** | **0.989** | 78 ms |
| SaaS Settings UI (1080p) | `auto:atlas` | `1920x1080 -> 804x562` | **1844 → 603 (-67.3%)** | -30.8% | -77.3% | **1.000** | 172 ms |
| Technical Doc / Slide (1080p) | `auto:trim` | `1920x1080 -> 778x483` | **1844 → 502 (-72.8%)** | -61.5% | -81.2% | **1.000** | 169 ms |
| GUI Step Visual Diff (Modal) | `diff:delta` | `1024x640 -> 460x208` | **874 → 128 (-85.4%)** | -66.7% | -83.8% | **1.000** | **29 ms** |
| 5-Step Browser Trace (Dedup+Diff) | `3/5 frames` | `5x 1024x640 -> 3 compact` | **4370 → 847 (-80.6%)** | -66.7% | -79.6% | **1.000** | 147 ms |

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
vispack compress screenshot.png --query "click Save button" --som --html report.html

# 2. Fine-grained clickable UI element detection inside cards
vispack compress screenshot.png --mode som --granularity fine --format webp --print-layout

# 3. Extract only changed regions between consecutive GUI steps (sub-30ms)
vispack diff step_1.png step_2.png -o delta.png

# 4. Deduplicate & delta-compress an animated GIF/WebP recording or PDF
vispack recording screen_trace.gif -o ./compressed_trace/

# 5. Benchmark all modes side-by-side on your own screenshot
vispack benchmark screenshot.png --query "click Save button" --tile-align

# 6. Print ready-to-paste MCP config for Claude Code / Cursor / Antigravity
vispack setup --client claude-code
```

### Python SDK

```python
from vispack import compress_image, compress_diff, compress_recording

# Query-aware NLP+CV visual context compression
res = compress_image(
    "github_trending.png",
    mode="auto",
    query="click top navigation search bar",
    provider="claude",
)
res.image.save("compact.png")

print(res.token_savings["claude"])
# {'original_tokens': 874, 'compressed_tokens': 276, 'saved_tokens': 598,
#  'reduction_pct': 68.42, 'saved_usd_per_1k_steps': 1.794}

# Map any click on the compressed image back to exact original screen pixels
orig_x, orig_y = res.map_to_original(210, 140)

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
| `compress_visual_context` | Compress a screenshot (`auto`/`trim`/`atlas`/`som`/`adaptive`, `granularity`, `salience_scaling`, `query`), returning compressed PNG, layout manifest, fidelity metrics, token/USD savings, and `handle_id`. |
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
