# Changelog

All notable changes to **vispack** are documented in this file.

## [0.5.0] - 2026-12-16
### Added
- **Interactive Animated Showcase GIF (`docs/assets/demo_interactive.gif`)**: Live synchronized coordinate-mapping demonstration on Wikipedia *Computer vision*.
- **External DOM / Detector Hybrid Fusion (`external_regions`, `fuse_external_regions`)**: Pass Playwright DOM boxes, Accessibility Tree nodes, YOLO, or OmniParser detections directly into `compress_image()` with automatic IoU deduplication against CV regions.
- **MP4 / MOV Video Recording Compression (`compress_video`, `vispack recording demo.mp4`)**: Optional OpenCV/imageio video sampling + dHash dedup + visual diff compression (`pip install 'vispack[video]'`).
- **Gradio Interactive Playground (`examples/gradio_app.py`)**: Drop-in web UI ready for local launch or HuggingFace Spaces deployment (`pip install 'vispack[demo]'`).

## [0.4.0] - 2026-12-16
### Added
- **VLM Tile-Boundary Snapping (`tile_align`)**: Automatically snaps output dimensions just below OpenAI (512px) and Gemini (768px/384px) paid tile boundaries when within 14%, dropping entire tile rows/columns with minimal perceptual impact.
- **`vispack benchmark <image>` CLI**: One-command side-by-side comparison of all compression modes (`trim`, `som`, `atlas`, `atlas+salience`, `auto`, `query_atlas`) on any user screenshot with token counts, USD/1k savings, SSIM, and latency.
- **CHANGELOG.md**: Structured release history.

### Fixed
- **Span-exact SSIM in `seam_collapse` mode**: Quality evaluation now compares aligned uncollapsed 2D spans directly so collapsed whitespace seams no longer penalize lossless `trim` outputs (`SSIM = 1.000`).

## [0.3.0] - 2026-12-16
### Added
- **NLP + CV Query-Aware Salience (`--query`)**: Prioritizes regions matching user task intent (English + CJK keywords, OCR lexical overlap, UI kind priors, and spatial cues) at 1.0× sharpness while downscaling large off-task panels.
- **Minimalist Adaptive SVG Logos**: Added `docs/assets/logo-light.svg` and `docs/assets/logo-dark.svg` using `<picture>` for seamless light/dark GitHub rendering.
- **USD Cost Savings Accounting**: Added `saved_usd_per_1k_steps` across Claude, OpenAI, Gemini, and Qwen-VL.

### Improved
- **3–4× CPU Speedup**: Shared precomputed luminance/gradient maps across trim and region detection and removed redundant full-frame PNG re-encoding (real browser screenshot compression down to ~78 ms; visual diff ~29 ms).

## [0.2.0] - 2026-12-16
### Added
- **Real-world webpage CV engine**: Per-row local background estimation, 1–3px CSS hairline suppression, browser scrollbar exclusion, and blinking-cursor jitter filtering.
- **Fine-grained UI detection (`--granularity fine`)** and **Mixed-resolution salience atlas (`--salience`)**.
- **Visual fidelity metrics (`quality.py`)**, **Animated GIF/WebP & PDF recording compression (`media.py`)**, and **Interactive HTML coordinate inspector (`--html`)**.
- **Cross-platform Agent Skill (`skills/vispack/SKILL.md`)** and `vispack setup`.
- Authentic white-paper editorial demo figure using a real browser screenshot plus vector SVG benchmark chart.

## [0.1.0] - 2026-12-16
### Added
- Initial release with whitespace collapse, 2D ROI atlas packing, Set-of-Mark overlays, multi-step visual diff, multi-provider vision token estimation, CLI, and MCP 1.x/2.x server.
