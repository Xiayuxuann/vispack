# Secondary Development & Architecture Guide (二次开发与扩展指南)

Welcome to **vispack** development! This guide explains the internal architecture, extension points, testing workflow, and attribution requirements for building derivative tools or extending `vispack`.

---

## 1. Attribution & Secondary Development Policy (二次开发与署名要求)

`vispack` is open-sourced under the [MIT License](../LICENSE) by **[@Xiayuxuann](https://github.com/Xiayuxuann)**.

If you fork, modify, redistribute, embed, or build a secondary/derivative project, plugin, SaaS, or article based on `vispack`:

1. **Retain the MIT copyright notice** (`LICENSE`) in your repository and distributions.
2. **Credit / `@` the original author** prominently in your project's `README.md`, release notes, or documentation by mentioning **`@Xiayuxuann`** and linking to the upstream repository:

```markdown
Built on [vispack](https://github.com/Xiayuxuann/vispack) by [@Xiayuxuann](https://github.com/Xiayuxuann).
```

中文署名模板（可直接复制）：

```markdown
本项目基于 [@Xiayuxuann](https://github.com/Xiayuxuann) 开源的 [vispack](https://github.com/Xiayuxuann/vispack) 二次开发。
```

---

## 2. Project Layout & Module Responsibilities

```text
vispack/
├── src/vispack/
│   ├── cv_engine.py    # Vectorized NumPy/Pillow CV primitives, region segmentation,
│   │                   # 2D Shelf ROI atlas packing, visual diff, dHash, CoordinateMapper
│   ├── salience.py     # NLP + CV query-aware region relevance scoring (EN + CJK)
│   ├── ocr_bridge.py   # Pluggable local OCR bridge (RapidOCR / PyTesseract / custom)
│   │                   # + compact NLP layout tree formatting
│   ├── tokens.py       # Multi-provider VLM token & USD cost calculators
│   ├── quality.py      # Span-exact SSIM, PSNR, and edge-preservation legibility metrics
│   ├── media.py        # Animated GIF/WebP frame extraction, optional PDF, WebP/PNG codecs
│   ├── report.py       # Standalone interactive HTML coordinate-mapping inspector
│   ├── pipeline.py     # Unified high-level API (compress_image, compress_diff, etc.)
│   ├── cli.py          # `vispack` CLI entrypoint (`compress`, `diff`, `benchmark`, `mcp`, ...)
│   └── mcp_server.py   # Standard MCP 1.x / 2.x stdio server (`vispack-mcp`)
├── skills/vispack/     # Cross-platform Agent Skill (`SKILL.md`)
├── benchmarks/         # Reproducible benchmark runner & figure generator
├── examples/           # Quickstart script & public open-source sample screenshots
├── docs/assets/        # Adaptive SVG logos, editorial comparison figures, benchmark SVG
└── tests/              # Comprehensive pytest suite (13 tests covering stress/edge cases)
```

---

## 3. Common Extension Points (常见二次开发扩展方式)

### 3.1 Plug in a Custom OCR Engine

Pass any `Callable[[PIL.Image.Image], str]` to `compress_image(..., custom_ocr=...)` without modifying core files:

```python
from PIL import Image
from vispack import compress_image

def my_paddle_ocr(crop: Image.Image) -> str:
    # Call your own PaddleOCR / Surya / cloud OCR backend here
    return "Extracted UI text"

res = compress_image("screen.png", mode="som", custom_ocr=my_paddle_ocr)
print(res.compact_layout)
```

### 3.2 Add a New VLM Provider Token Calculator

1. Add a formula function (e.g. `estimate_deepseek_vl_tokens(width, height) -> int`) in `src/vispack/tokens.py`.
2. Register the provider name in `ProviderName`, `PROVIDER_INPUT_USD_PER_1M`, `estimate_tokens()`, and `estimate_all_providers()`.
3. Optionally add a tile-boundary rule inside `snap_to_provider_tile_boundary()` in `src/vispack/cv_engine.py`.

### 3.3 Customize CV Region Detection (e.g. YOLO / OmniParser / DOM Boxes)

Because `pack_regions_atlas()`, `render_som_overlay()`, and `CoordinateMapper` only depend on the standard `Region(id, orig_bbox=BBox(x1, y1, x2, y2), ...)` dataclass, you can replace `detect_ui_regions()` with any external detector (YOLO, SAM, OmniParser, or Playwright DOM bounding boxes):

```python
from PIL import Image
from vispack.cv_engine import BBox, Region, pack_regions_atlas

img = Image.open("screen.png").convert("RGB")
dom_regions = [
    Region(id=1, orig_bbox=BBox(180, 10, 540, 44), kind_hint="button_or_control", text="Search"),
    Region(id=2, orig_bbox=BBox(180, 140, 840, 520), kind_hint="text_or_code", text="Main article"),
]
atlas_img, mapper, packed = pack_regions_atlas(img, dom_regions, draw_badges=True)
orig_xy = mapper.to_original(120, 80)
```

### 3.4 Customize NLP Query Salience Scoring

Modify or wrap `score_regions_for_query()` in `src/vispack/salience.py` to plug in dense text embeddings (e.g., BGE / Sentence-Transformers) or domain-specific UI dictionaries (e.g., ERP, IDE, game HUDs).

### 3.5 Add a New MCP Tool

Open `src/vispack/mcp_server.py` and register a new `@server.tool()` function inside `create_server()`. Reuse `_store_session(source_path, manifest)` so downstream agents can call `inspect_region` and `map_coordinates` seamlessly.

---

## 4. Local Development & Verification Workflow

```bash
# 1. Clone and create a virtual environment
git clone https://github.com/Xiayuxuann/vispack.git
cd vispack
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

# 2. Install editable package with dev dependencies
pip install -e ".[dev]"

# 3. Run full test suite (unit + stress + edge cases)
pytest -v

# 4. Run benchmark on public samples & regenerate figures
python benchmarks/run_benchmark.py

# 5. Quick CLI smoke test on your own screenshot
vispack benchmark examples/samples/wikipedia_computer_vision.png --query "click search bar"
```

---

## 5. Coordinate Mapping Contract (重要开发约定)

Any new compression or packing mode **must** preserve bidirectional coordinate mapping via `CoordinateMapper`:
- Every interactive pixel `(cx, cy)` inside a detected region on the compressed image must satisfy `|to_original(to_compressed(x, y)) - (x, y)| <= 4 px`.
- All mappers must serialize and deserialize cleanly via `CoordinateMapper.to_dict()` and `CoordinateMapper.from_dict()`.
