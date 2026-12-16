<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/logo-light.svg" />
  <img src="docs/assets/logo-light.svg" alt="vispack logo" width="320" />
</picture>

<br />

**面向多模态与 GUI Agent 的视觉上下文压缩器 & MCP Server**

*在纯 CPU 上将真实网页与多步 GUI 轨迹的视觉 Token 降低 **49% – 86%**，同时保持文字锐度与 100% 精准像素坐标映射。*

[![CI](https://github.com/Xiayuxuann/vispack/actions/workflows/ci.yml/badge.svg)](https://github.com/Xiayuxuann/vispack/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Version](https://img.shields.io/badge/version-0.5.0-0f766e.svg)](https://github.com/Xiayuxuann/vispack/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![MCP Compatible](https://img.shields.io/badge/MCP-1.x%20%26%202.x-6366f1.svg)](https://modelcontextprotocol.io/)

[English](README.md) · [简体中文](README_CN.md) · [二次开发指南](docs/DEVELOPMENT.md) · [更新日志](CHANGELOG.md)

</div>

---

## 为什么需要 `vispack`？

多模态 Agent、浏览器自动化与 GUI Agent 会把大量视觉 Token 消耗在**网页左右留白、空旷的间距、浏览器滚动条以及连续操作中未变化的区域**上；直接发送原始 1080p/4K 截图还会迫使模型强行缩放小字，降低点击与读图精度。

**`vispack`** 是一个纯 CPU、本地优先的 Python 工具库、CLI、**MCP Server** 与 **Agent Skill**（仅需 **NumPy + Pillow**，零重型 GPU 依赖），在图片进入大模型上下文之前完成语义区块压缩与锚点标注，并提供**双向像素级坐标映射**。

---

## 真实公开网页识别与压缩效果展示

### 1. 端到端视觉上下文压缩（Python 3 官方文档 `docs.python.org/3/`）
深色模式公开网页三阶段展示：原始网页 → CV 语义分割 + Set-of-Mark 锚点 → Query-Aware 2D ROI 图集拼包（**Claude Token -66.1%、OpenAI -66.7%、`SSIM 0.961`**）：

<p align="center">
  <img src="docs/assets/demo_comparison.png" alt="Python 3 官方文档压缩前后对比" width="100%" />
</p>

### 2. 细粒度 CV 区域识别、紧凑 NLP 布局与按需高清放大（Wikipedia《Computer vision》）
细粒度模式（`--granularity fine`）在浅色模式真实维基百科页面上精准识别 **23 个语义区块**（Logo、搜索框、顶栏链接、正文段落、AI 侧边栏及内部可点击 `[show]` 按钮），输出紧凑 NLP 布局树、生成 Query-Aware 压缩图集（**-49.0% Token**），并支持调用 `inspect_region(#id)` 按需裁剪原图高清局部：

<p align="center">
  <img src="docs/assets/demo_recognition_som.png" alt="Wikipedia Computer Vision 细粒度识别与局部高清放大展示" width="100%" />
</p>

### 3. 多步浏览器操作视觉差分（`vispack diff`）
连续操作时自动过滤光标闪烁抖动，仅提取并打包新出现的弹窗/下拉框区域（**Claude Token -85.9%、`SSIM 1.000`**，自带精确原始屏幕坐标）：

<p align="center">
  <img src="docs/assets/demo_diff_trace.png" alt="多步浏览器视觉差分展示" width="100%" />
</p>

### 4. 实时坐标映射动图演示（Interactive GIF）
在 2D 紧凑拼包图集上的任意点击或悬停坐标，都会零漂移映射回原始网页精确像素——下方实景动图展示光标在 Wikipedia 压缩图集与原网页之间的实时同步定位（**-49.0% Token**）：

<p align="center">
  <img src="docs/assets/demo_interactive.gif" alt="vispack 实时交互坐标映射动图" width="96%" />
</p>

---

## 压缩模式与功能速查（`v0.5.0`）

| 模式 / 命令 | 适用场景 | 核心机制 |
| :--- | :--- | :--- |
| `auto` | 通用截图（默认推荐） | 自动比较 `trim` 与 2D `atlas`，选出 Token 最低方案并保护文字可读性。 |
| `trim` | 稀疏文档、PPT、宽留白页 | 逐行局部背景建模 + 1–3px CSS 分割线过滤 + 滚动条剔除 + 空白带折叠。 |
| `atlas` | 多面板网页与监控大屏 | 自动切分稀疏导航栏/侧边栏，用 2D 货架装箱把高信息区块拼成紧凑图集。 |
| `som` | GUI 点击与视觉定位 | 绘制彩色分类编号标签（`#1..#N`），支持 `coarse`（卡片）与 `fine`（按钮/输入框）双粒度。 |
| `--query "..."` | NLP+CV 任务意图引导压缩 | 按中英文意图、OCR 文本匹配与方位词打分：相关区块保 1.0× 锐度，无关大面板自动降采样。 |
| `--tile-align` | OpenAI / Gemini 瓦片省钱 | 当尺寸仅超出 512px（OpenAI）或 768px/384px（Gemini）瓦片边界 ≤14% 时自动对齐砍瓦片。 |
| `diff` / `sequence` / `recording` | 多步 Agent、GIF/MP4 录屏、PDF | dHash 帧去重 + 像素级差分提取（支持可选 `.mp4`/`.mov` 视频流，过滤光标闪烁抖动）。 |
| `external_regions` | Playwright DOM / YOLO / OmniParser 混合融合 | 将外部检测框与 CV 区块自动去重融合，一键接入 2D 图集装箱与坐标映射。 |
| `--html` / `gradio_app.py` | 可视化验收 & 在线体验页 | 单文件交互式 HTML 坐标检查器 + 开箱即用 Gradio 演示页（可直接部署 HuggingFace Spaces）。 |

---

## 实测 Benchmark

以下数据均可使用仓库自带公开网页样本（`examples/samples/`）运行 `python benchmarks/run_benchmark.py` 在本地 CPU 一键复现：

<p align="center">
  <img src="docs/assets/benchmark_chart.svg" alt="vispack 视觉 Token 节省 Benchmark" width="95%" />
</p>

| 测试场景 | 策略 | 分辨率变化 | Claude 视觉 Token | OpenAI | Qwen-VL | SSIM |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Python 3 官方文档（`docs.python.org`） | `auto:query_atlas` | `1024x640 -> 480x462` | **874 → 296 (-66.1%)** | **-66.7%** | **-63.9%** | **0.961** |
| Wikipedia CV 词条页（`en.wikipedia.org`） | `auto:query_atlas` | `1024x640 -> 678x493` | **874 → 446 (-49.0%)** | -44.4% | -47.0% | **0.917** |
| 技术文档 / PPT 页面（1080p） | `auto:trim` | `1920x1080 -> 778x483` | **1844 → 502 (-72.8%)** | -61.5% | -81.2% | **1.000** |
| 浏览器弹窗视觉差分（Popup） | `diff:delta` | `1024x640 -> 430x214` | **874 → 123 (-85.9%)** | **-66.7%** | **-84.8%** | **1.000** |
| 5 步浏览器操作轨迹（去重+差分） | `3/5 frames` | `5张 1024x640 -> 3张` | **4370 → 814 (-81.4%)** | **-66.7%** | **-80.5%** | **1.000** |

---

## 快速开始

```bash
# 核心库 + CLI（仅需 NumPy 与 Pillow）
pip install -e .

# 启用 MCP Server（Claude Code / Cursor / Antigravity / Codex）
pip install -e ".[mcp]"

# 可选全量扩展（本地 RapidOCR + PDF 渲染）
pip install -e ".[all]"
```

### 常用命令

```bash
# 1. NLP+CV 任务意图引导压缩 + 生成可交互 HTML 坐标映射报告
vispack compress examples/samples/python_docs.png --query "click Quick search" --som --html report.html

# 2. 细粒度识别网页中的按钮、链接与输入框，输出 WebP
vispack compress examples/samples/wikipedia_computer_vision.png --mode som --granularity fine --format webp --print-layout

# 3. 在你自己的截图上一键横向对比全部压缩模式
vispack benchmark screenshot.png --query "click Save button" --tile-align

# 4. 压缩动态 GIF/WebP 录屏或 PDF 文档
vispack recording screen_trace.gif -o ./compressed_trace/

# 5. 一键输出 MCP 配置片段
vispack setup --client claude-code
```

---

## 二次开发与署名说明（必读）

`vispack` 采用清晰解耦的模块化架构，非常方便二次开发与业务定制。完整模块说明、代码示例与开发规范请阅读 **[二次开发与扩展指南（docs/DEVELOPMENT.md）](docs/DEVELOPMENT.md)** 及 **[CONTRIBUTING.md](CONTRIBUTING.md)**，支持以下扩展点：

- **接入自定义 OCR 引擎**：直接向 `compress_image(..., custom_ocr=fn)` 传入回调函数（如 PaddleOCR、Surya 等）；
- **替换外部目标检测器**：将 YOLO、OmniParser、SAM 或 Playwright DOM 边界框封装为 `Region` 后直接接入 `pack_regions_atlas` 与 `CoordinateMapper`；
- **新增 VLM 计费与瓦片规则**：在 `src/vispack/tokens.py` 与 `src/vispack/cv_engine.py` 注册新模型；
- **自定义 NLP 语义显著性打分**：在 `src/vispack/salience.py` 接入本地向量模型或垂直行业词典；
- **扩展 MCP 工具**：在 `src/vispack/mcp_server.py` 中注册新的 `@server.tool()`。

### 二次开发署名要求（需 `@Xiayuxuann`）

本项目由 **[@Xiayuxuann](https://github.com/Xiayuxuann)** 基于 **MIT License** 开源。
**欢迎基于本项目进行 Fork、二次开发、插件封装、集成或发布派生项目/技术文章，但在二次开发与分发时请遵守以下要求**：
1. 保留原仓库的 [LICENSE](LICENSE) 版权声明；
2. 在你的项目 `README.md`、发布说明、衍生产品介绍或相关文章/帖子中**明确 `@Xiayuxuann` 署名并附上原仓库链接**（可直接复制下方模板）：

```markdown
本项目基于 [@Xiayuxuann](https://github.com/Xiayuxuann) 开源的 [vispack](https://github.com/Xiayuxuann/vispack) 二次开发。
```

---

## 本地测试

```bash
pip install -e ".[dev]"
pytest -v
python benchmarks/run_benchmark.py
```

## 开源协议

MIT License — Copyright (c) 2026 [@Xiayuxuann](https://github.com/Xiayuxuann)，详见 [LICENSE](LICENSE)。
