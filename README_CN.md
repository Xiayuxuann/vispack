<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/logo-light.svg" />
  <img src="docs/assets/logo-light.svg" alt="vispack logo" width="320" />
</picture>

<br />

**面向多模态与 GUI Agent 的视觉上下文压缩器 & MCP Server**

*在纯 CPU **<80 ms** 内将真实网页与 GUI 轨迹的视觉 Token 降低 **32% – 85%+**，同时保持文字锐度与 100% 精准像素坐标映射。*

[![CI](https://github.com/Xiayuxuann/vispack/actions/workflows/ci.yml/badge.svg)](https://github.com/Xiayuxuann/vispack/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Version](https://img.shields.io/badge/version-0.4.0-0f766e.svg)](https://github.com/Xiayuxuann/vispack/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![MCP Compatible](https://img.shields.io/badge/MCP-1.x%20%26%202.x-6366f1.svg)](https://modelcontextprotocol.io/)

[English](README.md) · [简体中文](README_CN.md)

</div>

---

## 为什么需要 `vispack`？

多模态 Agent、浏览器自动化与 GUI Agent 会把大量视觉 Token 消耗在**网页左右留白、空旷的 Hero 间距、浏览器滚动条以及连续操作中未变化的区域**上；直接发送原始 1080p/4K 截图还会迫使模型强行缩放小字，降低点击与读图精度。

**`vispack`** 是一个纯 CPU、本地优先的 Python 工具库、CLI、**MCP Server** 与 **Agent Skill**（仅需 NumPy + Pillow，零重型 GPU 依赖），在图片进入大模型上下文之前完成语义区块压缩与锚点标注，并提供**双向像素级坐标映射**：

<p align="center">
  <img src="docs/assets/demo_comparison.png" alt="真实 GitHub 网页截图 vispack 压缩前后对比" width="100%" />
</p>

### 核心特性（`v0.4.0`）

- **真实网页级 CV 引擎（<80 ms）**：逐行局部背景估计、1–3px CSS 全宽分割线过滤与浏览器右侧滚动条自动剔除，覆盖 4K 超宽屏、1080p 桌面端与竖屏手机截图。
- **NLP + CV Query-Aware 语义显著性压缩（`--query`）**：传入任务意图（如 `--query "click top navigation search bar"`），对相关控件与文本保持 1.0× 锐度，无关大块面板温和降采样——在真实 GitHub 网页上实现 **-68.4%** Claude Token 节省且 `SSIM = 0.989`。
- **VLM 瓦片边界智能对齐（`--tile-align`）**：针对 OpenAI（512px）与 Gemini（768px/384px）瓦片计费边界自动微调对齐，几乎无损砍掉整行/整列多余瓦片。
- **2D ROI 图集与混合分辨率拼包（`atlas`、`--salience`）**：自动切分宽大稀疏的导航栏/侧边栏并紧凑装箱，保留精准像素映射。
- **粗/细粒度 Set-of-Mark 视觉锚点（`--som --granularity fine`）**：支持识别顶层卡片（`coarse`）以及卡片内部按钮、输入框等可点击控件（`fine`），同步生成紧凑 NLP 布局清单。
- **多步视觉差分 & 动态录屏压缩（`diff`、`sequence`、`recording`）**：自动过滤光标闪烁抖动，支持连续截图、GIF/WebP 录屏以及可选 PDF 页面的一键去重与差分压缩（单步 Diff 仅 29 ms）。
- **保真度体检、美元成本核算 & 交互式 HTML 坐标检查器（`--html`）**：内置 SSIM / PSNR / 边缘锐度保留率、每千步美元节省估算，并可导出单文件白底交互式 HTML 坐标验证器。
- **即插即用 MCP Server + 跨平台 Agent Skill**：兼容 MCP 1.x / 2.x，内置 [skills/vispack/SKILL.md](skills/vispack/SKILL.md) 与 `vispack setup` 一键配置输出。

---

## 实测 Benchmark

以下数据均可运行 `python benchmarks/run_benchmark.py` 在本地 CPU 一键复现：

<p align="center">
  <img src="docs/assets/benchmark_chart.svg" alt="vispack 视觉 Token 节省 Benchmark" width="95%" />
</p>

| 测试场景 | 策略 | 分辨率变化 | Claude 视觉 Token | OpenAI | Qwen-VL | SSIM | CPU 耗时 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 真实 GitHub 网页（auto） | `auto:atlas` | `1024x640 -> 738x600` | **874 → 591 (-32.4%)** | 0.0% | -30.1% | **1.000** | 78 ms |
| 真实 GitHub 网页（query-aware） | `auto:query_atlas` | `1024x640 -> 444x466` | **874 → 276 (-68.4%)** | **-66.7%** | **-67.9%** | **0.989** | 78 ms |
| SaaS 设置页面（1080p） | `auto:atlas` | `1920x1080 -> 804x562` | **1844 → 603 (-67.3%)** | -30.8% | -77.3% | **1.000** | 172 ms |
| 技术文档 / PPT 页面（1080p） | `auto:trim` | `1920x1080 -> 778x483` | **1844 → 502 (-72.8%)** | -61.5% | -81.2% | **1.000** | 169 ms |
| GUI 弹窗视觉差分（真实网页） | `diff:delta` | `1024x640 -> 460x208` | **874 → 128 (-85.4%)** | -66.7% | -83.8% | **1.000** | **29 ms** |
| 5 步浏览器操作轨迹（去重+差分） | `3/5 frames` | `5张 1024x640 -> 3张` | **4370 → 847 (-80.6%)** | -66.7% | -79.6% | **1.000** | 147 ms |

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
vispack compress screenshot.png --query "click Save button" --som --html report.html

# 2. 细粒度检测卡片内部按钮/输入框并输出 WebP
vispack compress screenshot.png --mode som --granularity fine --format webp --print-layout

# 3. 压缩动态 GIF/WebP 录屏或 PDF 文档
vispack recording screen_trace.gif -o ./compressed_trace/

# 4. 一键在自己的截图上横向对比全部压缩模式
vispack benchmark screenshot.png --query "click Save button" --tile-align

# 5. 一键输出 MCP 配置片段
vispack setup --client claude-code
```

---

## 本地测试

```bash
pip install -e ".[dev]"
pytest -v
python benchmarks/run_benchmark.py
```

## 开源协议

MIT License，详见 [LICENSE](LICENSE)。
