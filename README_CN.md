<div align="center">

# vispack

**面向多模态与 GUI Agent 的视觉上下文压缩器 & MCP Server**

*将视觉 Token 消耗降低 **55% – 91%**，同时保持界面文字清晰与点击坐标 100% 精准映射。*

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![MCP Compatible](https://img.shields.io/badge/MCP-1.x%20%26%202.x-8b5cf6.svg)](https://modelcontextprotocol.io/)
[![Zero Cloud Telemetry](https://img.shields.io/badge/telemetry-zero-10b981.svg)](#)

[English](README.md) · [简体中文](README_CN.md)

</div>

---

## 为什么需要 `vispack`？

多模态 Agent、浏览器自动化和 GUI Agent 往往把 **70%～90% 的视觉 Token 浪费在空白边距、纯色背景、宽大稀疏的导航栏以及连续步骤中未发生变化的画面上**。直接发送原始 1080p/4K 截图不仅费钱、拖慢首字延迟，还会因为 VLM 内部强行缩放而导致小字模糊、坐标定位漂移。

**`vispack`** 是一个本地优先、纯 CPU 极速运行的 Python 工具库、CLI 与 **标准 MCP Server**，仅依赖 NumPy + Pillow（零重型 GPU 依赖），在图片进入大模型上下文之前完成视觉压缩与结构化标注，并支持**双向精确像素坐标映射**：

<p align="center">
  <img src="docs/assets/demo_comparison.png" alt="vispack 压缩对比演示" width="100%" />
</p>

- **空白与冗余带折叠（`trim`）**：自动检测深色/浅色主题背景，裁去四周留白并折叠内部大块纯色空白带。
- **2D ROI 图集紧凑拼包（`atlas`）**：基于梯度能量与连通域提取高信息密度 UI 区块，自动切分宽大稀疏的顶部导航栏/侧边栏，用 2D 货架装箱算法拼成极致紧凑的图集。
- **Set-of-Mark 视觉锚点标注（`som`）**：在区域上绘制高对比度编号标签（`#1`、`#2`…），同步输出精简 NLP 布局清单（如 `#3 [button_or_control] @(1825,28)`），大幅提升定位准确率。
- **多步视觉差分（`diff`）与序列去重（`sequence`）**：对连续操作截图执行 dHash 去重并只提取变化区域（如弹窗、局部刷新），视觉 Token 可直降 **85% – 91%**。
- **渐进式“先总览 → 按需高清放大 → 精准点击”工作流（MCP）**：先发送压缩总览，需要看清小字时调用 `inspect_region` 裁剪原图高清局部，再通过 `map_coordinates` 将点击坐标精准还原回原始屏幕像素。
- **多厂商视觉 Token 精确核算**：内置 **Claude Vision、OpenAI GPT-4o/4.1、Google Gemini、Qwen-VL** 官方分块/Patch 计费公式。

---

## 实测 Benchmark

以下数据均可运行 `python benchmarks/run_benchmark.py` 在本地 CPU 一键复现：

<p align="center">
  <img src="docs/assets/benchmark_chart.png" alt="vispack Benchmark 柱状图" width="90%" />
</p>

| 测试场景 | 压缩策略 | 分辨率变化 | Claude 视觉 Token | OpenAI 节省 | Qwen-VL 节省 | CPU 耗时 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| SaaS 网页设置页 (1080p) | `auto:atlas` | `1920x1080 -> 844x742` | **1844 → 835 (-54.7%)** | -30.8% | -68.9% | 206 ms |
| 数据分析大屏 (1080p) | `auto:atlas+adaptive` | `1920x1080 -> 1033x869` | **1844 → 1197 (-35.1%)** | -30.8% | -56.0% | 248 ms |
| 技术文档 / PPT 页面 (1080p) | `auto:trim` | `1920x1080 -> 698x457` | **1844 → 426 (-76.9%)** | -61.5% | -84.1% | 186 ms |
| GUI 连续步骤弹窗 Diff | `diff:delta` | `1920x1080 -> 538x238` | **1844 → 171 (-90.7%)** | -61.5% | -93.2% | 81 ms |
| 5 步 Agent 操作轨迹 (去重+差分) | `3/5 frames` | `5张 1080p -> 3张紧凑图` | **9220 → 1177 (-87.2%)** | -70.8% | -91.1% | 619 ms |

---

## 快速开始

### 安装

```bash
# 核心库 + CLI（仅需 NumPy 与 Pillow）
pip install -e .

# 启用 MCP Server 支持（适配 Claude Code / Cursor / Codex / Antigravity 等）
pip install -e ".[mcp]"

# 可选：启用本地 RapidOCR 文字提取融合
pip install -e ".[all]"
```

### 命令行使用

```bash
# 1. 自动压缩截图 + Set-of-Mark 标注 + 输出布局清单
vispack compress screenshot.png -o compact.png -m manifest.json --som --print-layout

# 2. 对比连续两张截图，只打包变化区域
vispack diff step_1.png step_2.png -o delta.png

# 3. 批量去重并差分压缩整个截图轨迹目录
vispack sequence ./agent_trace/ -o ./compressed_trace/

# 4. 渐进式高清放大：从原图裁剪指定编号 #4 的无损区域
vispack inspect screenshot.png manifest.json 4 -o zoom_4.png

# 5. 查看单张图片在各主流大模型的视觉 Token 消耗
vispack estimate screenshot.png
```

### 接入 MCP Server

在 Claude Code、Cursor、Antigravity 等客户端的 MCP 配置文件中添加：

```json
{
  "mcpServers": {
    "vispack": {
      "command": "vispack-mcp"
    }
  }
}
```

暴露的 5 个标准工具：
- `compress_visual_context`：压缩图片并返回压缩图、紧凑布局清单、Token 节省统计与 `handle_id`
- `diff_screenshots`：对比前后两步截图，仅返回变化区域图集
- `inspect_region`：按 `region_id` 从原图裁剪高清局部（按需放大）
- `map_coordinates`：将压缩图上的 `(x, y)` 精准还原为原始屏幕像素坐标
- `estimate_vision_tokens`：提前核算图片在 Claude / OpenAI / Gemini / Qwen-VL 下的视觉 Token

---

## 本地测试与复现

```bash
pip install -e ".[dev]"
pytest -v
python benchmarks/run_benchmark.py
```

## 开源协议

MIT License，详见 [LICENSE](LICENSE)。
