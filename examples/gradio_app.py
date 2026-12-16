"""Gradio interactive playground for vispack (ready for local launch or HuggingFace Spaces).

Run locally:
    pip install -e ".[demo]"
    python examples/gradio_app.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

from PIL import Image

from vispack import compress_image

SAMPLES_DIR = Path(__file__).resolve().parent / "samples"


def run_vispack(
    image: Optional[Image.Image],
    mode: str,
    provider: str,
    granularity: str,
    query: str,
    som: bool,
    salience: bool,
    tile_align: bool,
):
    if image is None:
        return None, "Upload a screenshot or pick a sample below.", ""

    t0 = time.perf_counter()
    res = compress_image(
        image,
        mode=mode,  # type: ignore[arg-type]
        provider=provider,  # type: ignore[arg-type]
        granularity=granularity,  # type: ignore[arg-type]
        query=query.strip() or None,
        som=som,
        salience_scaling=salience,
        tile_align=tile_align,
    )
    ms = (time.perf_counter() - t0) * 1000.0
    p = res.token_savings[provider]
    qual = res.quality

    summary_lines = [
        f"### Strategy: `{res.mode}`  ({ms:.1f} ms on CPU)",
        f"- **Resolution**: `{res.original_size[0]}x{res.original_size[1]}` -> `{res.compressed_size[0]}x{res.compressed_size[1]}`",
        f"- **{provider.upper()} Vision Tokens**: `{p['original_tokens']}` -> `{p['compressed_tokens']}` (**-{p['reduction_pct']}%**, saved `{p['saved_tokens']}` tokens | ~`${p['saved_usd_per_1k_steps']:.2f}` / 1k steps)",
    ]
    if qual is not None:
        summary_lines.append(
            f"- **Visual Fidelity**: `SSIM {qual.ssim_score:.3f}` | `Edge Preservation {qual.edge_preservation_ratio*100:.1f}%` ({qual.text_legibility_grade})"
        )
    summary_lines.append("\n#### All Providers\n```json\n" + json.dumps(res.token_savings, indent=2) + "\n```")
    return res.image, "\n".join(summary_lines), res.compact_layout


def build_demo():
    import gradio as gr  # type: ignore

    sample_files = [
        str(p)
        for p in (
            SAMPLES_DIR / "python_docs.png",
            SAMPLES_DIR / "wikipedia_computer_vision.png",
        )
        if p.exists()
    ]

    with gr.Blocks(title="vispack — Visual Context Compressor") as demo:
        gr.Markdown(
            "# vispack — Visual Context Compressor\n"
            "Upload any screenshot to test CV whitespace collapse, 2D ROI atlas packing, "
            "Set-of-Mark UI grounding, and NLP query-aware salience compression.\n"
            "Created by [@Xiayuxuann](https://github.com/Xiayuxuann/vispack)."
        )
        with gr.Row():
            with gr.Column(scale=1):
                inp_img = gr.Image(type="pil", label="Input Screenshot")
                mode = gr.Dropdown(["auto", "trim", "atlas", "som", "adaptive"], value="auto", label="Mode")
                provider = gr.Dropdown(["claude", "openai", "gemini", "qwen"], value="claude", label="Target VLM Provider")
                granularity = gr.Radio(["coarse", "fine"], value="coarse", label="UI Region Granularity")
                query = gr.Textbox(placeholder="e.g. click search bar or navigation", label="Optional NLP Query Intent")
                with gr.Row():
                    som = gr.Checkbox(value=True, label="Set-of-Mark Tags")
                    salience = gr.Checkbox(value=False, label="Salience Atlas")
                    tile_align = gr.Checkbox(value=False, label="Tile Snap")
                run_btn = gr.Button("Compress Visual Context", variant="primary")

            with gr.Column(scale=1):
                out_img = gr.Image(type="pil", label="Compressed Output")
                out_stats = gr.Markdown(label="Token & Quality Report")
                out_layout = gr.Code(label="Compact NLP Layout Manifest", language="markdown")

        run_btn.click(
            fn=run_vispack,
            inputs=[inp_img, mode, provider, granularity, query, som, salience, tile_align],
            outputs=[out_img, out_stats, out_layout],
        )

        if sample_files:
            gr.Examples(
                examples=[[f, "auto", "claude", "coarse", "click search bar", True, False, False] for f in sample_files],
                inputs=[inp_img, mode, provider, granularity, query, som, salience, tile_align],
            )
    return demo


if __name__ == "__main__":
    build_demo().launch()
