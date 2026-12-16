"""Clean, self-contained interactive HTML visual inspection report.

Lets developers hover over any pixel on the compressed image and watch the exact
mapped coordinate crosshair move in real time on the original screenshot.
"""

from __future__ import annotations

import html
import json
from typing import TYPE_CHECKING

from PIL import Image

if TYPE_CHECKING:
    from vispack.pipeline import CompressionResult


def render_html_report(orig_img: Image.Image, result: "CompressionResult") -> str:
    """Build a standalone, minimalist light-theme interactive HTML inspection report."""
    from vispack.pipeline import image_to_base64

    orig_b64 = image_to_base64(orig_img, fmt="PNG")
    comp_b64 = image_to_base64(result.image, fmt="PNG")
    manifest = result.to_manifest()
    mapper_json = json.dumps(manifest["coordinate_mapper"])

    claude = result.token_savings["claude"]
    openai = result.token_savings["openai"]
    gemini = result.token_savings["gemini"]
    qwen = result.token_savings["qwen"]
    qual = result.quality.to_dict() if result.quality is not None else None

    region_rows = []
    for r in manifest["regions"]:
        text_preview = html.escape(r.get("text", "") or "-")
        region_rows.append(
            f"<tr>"
            f"<td><code>#{r['id']}</code></td>"
            f"<td>{html.escape(str(r['kind']))}</td>"
            f"<td><code>{r['orig_bbox']}</code></td>"
            f"<td><code>({r['orig_center'][0]}, {r['orig_center'][1]})</code></td>"
            f"<td>{r['edge_density']:.3f}</td>"
            f"<td>{text_preview}</td>"
            f"</tr>"
        )
    rows_html = "\n".join(region_rows) if region_rows else "<tr><td colspan='6'>No regions detected</td></tr>"

    qual_html = ""
    if qual:
        qual_html = f"""
        <div class="stat">
          <div class="label">Visual Fidelity</div>
          <div class="val">SSIM {qual['ssim_score']:.3f} / Edge {qual['edge_preservation_ratio']*100:.1f}%</div>
          <div class="sub">{html.escape(str(qual['text_legibility_grade']))}</div>
        </div>"""

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>vispack inspection report</title>
<style>
  :root {{
    --bg: #ffffff;
    --surface: #f8fafc;
    --border: #e2e8f0;
    --ink: #0f172a;
    --muted: #64748b;
    --accent: #0f766e;
    --marker: #dc2626;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 28px 32px;
    background: var(--bg);
    color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Helvetica, Arial, sans-serif;
    line-height: 1.5;
  }}
  header {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    border-bottom: 1px solid var(--border);
    padding-bottom: 14px;
    margin-bottom: 20px;
  }}
  h1 {{ font-size: 20px; margin: 0; font-weight: 650; letter-spacing: -0.02em; }}
  .meta {{ color: var(--muted); font-size: 13px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .stats {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
    gap: 12px;
    margin-bottom: 22px;
  }}
  .stat {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 12px 14px;
  }}
  .stat .label {{ font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .stat .val {{ font-size: 18px; font-weight: 650; margin-top: 2px; font-variant-numeric: tabular-nums; }}
  .stat .sub {{ font-size: 12px; color: var(--accent); margin-top: 2px; font-family: ui-monospace, monospace; }}
  .viewer-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 18px;
    margin-bottom: 24px;
  }}
  @media (max-width: 960px) {{ .viewer-grid {{ grid-template-columns: 1fr; }} }}
  .pane {{
    border: 1px solid var(--border);
    border-radius: 6px;
    background: var(--surface);
    padding: 12px;
  }}
  .pane-head {{
    display: flex;
    justify-content: space-between;
    font-size: 13px;
    margin-bottom: 8px;
    color: var(--muted);
    font-family: ui-monospace, monospace;
  }}
  .canvas-wrap {{
    position: relative;
    display: inline-block;
    max-width: 100%;
    border: 1px solid var(--border);
    background: #fff;
    line-height: 0;
  }}
  .canvas-wrap img {{ display: block; max-width: 100%; height: auto; }}
  .crosshair {{
    position: absolute;
    width: 16px;
    height: 16px;
    margin: -8px 0 0 -8px;
    border: 2px solid var(--marker);
    border-radius: 50%;
    pointer-events: none;
    display: none;
    box-shadow: 0 0 0 2px rgba(255,255,255,0.9);
  }}
  .coord-bar {{
    margin-top: 8px;
    font-size: 12px;
    font-family: ui-monospace, monospace;
    color: var(--ink);
    background: #fff;
    border: 1px solid var(--border);
    padding: 6px 10px;
    border-radius: 4px;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
  }}
  th, td {{
    text-align: left;
    padding: 8px 10px;
    border-bottom: 1px solid var(--border);
  }}
  th {{ font-size: 12px; color: var(--muted); font-weight: 600; background: var(--surface); }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }}
</style>
</head>
<body>
  <header>
    <h1>vispack &middot; Visual Context Inspection Report</h1>
    <div class="meta">mode={html.escape(result.mode)} &middot; {result.original_size[0]}x{result.original_size[1]} &rarr; {result.compressed_size[0]}x{result.compressed_size[1]}</div>
  </header>

  <section class="stats">
    <div class="stat">
      <div class="label">Claude Vision</div>
      <div class="val">{claude['original_tokens']} &rarr; {claude['compressed_tokens']}</div>
      <div class="sub">-{claude['reduction_pct']}% ({claude['saved_tokens']} saved)</div>
    </div>
    <div class="stat">
      <div class="label">OpenAI GPT-4o/4.1</div>
      <div class="val">{openai['original_tokens']} &rarr; {openai['compressed_tokens']}</div>
      <div class="sub">-{openai['reduction_pct']}% ({openai['saved_tokens']} saved)</div>
    </div>
    <div class="stat">
      <div class="label">Qwen-VL Patches</div>
      <div class="val">{qwen['original_tokens']} &rarr; {qwen['compressed_tokens']}</div>
      <div class="sub">-{qwen['reduction_pct']}% ({qwen['saved_tokens']} saved)</div>
    </div>
    <div class="stat">
      <div class="label">Gemini Vision</div>
      <div class="val">{gemini['original_tokens']} &rarr; {gemini['compressed_tokens']}</div>
      <div class="sub">-{gemini['reduction_pct']}% ({gemini['saved_tokens']} saved)</div>
    </div>
    {qual_html}
  </section>

  <section class="viewer-grid">
    <div class="pane">
      <div class="pane-head">
        <span><strong>Compressed Output</strong> (hover to test coordinate mapping)</span>
        <span>{result.compressed_size[0]}x{result.compressed_size[1]}</span>
      </div>
      <div class="canvas-wrap">
        <img id="compImg" src="data:image/png;base64,{comp_b64}" alt="Compressed" />
        <div id="compDot" class="crosshair"></div>
      </div>
      <div id="coordReadout" class="coord-bar">Hover over the compressed image to inspect live original-screen pixel mapping.</div>
    </div>
    <div class="pane">
      <div class="pane-head">
        <span><strong>Original Screenshot</strong> (mapped click target)</span>
        <span>{result.original_size[0]}x{result.original_size[1]}</span>
      </div>
      <div class="canvas-wrap">
        <img id="origImg" src="data:image/png;base64,{orig_b64}" alt="Original" />
        <div id="origDot" class="crosshair"></div>
      </div>
    </div>
  </section>

  <section>
    <h2 style="font-size:15px;margin:0 0 10px 0;">Detected Semantic Regions ({len(manifest['regions'])})</h2>
    <table>
      <thead>
        <tr><th>ID</th><th>Kind</th><th>Original BBox</th><th>Click Center</th><th>Edge Density</th><th>OCR Text</th></tr>
      </thead>
      <tbody>
        {rows_html}
      </tbody>
    </table>
  </section>

<script>
const MAPPER = {mapper_json};
const compImg = document.getElementById('compImg');
const origImg = document.getElementById('origImg');
const compDot = document.getElementById('compDot');
const origDot = document.getElementById('origDot');
const readout = document.getElementById('coordReadout');

function map1D(val, spans, maxOrig) {{
  for (const s of spans) {{
    if (val >= s.comp_start && val <= s.comp_end) {{
      const cl = Math.max(1, s.comp_end - s.comp_start);
      const ol = Math.max(1, s.orig_end - s.orig_start);
      return Math.max(0, Math.min(maxOrig - 1, Math.round(s.orig_start + ((val - s.comp_start) / cl) * ol)));
    }}
  }}
  return Math.max(0, Math.min(maxOrig - 1, Math.round(val)));
}}

function toOriginal(cx, cy) {{
  const ux = MAPPER.scale_x > 0 ? cx / MAPPER.scale_x : cx;
  const uy = MAPPER.scale_y > 0 ? cy / MAPPER.scale_y : cy;
  if (MAPPER.mode === 'identity') {{
    return [Math.round(ux), Math.round(uy)];
  }}
  if (MAPPER.mode === 'seam_collapse') {{
    return [
      map1D(ux, MAPPER.x_spans, MAPPER.orig_size[0]),
      map1D(uy, MAPPER.y_spans, MAPPER.orig_size[1]),
    ];
  }}
  if (MAPPER.mode === 'atlas') {{
    for (const e of MAPPER.atlas_entries) {{
      const [px1, py1, px2, py2] = e.packed_bbox;
      if (ux >= px1 && ux < px2 && uy >= py1 && uy < py2) {{
        const [ox1, oy1, ox2, oy2] = e.orig_bbox;
        const rx = (ux - px1) / Math.max(1, px2 - px1);
        const ry = (uy - py1) / Math.max(1, py2 - py1);
        return [Math.round(ox1 + rx * (ox2 - ox1)), Math.round(oy1 + ry * (oy2 - oy1)), e.id];
      }}
    }}
    return null;
  }}
  return null;
}}

compImg.addEventListener('mousemove', (ev) => {{
  const rect = compImg.getBoundingClientRect();
  const relX = (ev.clientX - rect.left) / rect.width;
  const relY = (ev.clientY - rect.top) / rect.height;
  const cx = relX * MAPPER.comp_size[0];
  const cy = relY * MAPPER.comp_size[1];

  compDot.style.display = 'block';
  compDot.style.left = (relX * 100) + '%';
  compDot.style.top = (relY * 100) + '%';

  const mapped = toOriginal(cx, cy);
  if (mapped) {{
    const [ox, oy, rid] = mapped;
    origDot.style.display = 'block';
    origDot.style.left = ((ox / MAPPER.orig_size[0]) * 100) + '%';
    origDot.style.top = ((oy / MAPPER.orig_size[1]) * 100) + '%';
    readout.textContent = `Compressed (${{Math.round(cx)}}, ${{Math.round(cy)}}) -> Original (${{ox}}, ${{oy}})` + (rid ? ` [Region #${{rid}}]` : '');
  }} else {{
    origDot.style.display = 'none';
    readout.textContent = `Compressed (${{Math.round(cx)}}, ${{Math.round(cy)}}) -> Atlas padding (no region)`;
  }}
}});

compImg.addEventListener('mouseleave', () => {{
  compDot.style.display = 'none';
  origDot.style.display = 'none';
}});
</script>
</body>
</html>
"""
