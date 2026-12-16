---
name: vispack
description: Compress screenshots, GUI traces, PDFs, and screen recordings before feeding them into multimodal or coding agents. Use whenever inspecting high-resolution UI screenshots, multi-step browser/desktop workflows, or visual bug reports to cut vision tokens by 50-91% while preserving exact click coordinates.
---

# vispack — Visual Context Compression Skill

Follow this progressive **"Glance -> Zoom -> Act"** workflow whenever working with screenshots or visual UI tasks:

## 1. Glance (Compress before full-res inspection)
- Prefer calling the `compress_visual_context` MCP tool (or `vispack compress <path> --mode auto --som`) instead of reading raw 1080p/4K screenshots directly.
- For GUI clicking tasks where you need buttons and input fields labeled individually, pass `granularity="fine"` and `mode="som"`.
- For sparse desktop/web screens with large empty margins, keep `mode="auto"` (automatically picks whitespace collapse or 2D ROI atlas packing).

## 2. Diff consecutive steps
- In multi-step browser or desktop automation, **never resend full screenshots** when only a modal, toast, or pane changed.
- Call `diff_screenshots(prev_image_path, curr_image_path)` to inspect only the changed delta regions (typically 85-91% fewer vision tokens).

## 3. Zoom on demand
- If fine text inside region `#k` needs full-resolution verification, call `inspect_region(handle_id, region_id=k)` to crop only that exact region from the original image.

## 4. Map clicks back to original screen pixels
- Before executing a mouse click on coordinates read from a compressed/packed image, always call `map_coordinates(handle_id, x, y)` (or use `orig_center` from the compact layout manifest) so clicks land on the exact original screen pixels.
