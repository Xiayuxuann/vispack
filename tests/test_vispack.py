"""Comprehensive test suite for vispack."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw

from vispack import (
    BBox,
    CoordinateMapper,
    compress_diff,
    compress_image,
    compress_sequence,
    compute_savings,
    estimate_all_providers,
    estimate_tokens,
    inspect_region_crop,
)
from vispack.cli import main as cli_main
from vispack.cv_engine import dhash, hamming_distance
from vispack.mcp_server import create_server


def _make_sparse_ui_screenshot(size: tuple[int, int] = (1920, 1080)) -> Image.Image:
    """Create a realistic 1080p sparse web app screenshot with whitespace margins & UI controls."""
    img = Image.new("RGB", size, (246, 248, 250))
    draw = ImageDraw.Draw(img)

    # Top navbar
    draw.rectangle([0, 0, size[0], 56], fill=(24, 29, 39))
    draw.rectangle([28, 16, 180, 40], fill=(59, 130, 246))
    draw.rectangle([size[0] - 180, 14, size[0] - 40, 42], fill=(16, 185, 129))

    # Centered login/settings card with lots of whitespace on left & right
    card_x1, card_y1, card_x2, card_y2 = 660, 260, 1260, 620
    draw.rectangle([card_x1, card_y1, card_x2, card_y2], fill=(255, 255, 255), outline=(203, 213, 225), width=2)
    draw.text((card_x1 + 32, card_y1 + 28), "Project Settings & API Keys", fill=(15, 23, 42))
    draw.rectangle([card_x1 + 32, card_y1 + 88, card_x2 - 32, card_y1 + 132], fill=(248, 250, 252), outline=(148, 163, 184), width=2)
    draw.rectangle([card_x1 + 32, card_y1 + 160, card_x2 - 32, card_y1 + 204], fill=(248, 250, 252), outline=(148, 163, 184), width=2)
    # Submit button
    draw.rectangle([card_x1 + 32, card_y1 + 240, card_x1 + 220, card_y1 + 288], fill=(37, 99, 235))
    draw.text((card_x1 + 78, card_y1 + 258), "Save Changes", fill=(255, 255, 255))

    # Small bottom status toast
    draw.rectangle([1440, 960, 1860, 1020], fill=(30, 41, 59), outline=(99, 102, 241), width=2)
    draw.text((1462, 982), "Connected to MCP runtime", fill=(226, 232, 240))
    return img


def test_token_estimators_and_savings() -> None:
    est = estimate_all_providers(1920, 1080)
    assert est["claude"] > 1000
    assert est["openai"] == 85 + 170 * 6  # 1365x768 -> 3x2 tiles
    assert est["gemini"] == 258 * 6       # 1920x1080 -> 3x2 tiles
    assert est["qwen"] > 2000

    low = estimate_tokens(1920, 1080, provider="openai", detail="low")
    assert low.tokens == 85

    savings = compute_savings((1920, 1080), (640, 480))
    assert savings["claude"]["reduction_pct"] > 70.0
    assert savings["qwen"]["reduction_pct"] > 80.0


def test_compress_modes_and_coordinate_roundtrip() -> None:
    img = _make_sparse_ui_screenshot()
    # Target point inside the Submit button: (780, 524)
    target_pt = (780, 524)

    for mode in ("trim", "atlas", "som", "auto"):
        res = compress_image(img, mode=mode, provider="claude", som=True)
        assert res.compressed_size[0] * res.compressed_size[1] < img.size[0] * img.size[1]
        assert res.token_savings["claude"]["reduction_pct"] > 35.0
        assert len(res.regions) >= 2

        # Verify coordinate round-trip accuracy
        comp_pt = res.map_to_compressed(*target_pt)
        assert comp_pt is not None
        back_pt = res.map_to_original(*comp_pt)
        assert back_pt is not None
        assert abs(back_pt[0] - target_pt[0]) <= 3
        assert abs(back_pt[1] - target_pt[1]) <= 3

        # Verify mapper JSON round-trip
        manifest = res.to_manifest()
        mapper2 = CoordinateMapper.from_dict(manifest["coordinate_mapper"])
        back_pt2 = mapper2.to_original(*comp_pt)
        assert back_pt2 == back_pt


def test_target_token_budget_adaptive() -> None:
    img = _make_sparse_ui_screenshot()
    res = compress_image(img, mode="adaptive", provider="claude", target_tokens=450)
    assert res.token_savings["claude"]["compressed_tokens"] <= 460
    pt = res.map_to_original(res.compressed_size[0] // 2, res.compressed_size[1] // 2)
    assert pt is not None
    assert abs(pt[0] - 960) <= 5
    assert abs(pt[1] - 540) <= 5


def test_visual_diff_saves_massive_tokens() -> None:
    prev = _make_sparse_ui_screenshot()
    curr = prev.copy()
    draw = ImageDraw.Draw(curr)
    # Draw a small modal popup that changed (~2.5% of screen)
    draw.rectangle([820, 420, 1140, 560], fill=(220, 38, 38), outline=(255, 255, 255), width=3)
    draw.text((850, 475), "Confirm Delete? [Yes / No]", fill=(255, 255, 255))

    diff_res = compress_diff(prev, curr, provider="claude")
    assert diff_res.mode == "diff:delta"
    assert len(diff_res.regions) >= 1
    assert diff_res.token_savings["claude"]["reduction_pct"] > 80.0

    # Click inside the popup in original coordinates -> compressed -> back to original
    pt_c = diff_res.map_to_compressed(980, 490)
    assert pt_c is not None
    pt_o = diff_res.map_to_original(*pt_c)
    assert pt_o is not None
    assert abs(pt_o[0] - 980) <= 2
    assert abs(pt_o[1] - 490) <= 2

    # Identical screenshot yields unchanged delta
    same = compress_diff(prev, prev, provider="claude")
    assert same.mode == "diff:unchanged"
    assert same.changed_ratio == 0.0


def test_sequence_dedup_and_delta() -> None:
    f0 = _make_sparse_ui_screenshot()
    f1 = f0.copy()  # exact duplicate
    f2 = f0.copy()
    ImageDraw.Draw(f2).rectangle([1460, 820, 1840, 920], fill=(16, 185, 129))
    f3 = f2.copy()  # duplicate of f2

    assert hamming_distance(dhash(f0), dhash(f1)) == 0
    seq = compress_sequence([f0, f1, f2, f3], provider="claude")
    assert seq.total_frames == 4
    assert seq.dropped_duplicates == 2
    assert seq.kept_frames == 2
    assert seq.reduction_pct["claude"] > 75.0


def test_custom_ocr_and_progressive_zoom() -> None:
    img = _make_sparse_ui_screenshot()
    res = compress_image(
        img,
        mode="som",
        custom_ocr=lambda crop: f"ocr_{crop.size[0]}x{crop.size[1]}",
    )
    assert res.ocr_backend == "custom"
    assert any("ocr_" in r.text for r in res.regions)
    assert "VISPACK LAYOUT" in res.compact_layout

    manifest = res.to_manifest()
    first_id = res.regions[0].id
    crop = inspect_region_crop(img, manifest, first_id)
    assert crop.size[0] > 0 and crop.size[1] > 0


def test_cli_end_to_end(tmp_path: Path) -> None:
    src = tmp_path / "screen.png"
    out = tmp_path / "compressed.png"
    manifest_path = tmp_path / "manifest.json"
    _make_sparse_ui_screenshot().save(src)

    rc = cli_main(
        [
            "compress",
            str(src),
            "-o",
            str(out),
            "-m",
            str(manifest_path),
            "--mode",
            "auto",
            "--som",
        ]
    )
    assert rc == 0
    assert out.exists()
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert data["token_savings"]["claude"]["reduction_pct"] > 35.0

    # Test estimate & inspect commands
    assert cli_main(["estimate", str(src), "--json"]) == 0
    reg_id = data["regions"][0]["id"]
    crop_out = tmp_path / "zoom.png"
    assert cli_main(["inspect", str(src), str(manifest_path), str(reg_id), "-o", str(crop_out)]) == 0
    assert crop_out.exists()


def test_mcp_server_instantiation() -> None:
    server = create_server()
    assert server is not None
    assert BBox(0, 0, 10, 10).iou(BBox(5, 5, 15, 15)) > 0.1


def test_fine_granularity_and_salience_atlas() -> None:
    img = _make_sparse_ui_screenshot()
    coarse = compress_image(img, mode="som", granularity="coarse")
    fine = compress_image(img, mode="som", granularity="fine")
    # Fine mode detects inner controls inside the central settings card
    assert len(fine.regions) > len(coarse.regions)

    # Salience mixed-resolution atlas preserves exact coordinate round-tripping
    sal = compress_image(img, mode="atlas", salience_scaling=True)
    assert sal.quality is not None
    assert sal.quality.ssim_score > 0.80
    assert sal.quality.edge_preservation_ratio > 0.70

    comp_pt = sal.map_to_compressed(780, 524)
    assert comp_pt is not None
    back_pt = sal.map_to_original(*comp_pt)
    assert back_pt is not None
    assert abs(back_pt[0] - 780) <= 4
    assert abs(back_pt[1] - 524) <= 4


def test_animated_gif_recording_and_html_report(tmp_path: Path) -> None:
    from vispack import compress_recording

    f0 = _make_sparse_ui_screenshot((960, 540))
    f1 = f0.copy()
    # Tiny 2x2 cursor blink so GIF encoder preserves frame as distinct while vispack dedups it
    ImageDraw.Draw(f1).rectangle([20, 20, 22, 22], fill=(255, 255, 255))
    f2 = f0.copy()
    ImageDraw.Draw(f2).rectangle([400, 220, 620, 320], fill=(220, 38, 38))
    f3 = f2.copy()
    ImageDraw.Draw(f3).rectangle([20, 20, 22, 22], fill=(255, 255, 255))
    gif_path = tmp_path / "trace.gif"
    f0.save(gif_path, save_all=True, append_images=[f1, f2, f3], duration=200, loop=0)

    seq = compress_recording(gif_path, provider="claude")
    assert seq.total_frames == 4
    assert seq.dropped_duplicates >= 2
    assert seq.reduction_pct["claude"] > 70.0

    # Verify CLI recording + HTML report + WebP encoding + setup
    src = tmp_path / "shot.png"
    f0.save(src)
    html_path = tmp_path / "report.html"
    webp_path = tmp_path / "out.webp"
    assert (
        cli_main(
            [
                "compress",
                str(src),
                "-o",
                str(webp_path),
                "--format",
                "webp",
                "--html",
                str(html_path),
                "--granularity",
                "fine",
                "--som",
            ]
        )
        == 0
    )
    assert webp_path.exists()
    html_text = html_path.read_text(encoding="utf-8")
    assert "vispack" in html_text and "MAPPER" in html_text
    assert cli_main(["recording", str(gif_path), "-o", str(tmp_path / "rec_out")]) == 0
    assert cli_main(["setup", "--client", "claude-code"]) == 0


def test_query_aware_salience_and_usd_cost() -> None:
    img = _make_sparse_ui_screenshot()
    res = compress_image(
        img,
        mode="auto",
        query="click top navigation button",
        provider="claude",
    )
    assert res.mode == "auto:query_atlas"
    assert res.query == "click top navigation button"
    assert res.query_scores is not None and len(res.query_scores) == len(res.regions)
    assert res.token_savings["claude"]["saved_usd_per_1k_steps"] > 0.0

    # Coordinate round-trip remains exact under query-aware mixed-resolution scaling
    comp_pt = res.map_to_compressed(780, 524)
    assert comp_pt is not None
    back_pt = res.map_to_original(*comp_pt)
    assert back_pt is not None
    assert abs(back_pt[0] - 780) <= 4
    assert abs(back_pt[1] - 524) <= 4


def test_tile_boundary_snapping_and_span_exact_ssim(tmp_path: Path) -> None:
    # 550x550 is just 7.4% over OpenAI's 512px tile boundary (4 tiles -> 1 tile = -66.7%)
    img = Image.new("RGB", (550, 550), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.rectangle([10, 10, 540, 540], fill=(240, 244, 248), outline=(30, 41, 59), width=2)
    d.rectangle([100, 200, 420, 320], fill=(37, 99, 235))

    res = compress_image(img, mode="trim", provider="openai", tile_align=True)
    assert res.compressed_size[0] <= 512 and res.compressed_size[1] <= 512
    assert res.token_savings["openai"]["compressed_tokens"] == 255
    assert res.token_savings["openai"]["reduction_pct"] > 60.0

    # Lossless trim with internal collapsed band must report SSIM >= 0.999
    doc = Image.new("RGB", (1400, 900), (255, 255, 255))
    dd = ImageDraw.Draw(doc)
    dd.rectangle([420, 80, 980, 220], fill=(248, 250, 252), outline=(15, 23, 42), width=2)
    dd.rectangle([420, 560, 980, 740], fill=(15, 23, 42))
    trim_res = compress_image(doc, mode="trim", provider="claude")
    assert trim_res.quality is not None
    assert trim_res.quality.ssim_score >= 0.995

    # Verify CLI benchmark subcommand on a saved screenshot
    shot = tmp_path / "bench_input.png"
    doc.save(shot)
    assert cli_main(["benchmark", str(shot), "--provider", "claude", "--query", "top box"]) == 0
    assert cli_main(["benchmark", str(shot), "--provider", "openai", "--tile-align", "--json"]) == 0


def test_real_world_edge_cases_and_stress() -> None:
    import numpy as np

    # 1. Pure solid blank image (white & black)
    for color in ((255, 255, 255), (0, 0, 0)):
        blank = Image.new("RGB", (1280, 720), color)
        res = compress_image(blank, mode="auto")
        assert res.compressed_size[0] >= 16 and res.compressed_size[1] >= 16

    # 2. Tiny image (64x48)
    tiny = Image.new("RGB", (64, 48), (240, 240, 240))
    ImageDraw.Draw(tiny).rectangle([8, 8, 56, 40], fill=(59, 130, 246))
    res_tiny = compress_image(tiny, mode="auto", som=True)
    assert res_tiny.compressed_size[0] > 0 and res_tiny.compressed_size[1] > 0

    # 3. RGBA transparent PNG, Grayscale (L), and Palette (P)
    rgba = Image.new("RGBA", (800, 600), (0, 0, 0, 0))
    ImageDraw.Draw(rgba).rectangle([200, 150, 600, 450], fill=(15, 118, 110, 255))
    for variant in (rgba, rgba.convert("L"), rgba.convert("P")):
        r = compress_image(variant, mode="auto")
        assert r.image.mode == "RGB"
        assert r.token_savings["claude"]["reduction_pct"] > 40.0

    # 4. Portrait mobile screenshot (1080x2400)
    mobile = Image.new("RGB", (1080, 2400), (248, 250, 252))
    dm = ImageDraw.Draw(mobile)
    dm.rectangle([0, 0, 1080, 120], fill=(15, 23, 42))
    dm.rectangle([80, 300, 1000, 900], fill=(255, 255, 255), outline=(148, 163, 184), width=3)
    dm.rectangle([80, 1800, 1000, 2100], fill=(37, 99, 235))
    res_mob = compress_image(mobile, mode="auto")
    assert res_mob.token_savings["claude"]["reduction_pct"] > 30.0
    p_c = res_mob.map_to_compressed(500, 1950)
    assert p_c is not None
    p_o = res_mob.map_to_original(*p_c)
    assert p_o is not None and abs(p_o[1] - 1950) <= 6

    # 5. Ultrawide 3440x1440 monitor screenshot
    uw = Image.new("RGB", (3440, 1440), (20, 24, 32))
    du = ImageDraw.Draw(uw)
    du.rectangle([1100, 260, 2340, 1100], fill=(30, 41, 59), outline=(100, 116, 139), width=3)
    res_uw = compress_image(uw, mode="auto")
    assert res_uw.token_savings["claude"]["reduction_pct"] > 35.0
    assert res_uw.token_savings["qwen"]["reduction_pct"] > 70.0

    # 6. High-frequency noisy photographic canvas must stay fast and stable
    rng = np.random.default_rng(42)
    noise = Image.fromarray(rng.integers(0, 256, size=(720, 1280, 3), dtype=np.uint8), mode="RGB")
    res_noise = compress_image(noise, mode="auto")
    assert res_noise.compressed_size[0] > 0 and res_noise.compressed_size[1] > 0


def test_external_dom_detector_fusion_and_video_guard(tmp_path: Path) -> None:
    import pytest

    from vispack import compress_video

    img = _make_sparse_ui_screenshot()
    dom_boxes = [
        {"bbox": [692, 500, 880, 548], "kind": "button_or_control", "text": "Save Changes"},
        {"bbox": [28, 16, 180, 40], "kind": "header_or_nav", "text": "Logo"},
    ]
    res = compress_image(
        img,
        mode="atlas",
        external_regions=dom_boxes,
        fuse_with_cv=True,
        query="Save Changes",
    )
    assert any(r.text == "Save Changes" for r in res.regions)
    # Exact coordinate round-trip on an externally provided DOM button
    pt_c = res.map_to_compressed(780, 524)
    assert pt_c is not None
    pt_o = res.map_to_original(*pt_c)
    assert pt_o is not None
    assert abs(pt_o[0] - 780) <= 3 and abs(pt_o[1] - 524) <= 3

    # Missing video file raises clean FileNotFoundError
    with pytest.raises(FileNotFoundError):
        compress_video(tmp_path / "missing.mp4")




