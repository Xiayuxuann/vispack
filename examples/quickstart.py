"""Quickstart example demonstrating vispack's Python API."""

from pathlib import Path

from PIL import Image, ImageDraw

from vispack import compress_diff, compress_image


def main() -> None:
    out_dir = Path("vispack_demo_out")
    out_dir.mkdir(exist_ok=True)

    # 1. Create a sample 1080p screenshot
    img = Image.new("RGB", (1920, 1080), (245, 247, 250))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 1920, 56], fill=(24, 29, 39))
    d.rectangle([660, 260, 1260, 620], fill=(255, 255, 255), outline=(203, 213, 225), width=2)
    d.rectangle([700, 500, 900, 556], fill=(37, 99, 235))

    # 2. Compress with auto mode + Set-of-Mark annotations
    result = compress_image(img, mode="auto", provider="claude", som=True)
    result.image.save(out_dir / "compressed.png")

    print("Mode:", result.mode)
    print("Size:", result.original_size, "->", result.compressed_size)
    print("Claude savings:", result.token_savings["claude"])
    print("\nCompact Layout:\n" + result.compact_layout)

    # 3. Map a click on the compressed image back to original screen coordinates
    comp_pt = result.map_to_compressed(800, 528)
    if comp_pt is not None:
        orig_pt = result.map_to_original(*comp_pt)
        print(f"\nCoordinate round-trip: (800, 528) -> compressed {comp_pt} -> original {orig_pt}")

    # 4. Multi-step visual diff
    img2 = img.copy()
    ImageDraw.Draw(img2).rectangle([820, 400, 1120, 520], fill=(220, 38, 38))
    delta = compress_diff(img, img2, provider="claude")
    delta.image.save(out_dir / "delta.png")
    print("\nDiff Claude savings:", delta.token_savings["claude"])


if __name__ == "__main__":
    main()
