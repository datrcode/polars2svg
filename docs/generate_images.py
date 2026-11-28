#!/usr/bin/env python
"""Regenerate the README gallery images in docs/images/.

polars2svg renders to SVG. PyPI does not render SVG in READMEs (and strips it),
so the landing-page gallery needs PNGs. These are a headless Chrome screenshot of
the SVG at 2x device scale, for crisp output; svglib, the golden-image rasterizer
when this was written, silently dropped the plot marks.

Usage:
    .venv/bin/python docs/generate_images.py

The SVGs come from GALLERY in docs/gen_examples.py; this script only rasterizes
them. Each PNG is stamped with the SHA-256 of the SVG it was made from (a PNG text
chunk named by gen_examples.PNG_SOURCE_KEY). tests/test_docs.py re-renders the SVG,
which needs no browser, and fails when the hash no longer matches: the package now
draws something the README's PNG does not show. Re-run this script then.

Requires Google Chrome installed at the macOS default path (edit CHROME below for
other platforms). Chrome's rasterization is stable across runs on one machine, so
re-running on an unchanged SVG reproduces the same pixels.
"""
import os
import re
import subprocess
import tempfile

from PIL import Image, PngImagePlugin

from gen_examples import GALLERY, PNG_SOURCE_KEY, svg_sha256

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
IMAGES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "images")
SCALE = 2


def _svg_dims(svg: str) -> tuple[int, int]:
    w = re.search(r'width="(\d+(?:\.\d+)?)"', svg)
    h = re.search(r'height="(\d+(?:\.\d+)?)"', svg)
    assert w is not None and h is not None, "SVG has no width/height"
    return int(float(w.group(1))), int(float(h.group(1)))


def render_png(svg: str, name: str) -> None:
    """Screenshot `svg` with headless Chrome into docs/images/<name>, stamped with its hash."""
    w, h = _svg_dims(svg)
    html = (
        '<!doctype html><html><head><meta charset="utf-8">'
        '<style>*{margin:0;padding:0}html,body{background:#fff}</style>'
        f"</head><body>{svg}</body></html>"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, dir=IMAGES_DIR) as f:
        f.write(html)
        html_path = f.name
    out = os.path.join(IMAGES_DIR, name)
    try:
        subprocess.run(
            [
                CHROME, "--headless", "--disable-gpu", "--hide-scrollbars",
                f"--force-device-scale-factor={SCALE}",
                f"--window-size={w},{h}",
                "--default-background-color=FFFFFFFF",
                f"--screenshot={out}",
                f"file://{html_path}",
            ],
            check=True,
            capture_output=True,
        )
    finally:
        os.unlink(html_path)

    # Re-save through Pillow to add the hash. Re-encoding changes the file's bytes,
    # never its pixels.
    with Image.open(out) as im:
        im.load()
        info = PngImagePlugin.PngInfo()
        info.add_text(PNG_SOURCE_KEY, svg_sha256(svg))
        im.save(out, pnginfo=info)
    print(f"saved {out} ({w * SCALE}x{h * SCALE})")


def main() -> None:
    os.makedirs(IMAGES_DIR, exist_ok=True)
    for name, maker in GALLERY.items():
        render_png(maker(), name)


if __name__ == "__main__":
    main()
