"""Render the README figures with your Blender.

    python -m flora.gallery                  # everything
    python -m flora.gallery --only park_full # just the high-detail park images

docs/gallery.png          the eight benchmark species: full detail (top row) and low-poly (bottom row)
docs/gallery_new.png      the flora 0.7 trees and shrubs, the same way
docs/gallery_grass_hedge.png  the flora 0.7 grasses, bamboo and hedges
docs/seasons.png          maple, cherry, apple and lilac in the four seasons
docs/park.png             an aerial view of 400 low-poly plants (mixed species, seeds, sizes)
docs/park_full.png        the same park, plant for plant, at full detail
docs/park_full_close.png  a closer view: 36 full-detail plants
"""

from __future__ import annotations

import argparse

import glob
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .blender_runner import BlenderRunner
from .spec import BENCH_SPECIES, PRESETS, preset
from .stress import layout

DOCS = Path(__file__).resolve().parent.parent / "docs"


def _font(size: int):
    for pattern in ("/usr/share/fonts/**/DejaVuSans.ttf", "/usr/share/fonts/**/LiberationSans-Regular.ttf",
                    "/Library/Fonts/Arial.ttf", "C:/Windows/Fonts/arial.ttf"):
        hits = glob.glob(pattern, recursive=True)
        if hits:
            return ImageFont.truetype(hits[0], size)
    return ImageFont.load_default()


def _on_white(path: str) -> Image.Image:
    im = Image.open(path).convert("RGBA")
    bg = Image.new("RGBA", im.size, "white")
    bg.alpha_composite(im)
    return bg.convert("RGB")


def _crop(im: Image.Image, pad: int = 10) -> Image.Image:
    box = im.convert("L").point(lambda v: 255 if v < 250 else 0).getbbox()
    if not box:
        return im
    return im.crop((max(box[0] - pad, 0), max(box[1] - pad, 0), min(box[2] + pad, im.width), min(box[3] + pad, im.height)))


def park(runner, detail: str, n: int, name: str, resolution: int = 1400) -> Path:
    """An aerial view of n plants on a jittered grid; the same seed gives the same park at any detail."""
    meshes, instances = layout(n, 2, detail, seed=7, spacing=7.0)
    res = runner.render_scene(meshes, instances, views=("aerial",), resolution=resolution, run_id=f"gallery_{name}")
    out = DOCS / f"{name}.png"
    _crop(_on_white(res.renders["aerial"]), pad=20).save(out, optimize=True)
    faces = res.stats.get("faces_in_scene")
    print(f"wrote {out}" + (f" ({faces:,} faces)" if faces else ""))
    return out


def _row(runner, specs):
    res = runner.render_many(specs, views=("three_quarter",), resolution=600)
    bad = [r for r in res if isinstance(r, Exception)]
    if bad:
        raise SystemExit(f"render failed: {bad[0]}")
    return [_crop(_on_white(r.renders["three_quarter"])) for r in res]


def _sheet(rows, row_labels, names, path, cell_h=300):
    """A labelled grid of plant renders, each scaled to the same height."""
    font, small = _font(22), _font(18)
    tiles = [[t.resize((max(1, int(t.width * cell_h / t.height)), cell_h), Image.LANCZOS) for t in row] for row in rows]
    cell_w = max(t.width for row in tiles for t in row) + 10
    W, H = cell_w * len(names) + 140, (cell_h + 50) * len(rows) + 20
    sheet = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(sheet)
    for r, (label, row) in enumerate(zip(row_labels, tiles)):
        y = 10 + r * (cell_h + 50)
        d.text((10, y + cell_h // 2), label, fill=(60, 60, 60), font=small)
        for c, (name, t) in enumerate(zip(names, row)):
            x = 140 + c * cell_w + (cell_w - t.width) // 2
            sheet.paste(t, (x, y))
            tw = d.textlength(name, font=font)
            d.text((140 + c * cell_w + (cell_w - tw) / 2, y + cell_h + 8), name, fill=(40, 40, 40), font=font)
    sheet.save(path, optimize=True)
    print(f"wrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Render the README figures")
    ap.add_argument("--only", choices=["gallery", "species", "seasons", "park", "park_full"], help="render one set of figures")
    args = ap.parse_args()
    DOCS.mkdir(exist_ok=True)
    runner = BlenderRunner(Path("workspace"))
    if args.only in (None, "park"):
        park(runner, "lowpoly", 400, "park")
    if args.only in (None, "park_full"):
        park(runner, "full", 400, "park_full")
        park(runner, "full", 36, "park_full_close")
    if args.only in (None, "species"):      # the flora 0.7 presets
        new = [n for n in PRESETS if n not in BENCH_SPECIES]
        groups = {"gallery_new.png": [n for n in new if PRESETS[n]["archetype"] not in ("grass", "bamboo", "hedge")],
                  "gallery_grass_hedge.png": [n for n in new if PRESETS[n]["archetype"] in ("grass", "bamboo", "hedge")]}
        for fname, names in groups.items():
            rows = [_row(runner, [preset(n, detail=d) for n in names]) for d in ("full", "lowpoly")]
            _sheet(rows, ("Full detail", "Low-poly"), names, DOCS / fname)
    if args.only in (None, "seasons"):
        seasons = ("spring", "summer", "autumn", "winter")
        names = ("maple", "cherry", "apple", "lilac")
        rows = [_row(runner, [preset(n, season=se) for n in names]) for se in seasons]
        _sheet(rows, seasons, names, DOCS / "seasons.png")
    if args.only not in (None, "gallery"):
        return
    names = list(BENCH_SPECIES)
    rows = [_row(runner, [preset(n, detail=d) for n in names]) for d in ("full", "lowpoly")]
    _sheet(rows, ("Full detail", "Low-poly"), names, DOCS / "gallery.png")


if __name__ == "__main__":
    main()
