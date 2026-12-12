"""Quick software preview of plant geometry, without Blender (painter's algorithm, flat shading).

Used for tests and fast checks; Blender renders are the real output.

    python -m flora.preview maple out.png
"""

from __future__ import annotations

import math
import sys

from PIL import Image, ImageDraw

from .geometry import _newell, build_plant
from .season import role_colors

COLORS_DEFAULT = {"bark": "#5b4636", "leaf": "#4f7f2f", "leaf_alt": "#6b9a3c"}


def _hex(c: str) -> tuple[int, int, int]:
    c = c.lstrip("#")
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def render(g, colors: dict[str, str], size: int = 512, view: str = "front", bg=(255, 255, 255, 0)) -> Image.Image:
    if view == "front":
        proj = lambda v: (v[0], v[2]); depth = lambda v: v[1]
    else:  # three-quarter: rotate 35 deg about z, tilt 15 deg
        a, e = math.radians(35), math.radians(15)
        def proj(v):
            x = v[0] * math.cos(a) - v[1] * math.sin(a)
            y = v[0] * math.sin(a) + v[1] * math.cos(a)
            return (x, v[2] * math.cos(e) - y * math.sin(e))
        depth = lambda v: v[0] * math.sin(a) + v[1] * math.cos(a)
    pts2 = [proj(v) for v in g.verts]
    xs, zs = [p[0] for p in pts2], [p[1] for p in pts2]
    span = max(max(xs) - min(xs), max(zs) - min(zs)) or 1.0
    sc = 0.9 * size / span
    ox = size / 2 - (max(xs) + min(xs)) / 2 * sc
    oz = size / 2 + (max(zs) + min(zs)) / 2 * sc
    img = Image.new("RGBA", (size, size), bg)
    d = ImageDraw.Draw(img)
    light = (0.4, -0.6, 0.7)
    order = sorted(range(len(g.faces)), key=lambda i: -sum(depth(g.verts[j]) for j in g.faces[i]) / len(g.faces[i]))
    for i in order:
        f = g.faces[i]
        pts = [g.verts[j] for j in f]
        n = _newell(pts)
        ln = math.sqrt(sum(c * c for c in n)) or 1.0
        k = 0.55 + 0.45 * abs(sum(n[q] * light[q] for q in range(3)) / ln)
        base = _hex(colors[g.roles[g.face_materials[i]]])
        col = tuple(min(255, int(c * k)) for c in base) + (255,)
        d.polygon([(ox + pts2[j][0] * sc, oz - pts2[j][1] * sc) for j in f], fill=col)
    return img


def colors_of(spec: dict) -> dict[str, str]:
    """Flat colour per material role, in the plant's season (flower and fruit only when they show)."""
    return role_colors(spec)


def main() -> None:
    from .spec import preset
    name, out = sys.argv[1], sys.argv[2]
    spec = preset(name).payload()
    g, _ = build_plant(spec)
    render(g, colors_of(spec)).save(out)


if __name__ == "__main__":
    main()
