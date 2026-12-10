"""Measurements of a plant in a front-view image, so agents compare numbers instead of guessing.

Plants are random: two individuals of one species never match pixel for pixel. These
measurements describe the parts that stay stable across seeds (see the seed study in
tests and the README): the crown's outline, proportions, density and colours.

All lengths are fractions of the plant's height in the image (scale-free); heights are
fractions from the ground (0) to the top (1).

    measure(image)               -> dict of measurements (+ readable summary)
    compare(render, target, ...) -> crown-envelope IoU, feature similarity, overlay image, notes
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

BANDS = 10
# Calibration constants, measured on Blender (Workbench) renders of all eight presets:
# foliage renders at this fraction of its specified colour, per channel ...
RENDER_GAIN = np.array([0.665, 0.623, 0.743])
# ... and the trunk measured just above the ground is this fraction of its specified diameter.
TRUNK_GAIN = 0.82


# ------------------------------------------------------------------ loading
def load(path: str | Path, size: tuple[int, int] | None = None):
    img = Image.open(path).convert("RGBA")
    if size is not None and img.size != size:
        img = img.resize(size, Image.NEAREST)
    a = np.asarray(img).astype(np.float32) / 255.0
    rgb = a[..., :3]
    if a[..., 3].min() < 0.99:
        plant = a[..., 3] > 0.5
    else:  # opaque image: anything clearly darker than a white background
        plant = rgb.min(axis=-1) < 0.92
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    foliage = plant & (g > r + 0.02) & (g >= b - 0.01)
    wood = plant & ~foliage
    return rgb, plant, foliage, wood


def _bbox(mask):
    ys, xs = np.nonzero(mask)
    return xs.min(), xs.max() + 1, ys.min(), ys.max() + 1


def envelope(mask: np.ndarray) -> np.ndarray:
    """The crown's filled outline: close small gaps between leaves, then fill holes."""
    if not mask.any():
        return mask
    x0, x1, y0, y1 = _bbox(mask)
    r = max(2, int(0.025 * max(x1 - x0, y1 - y0)))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disk = (xx ** 2 + yy ** 2) <= r * r
    closed = ndimage.binary_closing(np.pad(mask, r + 1), structure=disk)[r + 1:-r - 1, r + 1:-r - 1]
    return ndimage.binary_fill_holes(closed)


def _row_widths(mask, y0, y1, H):
    """Robust width of a mask per image row (5th-95th percentile of filled columns), / plant height."""
    out = np.zeros(y1 - y0)
    for k, y in enumerate(range(y0, y1)):
        xs = np.nonzero(mask[y])[0]
        if xs.size >= 2:
            lo, hi = np.percentile(xs, [5, 95])
            out[k] = (hi - lo + 1) / H
    return out  # index 0 = top row


def _hex(rgb) -> str:
    c = np.clip(np.round(np.asarray(rgb) * 255), 0, 255).astype(int)
    return "#{:02x}{:02x}{:02x}".format(*c)


# ------------------------------------------------------------------ measure
def measure(path: str | Path) -> dict:
    rgb, plant, foliage, wood = load(path)
    if not plant.any():
        return {"empty": True, "summary": "No plant found in the image."}
    x0, x1, y0, y1 = _bbox(plant)
    H, W = y1 - y0, x1 - x0
    env = envelope(plant)

    # crown outline: envelope width per height band, bottom -> top
    rows = _row_widths(env, y0, y1, H)[::-1]          # index 0 = ground
    edges = np.linspace(0, H, BANDS + 1).astype(int)
    profile = [float(rows[edges[k]:max(edges[k + 1], edges[k] + 1)].max()) for k in range(BANDS)]

    # where the foliage starts, ends and is widest
    frows = ndimage.uniform_filter1d(_row_widths(foliage, y0, y1, H)[::-1], size=max(3, H // 40))
    crown_base = crown_top = widest_at = None
    if frows.max() > 0:
        on = np.nonzero(frows >= 0.2 * frows.max())[0]
        crown_base, crown_top = on[0] / H, (on[-1] + 1) / H
        widest_at = (int(np.argmax(frows)) / H - crown_base) / max(crown_top - crown_base, 1e-6)

    # density: how much of the crown's outline is actually filled
    fenv = envelope(foliage) if foliage.any() else env
    density = float(plant[fenv].mean()) if fenv.any() else 0.0
    foliage_share = float(foliage.sum() / plant.sum())

    # foliage below the middle of the crown (high for weeping trees and shrubs)
    low_share = None
    if crown_base is not None and foliage.any():
        fy = np.nonzero(foliage)[0]
        z = (y1 - fy) / H
        mid = (crown_base + crown_top) / 2
        low_share = float((z < mid).mean())

    # trunk: wood width just above the ground, if the trunk is visible there
    base_rows = slice(int(y1 - 0.05 * H), y1)
    trunk_width = stems = lean_deg = None
    wood_base = wood[base_rows]
    if wood_base.any() and wood_base.sum() >= 0.6 * plant[base_rows].sum():
        widths = [np.ptp(np.nonzero(r)[0]) + 1 for r in wood_base if r.any()]
        trunk_width = float(np.median(widths) / H)
        stems = int(ndimage.label(wood[y1 - max(2, int(0.02 * H)):y1].any(axis=0))[1])
        # lean: trunk centre near the ground vs just below the crown (branches excluded)
        top = (crown_base or 0.0) * 0.85
        if stems == 1 and top > 0.15:
            lo = wood[int(y1 - 0.08 * H):y1]
            hi = wood[int(y1 - top * H):int(y1 - (top - 0.06) * H)]
            if lo.any() and hi.any():
                dx = np.nonzero(hi)[1].mean() - np.nonzero(lo)[1].mean()
                lean_deg = float(np.degrees(np.arctan2(abs(dx), (top - 0.07) * H)))

    leaf_rgb = np.median(rgb[foliage], axis=0) if foliage.any() else None
    wood_rgb = np.median(rgb[wood], axis=0) if wood.any() else None
    m = {
        "empty": False,
        "aspect": round(W / H, 3),                         # width / height ~ crown_width_ratio
        "profile": [round(v, 3) for v in profile],         # outline width per height band, ground -> top
        "crown_base": None if crown_base is None else round(float(crown_base), 3),   # ~ trunk_ratio
        "crown_top": None if crown_top is None else round(float(crown_top), 3),
        "widest_at": None if widest_at is None else round(float(widest_at), 3),       # 0 crown base, 1 top
        "density": round(density, 3),
        "foliage_share": round(foliage_share, 3),
        "low_foliage_share": None if low_share is None else round(low_share, 3),
        "trunk_width": None if trunk_width is None else round(trunk_width, 4),       # visible width / height
        "trunk_radius_ratio_estimate": None if trunk_width is None else round(trunk_width / TRUNK_GAIN / 2, 4),  # ~ trunk_radius / height
        "stems_at_ground": stems,
        "lean_deg": None if lean_deg is None else round(lean_deg, 1),
        "foliage_color_rendered": None if leaf_rgb is None else _hex(leaf_rgb),
        "foliage_color_estimate": None if leaf_rgb is None else _hex(np.clip(leaf_rgb / RENDER_GAIN, 0, 1)),
        "wood_color_rendered": None if wood_rgb is None else _hex(wood_rgb),
        "_leaf_rgb": None if leaf_rgb is None else [round(float(v), 4) for v in leaf_rgb],
    }
    m["summary"] = describe(m)
    return m


def describe(m: dict) -> str:
    if m.get("empty"):
        return "No plant found in the image."
    shape = ", ".join(f"{w:.2f}" for w in m["profile"])
    lines = [
        f"Width / height: {m['aspect']:.2f}.",
        f"Outline width per tenth of the height (ground to top, as fractions of the height): {shape}.",
    ]
    if m["crown_base"] is not None:
        lines.append(f"Foliage from {m['crown_base']:.0%} to {m['crown_top']:.0%} of the height; widest at "
                     f"{m['widest_at']:.0%} of the way up the crown.")
    lines.append(f"Crown density (filled share of the crown outline): {m['density']:.2f}; "
                 f"foliage below mid-crown: {m['low_foliage_share'] if m['low_foliage_share'] is not None else 'n/a'}.")
    if m["trunk_width"] is not None:
        lines.append(f"Trunk width at the ground: {m['trunk_width']:.3f} of the height (estimated trunk_radius / height: "
                     f"{m['trunk_radius_ratio_estimate']:.4f}); stems at the ground: "
                     f"{m['stems_at_ground']}; lean: {m['lean_deg'] if m['lean_deg'] is not None else 'n/a'} deg.")
    else:
        lines.append("Trunk hidden by foliage at the ground.")
    if m["foliage_color_rendered"]:
        lines.append(f"Foliage colour: rendered {m['foliage_color_rendered']}, estimated spec colour "
                     f"{m['foliage_color_estimate']}. Wood colour (rendered): {m['wood_color_rendered']}.")
    return "\n".join(lines)


# ------------------------------------------------------------------ compare
WEIGHTS = {"profile": 3.0, "aspect": 1.5, "crown_base": 2.0, "density": 1.5, "color": 2.0, "low": 1.0, "trunk": 1.0}


def feature_distance(a: dict, b: dict) -> dict:
    """Per-feature distances between two measurement dicts (0 = identical); 'total' is weighted."""
    d = {
        "profile": float(np.mean(np.abs(np.array(a["profile"]) - np.array(b["profile"])))) / max(np.mean(b["profile"]), 0.05),
        "aspect": abs(a["aspect"] - b["aspect"]) / max(b["aspect"], 0.05),
        "density": abs(a["density"] - b["density"]),
    }
    d["crown_base"] = abs((a["crown_base"] or 0) - (b["crown_base"] or 0)) if (a["crown_base"] is not None) == (b["crown_base"] is not None) else 0.5
    d["low"] = abs((a["low_foliage_share"] or 0) - (b["low_foliage_share"] or 0))
    if a["_leaf_rgb"] and b["_leaf_rgb"]:
        d["color"] = float(np.linalg.norm(np.array(a["_leaf_rgb"]) - np.array(b["_leaf_rgb"]))) * 4
    else:
        d["color"] = 0.0 if a["_leaf_rgb"] == b["_leaf_rgb"] else 1.0
    if a["trunk_width"] is not None and b["trunk_width"] is not None:
        d["trunk"] = abs(a["trunk_width"] - b["trunk_width"]) / max(b["trunk_width"], 0.005)
    else:
        d["trunk"] = 0.0 if (a["trunk_width"] is None) == (b["trunk_width"] is None) else 0.3
    d["total"] = sum(WEIGHTS[k] * min(d[k], 1.0) for k in WEIGHTS) / sum(WEIGHTS.values())
    return {k: round(v, 4) for k, v in d.items()}


def envelope_iou(a_path, b_path) -> float:
    with Image.open(a_path) as im:
        size = im.size
    ea, eb = envelope(load(a_path)[1]), envelope(load(b_path, size)[1])
    union = (ea | eb).sum()
    return float((ea & eb).sum() / union) if union else 1.0


def similarity(iou: float, dist_total: float) -> float:
    """Combined score in [0, 1]: half crown-envelope overlap, half feature agreement."""
    return round(0.5 * iou + 0.5 * max(0.0, 1.0 - dist_total), 4)


def compare(render_path, target_path, overlay_path=None, target_measure: dict | None = None) -> dict:
    mr, mt = measure(render_path), target_measure or measure(target_path)
    if mr.get("empty") or mt.get("empty"):
        return {"iou": 0.0, "score": 0.0, "distances": {}, "notes": ["one of the images contains no plant"]}
    iou = envelope_iou(render_path, target_path)
    dist = feature_distance(mr, mt)
    if overlay_path is not None:
        with Image.open(render_path) as im:
            size = im.size
        er, et = envelope(load(render_path)[1]), envelope(load(target_path, size)[1])
        over = np.full(er.shape + (3,), 255, np.uint8)
        over[er & et] = (170, 170, 170)
        over[et & ~er] = (220, 40, 40)
        over[er & ~et] = (40, 90, 220)
        Image.fromarray(over).save(overlay_path)
    return {"iou": round(iou, 4), "feature_distance": dist["total"], "score": similarity(iou, dist["total"]),
            "distances": dist, "notes": notes(mr, mt), "overlay": None if overlay_path is None else str(overlay_path),
            "render": {k: v for k, v in mr.items() if not k.startswith("_")},
            "target": {k: v for k, v in mt.items() if not k.startswith("_")}}


def notes(r: dict, t: dict) -> list[str]:
    """Plain-language differences, largest first, for the critic agent."""
    out = []
    rel = (r["aspect"] - t["aspect"]) / t["aspect"]
    if abs(rel) > 0.08:
        out.append((abs(rel), f"Overall width/height {r['aspect']:.2f} vs target {t['aspect']:.2f}: the plant is "
                               f"{'too wide or too short' if rel > 0 else 'too narrow or too tall'} by {abs(rel):.0%}."))
    pr, pt = np.array(r["profile"]), np.array(t["profile"])
    for name, sl in (("lower third", slice(0, 3)), ("middle", slice(3, 7)), ("upper third", slice(7, 10))):
        a, b = pr[sl].mean(), pt[sl].mean()
        if b > 0.02 and abs(a - b) / b > 0.15:
            out.append((abs(a - b) / b, f"Outline in the {name} of the height is {'wider' if a > b else 'narrower'} "
                                        f"than the target by {abs(a - b) / b:.0%}."))
    if r["crown_base"] is not None and t["crown_base"] is not None and abs(r["crown_base"] - t["crown_base"]) > 0.05:
        out.append((abs(r["crown_base"] - t["crown_base"]) * 3,
                    f"Foliage starts at {r['crown_base']:.0%} of the height vs {t['crown_base']:.0%} in the target "
                    f"({'more' if r['crown_base'] > t['crown_base'] else 'less'} bare trunk)."))
    # widest_at is not used for notes: the seed study shows it varies as much between seeds of one
    # species as between species (ratio 1.1), so differences in it are noise.
    if abs(r["density"] - t["density"]) > 0.08:
        out.append((abs(r["density"] - t["density"]) * 3,
                    f"Crown density {r['density']:.2f} vs target {t['density']:.2f}: foliage is "
                    f"{'denser' if r['density'] > t['density'] else 'sparser'}."))
    if r["low_foliage_share"] is not None and t["low_foliage_share"] is not None and abs(r["low_foliage_share"] - t["low_foliage_share"]) > 0.12:
        out.append((abs(r["low_foliage_share"] - t["low_foliage_share"]) * 2,
                    f"Foliage below mid-crown {r['low_foliage_share']:.2f} vs target {t['low_foliage_share']:.2f} "
                    f"({'more drooping' if r['low_foliage_share'] > t['low_foliage_share'] else 'less drooping'} than the target)."))
    if r["_leaf_rgb"] and t["_leaf_rgb"]:
        dc = np.array(r["_leaf_rgb"]) - np.array(t["_leaf_rgb"])
        if np.linalg.norm(dc) > 0.05:
            out.append((float(np.linalg.norm(dc)) * 4, f"Foliage colour {r['foliage_color_rendered']} vs target "
                                                       f"{t['foliage_color_rendered']} (rendered); target estimate {t['foliage_color_estimate']}."))
    if r["trunk_width"] is not None and t["trunk_width"] is not None:
        tr = (r["trunk_width"] - t["trunk_width"]) / t["trunk_width"]
        if abs(tr) > 0.25:
            out.append((abs(tr) / 2, f"Trunk is {'thicker' if tr > 0 else 'thinner'} than the target by {abs(tr):.0%}."))
    if (r["stems_at_ground"] or 1) != (t["stems_at_ground"] or 1) and t["stems_at_ground"]:
        out.append((0.5, f"{r['stems_at_ground']} stem(s) at the ground vs {t['stems_at_ground']} in the target."))
    return [text for _, text in sorted(out, key=lambda p: -p[0])] or ["No measurable difference above the noise level."]
