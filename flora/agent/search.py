"""Candidate generators for render-and-test search over plant parameters.

Vision models are good at saying "this is a weeping broadleaf"; they are poor at telling a spherical
from a hemispherical crown or picking a gravitropism of -0.4 vs -0.8. The search renders the
alternatives (averaged over seeds, so randomness cannot pick the winner) and keeps the best.
"""

from __future__ import annotations

import copy

from ..spec import LEAF_TYPE_OF, foliage_of, merge, structure_of, template_foliage, validate_spec

CROWN_SHAPES = ("spherical", "hemispherical", "conical", "columnar", "tapered_columnar", "flame", "inverse_conical")


def _valid(spec: dict) -> dict | None:
    parsed, _ = validate_spec(spec)
    return parsed.model_dump(mode="json") if parsed is not None else None


SWITCHABLE = ("broadleaf", "conifer", "palm", "shrub")


def structure_candidates(spec: dict, lock_archetype: bool = False) -> list[tuple[str, dict]]:
    """Other crown shapes, other archetypes (with that archetype's typical foliage, unless locked), and width +-12%."""
    out = []
    for shape in CROWN_SHAPES:
        if shape != spec["crown_shape"] and spec["archetype"] not in ("palm", "grass", "hedge"):
            c = _valid({**spec, "crown_shape": shape})
            if c:
                out.append((f"crown_shape {spec['crown_shape']} -> {shape}", c))
    # the archetype search switches among the four original kinds only (as in the benchmark studies); grass,
    # bamboo and hedges are chosen by the planner, and need their own foliage or a hedge block
    for arch in ([] if lock_archetype else SWITCHABLE):
        if arch == spec["archetype"]:
            continue
        tf = template_foliage(arch)
        st = structure_of(spec)
        st.update({"archetype": arch, "leaf_type": LEAF_TYPE_OF.get(arch, "broad"), "hedge": None})
        if arch in ("conifer", "palm"):
            st["stems"] = 1
        if arch == "shrub":
            st["trunk_ratio"] = min(st["trunk_ratio"], 0.25)
            st["stems"] = max(st["stems"], 4)
        if arch == "conifer":
            st["crown_shape"] = "conical"
        tf = {**tf, "leaf_color": foliage_of(spec)["leaf_color"], "bark_color": spec["bark_color"]}
        c = _valid(merge(st, tf, spec))
        if c:
            out.append((f"archetype {spec['archetype']} -> {arch}", c))
    for f in (0.88, 1.12):
        c = _valid({**spec, "crown_width_ratio": round(spec["crown_width_ratio"] * f, 3)})
        if c:
            out.append((f"crown_width_ratio x{f}", c))
    return out


def foliage_candidates(spec: dict) -> list[tuple[str, dict]]:
    """Drooping, density, leaf size and branch-count alternatives."""
    out = []

    def add(label, mutate):
        s = copy.deepcopy(spec)
        mutate(s)
        c = _valid(s)
        if c and c != spec:
            out.append((label, c))

    for g in (-0.85, -0.4, 0.0, 0.35):
        if abs(g - spec["gravitropism"]) > 0.15:
            add(f"gravitropism {spec['gravitropism']} -> {g}", lambda s, g=g: s.__setitem__("gravitropism", g))
    for d in (-0.2, 0.2):
        nd = round(min(max(spec["leaves"]["density"] + d, 0.05), 1.0), 2)
        add(f"leaf density {spec['leaves']['density']} -> {nd}", lambda s, nd=nd: s["leaves"].__setitem__("density", nd))
    for f in (0.6, 1.6):
        ns = round(min(max(spec["leaves"]["size"] * f, 0.01), 6.0), 3)
        add(f"leaf size {spec['leaves']['size']} -> {ns}", lambda s, ns=ns: s["leaves"].__setitem__("size", ns))
    if spec["levels"]:
        for f in (0.6, 1.5):
            n0 = spec["levels"][0]["children"]
            nc = max(1, min(60, round(n0 * f)))
            add(f"level-1 branches {n0} -> {nc}", lambda s, nc=nc: s["levels"][0].__setitem__("children", nc))
        for dc in (-25, 25):
            c0 = spec["levels"][0]["curve"]
            nc = max(-90, min(90, c0 + dc))
            add(f"level-1 curve {c0} -> {nc}", lambda s, nc=nc: s["levels"][0].__setitem__("curve", nc))
    return out


def calibrate(spec: dict, measured: dict, target: dict) -> tuple[dict, list[str]]:
    """One fixed-point step: correct width and bare-trunk fraction by the measured error of the
    current reconstruction (rendered over seeds) against the target."""
    out, notes = dict(spec), []
    if measured.get("aspect") and target.get("aspect"):
        f = target["aspect"] / measured["aspect"]
        if abs(f - 1) > 0.04:
            new = round(min(max(spec["crown_width_ratio"] * f, 0.05), 2.0), 3)
            notes.append(f"crown_width_ratio {spec['crown_width_ratio']} -> {new} (measured {measured['aspect']:.2f} vs target {target['aspect']:.2f})")
            out["crown_width_ratio"] = new
    if (measured.get("crown_base") is not None and target.get("crown_base") is not None
            and spec["archetype"] != "palm" and target["crown_base"] > 0.03):
        d = target["crown_base"] - measured["crown_base"]
        if abs(d) > 0.03:
            cap = 0.3 if spec["archetype"] == "shrub" else 0.9
            new = round(min(max(spec["trunk_ratio"] + d, 0.0), cap), 3)
            notes.append(f"trunk_ratio {spec['trunk_ratio']} -> {new} (foliage starts at {measured['crown_base']:.2f} vs target {target['crown_base']:.2f})")
            out["trunk_ratio"] = new
    valid = _valid(out)
    return (valid, notes) if valid else (spec, [])
