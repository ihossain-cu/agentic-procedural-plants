"""Plant UVs and materials: optional, deterministic, and with no effect on the geometry."""

import importlib.util
import json
import math
import random
from pathlib import Path

import pytest

from flora.benchmark import sample_target
from flora.export import raw_mesh
from flora.geometry import MATERIALS, build_plant
from flora.materials import BARK, BARK_STYLES, bark_style
from flora.spec import PRESETS, PlantSpec, preset, validate_spec

DATA = Path(__file__).parent / "data"
SPECS = [preset(n, detail=d) for n in PRESETS for d in ("full", "lowpoly")]
VARIETIES = [sample_target(random.Random(k), n) for k in range(2) for n in PRESETS]


@pytest.mark.parametrize("path", sorted(DATA.glob("*_spec.json")), ids=lambda p: p.name)
def test_fixture_payloads_unchanged(path):
    spec = PlantSpec.model_validate(json.loads(path.read_text()))
    assert spec.bark is None and "bark" not in spec.payload()


@pytest.mark.parametrize("spec", SPECS[:6])
def test_raw_mesh_default_is_flat(spec):
    m = raw_mesh(spec)
    assert "uvs" not in m and all(set(e) == {"role", "color"} for e in m["materials"])


@pytest.mark.parametrize("spec", SPECS + VARIETIES, ids=lambda s: f"{s.archetype.value}-{s.detail.value}")
def test_uvs_change_no_geometry_and_are_well_formed(spec):
    p = spec.payload()
    a, _ = build_plant(p)
    b, _ = build_plant(p, uvs=True)
    assert a.verts == b.verts and a.faces == b.faces and a.face_materials == b.face_materials
    assert len(b.uvs) == len(b.faces)
    reach = max(math.sqrt(x * x + y * y + z * z) for x, y, z in b.verts) + 1.0
    for f, uv, k in zip(b.faces, b.uvs, b.face_materials):
        assert len(uv) == len(f)
        for u, v in uv:
            assert math.isfinite(u) and math.isfinite(v)
            assert abs(u) <= reach and abs(v) <= reach
    if spec.detail.value == "full":           # leaf cards use their own 0-1 space
        for (kind, v0, v1, f0, f1) in b.parts:
            if kind == "card":
                assert all(0 <= c <= 1 for uv in b.uvs[f0:f1] for p in uv for c in p)


def test_bark_uvs_run_along_the_stem():
    """v on the trunk grows with height and u wraps the base circumference."""
    spec = preset("oak").payload()
    g, _ = build_plant(spec, uvs=True)
    kind, v0, v1, f0, f1 = g.parts[0]
    assert kind == "tube"
    vs = [v for uv in g.uvs[f0:f1] for _, v in uv]
    us = [u for uv in g.uvs[f0:f1] for u, _ in uv]
    assert max(vs) >= 0.5 * spec["height"] * spec["trunk_ratio"]
    assert max(us) == pytest.approx(2 * math.pi * spec["trunk_radius"], rel=0.02)


def test_textured_raw_mesh_and_determinism():
    spec = preset("birch", bark="peeling", detail="lowpoly")
    a, b = raw_mesh(spec), raw_mesh(spec)
    assert a == b and "uvs" in a
    flat = raw_mesh(spec.model_copy(update={"bark": None}))
    assert flat["verts"] == a["verts"] and flat["faces"] == a["faces"]
    pats = {m["role"]: m["pbr"]["pattern"] for m in a["materials"]}
    assert pats == {"bark": "bark", "leaf": "leaf", "leaf_alt": "leaf"}
    assert a["materials"][0]["pbr"]["style"] == "peeling"
    assert raw_mesh(preset("oak", detail="lowpoly"), textured=True)["materials"][0]["pbr"]["style"] == "furrowed"


def test_bark_defaults_by_kind():
    assert bark_style(preset("palm").payload()) == "ringed"
    assert bark_style(preset("pine").payload()) == "plated"
    assert bark_style(preset("birch").payload()) == "peeling"
    assert bark_style(preset("shrub").payload()) == "smooth"
    assert bark_style(preset("oak").payload()) == "furrowed"
    assert set(BARK) == set(BARK_STYLES)


def test_bark_validation_message():
    spec, errs = validate_spec({**preset("oak").model_dump(mode="json"), "bark": "scaly"})
    assert spec is None and any(e.startswith("bark") for e in errs)


def test_lowpoly_budget_unchanged():
    for n in PRESETS:
        assert len(raw_mesh(preset(n, detail="lowpoly"), textured=True)["faces"]) <= 2000


def test_blender_module_matches_and_builds():
    bpy = pytest.importorskip("bpy")
    path = Path(__file__).resolve().parent.parent / "blender" / "pbr_materials.py"
    spec = importlib.util.spec_from_file_location("pbr_materials", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mats = mod.Materials()
    for style in BARK_STYLES:
        payload = preset("oak", bark=style).payload()
        from flora.materials import pbr_for
        for role, color in (("bark", "#5b4636"), ("leaf", "#4f7f2f")):
            mats.get(role, color, pbr_for(role, color, payload))
    assert mats.get("bark", "#5b4636").node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value == pytest.approx(0.9)
    assert MATERIALS == ("bark", "leaf", "leaf_alt")
