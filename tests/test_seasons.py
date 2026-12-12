"""Seasons, leaf outlines, flowers, fruit and the flora 0.7 presets."""

import hashlib
import json
import math
from pathlib import Path

import pytest

from flora.benchmark import sample_targets
from flora.export import raw_mesh
from flora.geometry import LEAF_OUTLINES, MATERIALS, _newell, build_plant
from flora.season import role_colors, seasonal
from flora.spec import BENCH_SPECIES, PRESETS, foliage_of, merge, preset, structure_of, validate_spec

NEW = [n for n in PRESETS if n not in BENCH_SPECIES]
SEASONS = [None, "spring", "summer", "autumn", "winter"]
GOLDEN = json.loads((Path(__file__).parent / "data" / "golden_hashes.json").read_text())


def _h(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


# ------------------------------------------------------------- backward compatibility
@pytest.mark.parametrize("name", BENCH_SPECIES)
def test_existing_presets_are_unchanged(name):
    """Raw meshes of the eight original presets (full, lowpoly, flat, textured) hash as they did in flora 0.6."""
    for d in ("full", "lowpoly"):
        for tex in (False, True):
            assert _h(raw_mesh(preset(name, detail=d), textured=tex)) == GOLDEN[f"{name}/{d}/{'tex' if tex else 'flat'}"]


def test_benchmark_targets_are_unchanged():
    targets = sample_targets(16, seed=0)
    assert _h([[sp, s.payload()] for sp, s in targets]) == GOLDEN["targets"]
    assert {sp for sp, _ in sample_targets(40, seed=1)} == set(BENCH_SPECIES)


def test_payload_omits_unset_features():
    p = preset("maple").payload()
    assert not {"season", "flowers", "fruit"} & p.keys()
    assert not {"shape", "evergreen", "autumn_color"} & p["leaves"].keys()
    assert seasonal(p) is p


# ------------------------------------------------------------------------- seasons
def _bark_faces(g):
    k = g.roles.index("bark")
    return [tuple(g.verts[i] for i in f) for f, m in zip(g.faces, g.face_materials) if m == k]


@pytest.mark.parametrize("name", ["maple", "apple", "lilac"])
def test_winter_is_bare_with_the_same_branches(name):
    summer, _ = build_plant(preset(name).payload())
    winter, stats = build_plant(preset(name, season="winter").payload())
    assert set(winter.face_materials) == {0}
    assert _bark_faces(winter) == _bark_faces(summer)
    assert stats["leaves"] == stats["clumps"] == 0


@pytest.mark.parametrize("name", ["pine", "palm", "olive", "cypress", "groundcover"])
def test_evergreens_keep_their_leaves(name):
    base = build_plant(preset(name).payload())[0]
    for season in ("winter", "autumn", "spring"):
        g = build_plant(preset(name, season=season).payload())[0]
        assert g.face_materials.count(1) + g.face_materials.count(2) == base.face_materials.count(1) + base.face_materials.count(2)


def test_autumn_colours():
    c = role_colors(preset("maple", season="autumn").payload())
    assert c["leaf"] != preset("maple").leaves.color
    r, g, b = (int(c["leaf"][i:i + 2], 16) for i in (1, 3, 5))
    assert r > g > b                                    # maple red-orange
    assert preset("maple").leaves.autumn_color is None  # the preset itself is untouched
    assert role_colors(preset("pine", season="autumn").payload())["leaf"] == preset("pine").leaves.color


def test_flowers_and_fruit_show_in_their_season():
    shown = {s: build_plant(preset("apple", season=s).payload())[0].roles[3:] for s in SEASONS}
    assert shown == {None: ["fruit"], "spring": ["flower"], "summer": ["fruit"], "autumn": ["fruit"], "winter": []}
    assert build_plant(preset("hydrangea").payload())[0].roles[3:] == ["flower"]


def test_flowers_do_not_move_the_leaves():
    """Flowers and fruit use their own random streams: removing them leaves every leaf card where it was."""
    with_f, _ = build_plant(preset("hydrangea").payload())                 # summer flowers
    without, _ = build_plant(preset("hydrangea", flowers=None).payload())
    assert len(with_f.faces) > len(without.faces)
    leaves = lambda g: [tuple(g.verts[i] for i in f) for f, m in zip(g.faces, g.face_materials) if m in (1, 2)]
    assert leaves(with_f) == leaves(without)
    fruit, _ = build_plant(preset("apple", detail="lowpoly").payload())
    bare, _ = build_plant(preset("apple", detail="lowpoly", fruit=None).payload())
    assert leaves(fruit) == leaves(bare)


@pytest.mark.parametrize("season", SEASONS)
@pytest.mark.parametrize("name", NEW)
def test_new_presets_are_valid_meshes(name, season):
    for detail in ("full", "lowpoly"):
        spec = preset(name, season=season, detail=detail)
        m = raw_mesh(spec, textured=True)
        assert [x["role"] for x in m["materials"]][:3] == list(MATERIALS)
        assert max(m["face_materials"]) < len(m["materials"])
        assert all(len(f) >= 3 and len(set(f)) == len(f) for f in m["faces"])
        assert all(math.isfinite(c) for v in m["verts"] for c in v)
        assert all(math.hypot(*_newell([m["verts"][i] for i in f])) > 1e-12 for f in m["faces"])
        assert len(m["uvs"]) == len(m["faces"]) and all(len(u) == len(f) for u, f in zip(m["uvs"], m["faces"]))
        assert min(v[2] for v in m["verts"]) > -0.5
        if detail == "lowpoly":
            assert len(m["faces"]) <= 2000
        assert m == raw_mesh(spec, textured=True)                # deterministic


def test_textured_card_uvs_are_in_range():
    m = raw_mesh(preset("cherry", season="spring"), textured=True)
    roles = [x["role"] for x in m["materials"]]
    for uv, k in zip(m["uvs"], m["face_materials"]):
        if roles[k] in ("leaf", "leaf_alt", "flower"):
            assert all(-1e-6 <= c <= 1 + 1e-6 for p in uv for c in p)
    pbr = {x["role"]: x["pbr"]["pattern"] for x in m["materials"]}
    assert pbr["flower"] == "leaf"


# -------------------------------------------------------------------- leaf outlines
def _segments_cross(a, b, c, d):
    def orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    return orient(a, b, c) * orient(a, b, d) < 0 and orient(c, d, a) * orient(c, d, b) < 0


@pytest.mark.parametrize("shape", sorted(LEAF_OUTLINES))
def test_leaf_outlines_are_simple_polygons(shape):
    left = list(LEAF_OUTLINES[shape])
    poly = [(0.0, 0.0)] + left + [(1.0, 0.0)] + [(t, -h) for t, h in reversed(left)]
    n = len(poly)
    for i in range(n):
        for j in range(i + 2, n):
            if (j + 1) % n == i:
                continue
            assert not _segments_cross(poly[i], poly[(i + 1) % n], poly[j], poly[(j + 1) % n])
    g, _ = build_plant(preset("maple", leaves={**preset("maple").leaves.model_dump(), "shape": shape}).payload())
    corners = {len(f) for f, m in zip(g.faces, g.face_materials) if m in (1, 2)}
    assert corners == {2 * len(left) + 2}


def test_leaf_shape_keeps_the_layout():
    """A leaf outline changes the cards, not where they are: the same number of cards, the same bark."""
    a, sa = build_plant(preset("oak").payload())
    b, sb = build_plant(preset("oak", leaves={**preset("oak").leaves.model_dump(), "shape": "lobed"}).payload())
    assert sa == sb and len(a.faces) == len(b.faces) and _bark_faces(a) == _bark_faces(b)


# ---------------------------------------------------------------------- validation
def test_validation_messages():
    pine = preset("pine").model_dump(mode="json")
    _, errs = validate_spec({**pine, "leaves": {**pine["leaves"], "shape": "ovate"}})
    assert any("broad leaves only" in e for e in errs)
    _, errs = validate_spec({**pine, "fruit": {"density": 0.5}})
    assert any("cannot carry flowers or fruit" in e for e in errs)
    _, errs = validate_spec({**preset("apple").model_dump(mode="json"), "season": "monsoon"})
    assert errs and "season" in errs[0]


def test_agent_stages_round_trip_flowers_and_fruit():
    spec = preset("apple").model_dump(mode="json")
    out = merge(structure_of(spec), foliage_of(spec), spec)
    assert out["flowers"] == spec["flowers"] and out["fruit"] == spec["fruit"]
    assert out["leaves"]["shape"] == "ovate"
    pine = merge(structure_of(preset("pine").model_dump(mode="json")), foliage_of(spec), spec)
    assert pine["flowers"] is None and pine["leaves"]["shape"] is None
