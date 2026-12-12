"""Plant geometry, tested in plain Python (flora/geometry.py has no Blender dependency)."""

import math

import pytest

from flora.geometry import MATERIALS, Geometry, _newell, build_plant, shape_ratio, transform_point
from flora.preview import colors_of, render
from flora.spec import PRESETS, preset

SPECIES = list(PRESETS)


def foliage_points(g):
    leaf = {MATERIALS.index("leaf"), MATERIALS.index("leaf_alt")}
    return [g.verts[i] for f, m in zip(g.faces, g.face_materials) if m in leaf for i in f]


def width_profile(pts, bands=5):
    """Horizontal spread of foliage in equal height bands, bottom to top."""
    zs = [p[2] for p in pts]
    z0, z1 = min(zs), max(zs)
    out = []
    for b in range(bands):
        lo, hi = z0 + (z1 - z0) * b / bands, z0 + (z1 - z0) * (b + 1) / bands
        band = [math.hypot(p[0], p[1]) for p in pts if lo <= p[2] <= hi]
        out.append(sorted(band)[int(0.9 * (len(band) - 1))] if band else 0.0)
    return out


def spec_archetype(name):
    return PRESETS[name]["archetype"]


@pytest.mark.parametrize("name", SPECIES)
@pytest.mark.parametrize("detail", ["full", "lowpoly"])
def test_mesh_is_well_formed(name, detail):
    g, stats = build_plant(preset(name, detail=detail).payload())
    assert len(g.faces) == len(g.face_materials) > 0
    assert all(0 <= i < len(g.verts) for f in g.faces for i in f)
    assert all(len(f) >= 3 for f in g.faces)
    assert all(math.hypot(*_newell([g.verts[i] for i in f])) > 1e-12 for f in g.faces)
    assert min(v[2] for v in g.verts) > -0.5                       # nothing far below ground
    if spec_archetype(name) != "grass" and not (detail == "lowpoly" and spec_archetype(name) == "hedge"):  # all leaves
        assert set(g.face_materials) >= {MATERIALS.index("bark")}


@pytest.mark.parametrize("name", SPECIES)
@pytest.mark.parametrize("detail", ["full", "lowpoly"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_height_and_width_follow_the_spec(name, detail, seed):
    """Calibration: height and crown width are parameters the agents will adjust, so they must
    predict the result. Mean error across species is about 5%; the bound allows for seed variation."""
    spec = preset(name, detail=detail, seed=seed)
    g, _ = build_plant(spec.payload())
    x0, x1, y0, y1, _, top = g.bbox()
    assert top == pytest.approx(spec.height, rel=0.15)
    if spec.hedge is not None:                   # hedges: length along x, depth along y
        assert x1 - x0 == pytest.approx(spec.hedge.length, rel=0.1)
        assert y1 - y0 == pytest.approx(spec.crown_width_ratio * spec.height, rel=0.25)
        return
    width = max(x1 - x0, y1 - y0)
    assert width == pytest.approx(spec.crown_width_ratio * spec.height, rel=0.25)


def test_same_seed_same_plant_different_seed_same_species():
    a, _ = build_plant(preset("maple", seed=1).payload())
    b, _ = build_plant(preset("maple", seed=1).payload())
    c, _ = build_plant(preset("maple", seed=2).payload())
    assert a.verts == b.verts
    assert a.verts != c.verts
    ha, hc = a.bbox()[5], c.bbox()[5]
    assert hc == pytest.approx(ha, rel=0.15)                      # individuals vary, the species does not


def test_crown_shape_controls_the_outline():
    base = dict(archetype="broadleaf", height=12, crown_width_ratio=0.8, trunk_ratio=0.2, seed=3,
                leaves=dict(type="broad", density=0.8, size=0.12))
    conical = width_profile(foliage_points(build_plant(preset("maple", **base, crown_shape="conical").payload())[0]))
    inverse = width_profile(foliage_points(build_plant(preset("maple", **base, crown_shape="inverse_conical").payload())[0]))
    assert conical[1] > conical[-1]          # conical: wide low, narrow top
    assert inverse[-1] > inverse[1]          # inverse conical (umbrella): wide top


def test_weeping_lowers_the_foliage():
    up = foliage_points(build_plant(preset("willow", gravitropism=0.0).payload())[0])
    down = foliage_points(build_plant(preset("willow").payload())[0])
    mean = lambda pts: sum(p[2] for p in pts) / len(pts)
    assert mean(down) < mean(up) - 0.5


def test_lowpoly_is_cheap():
    for name in SPECIES:
        full, _ = build_plant(preset(name).payload())
        low, _ = build_plant(preset(name, detail="lowpoly").payload())
        assert len(low.faces) <= 2000
        assert len(low.faces) <= max(0.5 * len(full.faces), 300)


def test_palm_has_fronds_and_no_branches():
    g, stats = build_plant(preset("palm").payload())
    assert stats["stems"] == 1 and stats["fronds"] >= 6 and stats["leaves"] == 0


def test_density_zero_gives_a_bare_tree():
    g, stats = build_plant(preset("oak", leaves=dict(type="broad", density=0.0)).payload())
    assert stats["leaves"] == 0 and set(g.face_materials) == {MATERIALS.index("bark")}


def test_tube_faces_point_outward_along_a_curve():
    g = Geometry()
    pts = [(math.sin(t / 3), 0.0, t) for t in range(8)]
    g.tube(pts, [0.3] * 8, 6, "bark", cap_tip=False)
    for f in g.faces:
        fp = [g.verts[i] for i in f]
        c = [sum(p[k] for p in fp) / 4 for k in range(3)]
        axis = min(pts, key=lambda p: sum((p[k] - c[k]) ** 2 for k in range(3)))
        n = _newell(fp)
        assert sum(n[k] * (c[k] - axis[k]) for k in range(3)) > 0


def test_blobs_point_outward():
    g = Geometry()
    g.blob((1, 2, 3), (1.0, 1.0, 0.6), "leaf")
    for f in g.faces:
        fp = [g.verts[i] for i in f]
        c = [sum(p[k] for p in fp) / 3 for k in range(3)]
        n = _newell(fp)
        assert sum(n[k] * (c[k] - (1, 2, 3)[k]) for k in range(3)) > 0


def test_shape_ratio_extremes():
    assert shape_ratio("conical", 1.0) > shape_ratio("conical", 0.0)
    assert shape_ratio("inverse_conical", 0.0) > shape_ratio("inverse_conical", 1.0)
    assert shape_ratio("columnar", 0.3) == shape_ratio("columnar", 0.9) == 1.0
    with pytest.raises(ValueError):
        shape_ratio("cube", 0.5)


def test_placement_with_scale():
    assert transform_point((1, 0, 2), {"x": 5, "rotation_deg": 90, "scale": 2}) == pytest.approx((5, 2, 4))


def test_preview_renders_something():
    spec = preset("pine").payload()
    g, _ = build_plant(spec)
    img = render(g, colors_of(spec), 128)
    assert img.getbbox() is not None
