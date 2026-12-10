"""Raw-mesh export and species catalogues, for use by other projects."""

import json

import pytest

from flora.export import catalog, raw_mesh
from flora.geometry import build_plant
from flora.spec import preset


def test_raw_mesh_matches_the_geometry_and_is_json():
    spec = preset("maple", detail="lowpoly")
    m = raw_mesh(spec)
    g, _ = build_plant(spec.payload())
    assert len(m["verts"]) == len(g.verts) and len(m["faces"]) == len(g.faces) == len(m["face_materials"])
    assert [x["role"] for x in m["materials"]] == ["bark", "leaf", "leaf_alt"]
    assert m["materials"][1]["color"] == spec.leaves.color
    assert max(m["face_materials"]) < len(m["materials"])
    assert all(0 <= i < len(m["verts"]) for f in m["faces"] for i in f)
    x0, x1, y0, y1, z0, z1 = m["bbox"]
    assert z0 > -0.01 and z1 == pytest.approx(spec.height, rel=0.15) and 0 < m["radius"] < spec.height
    json.dumps(m)


def test_catalog_varieties():
    c = catalog({"maple": 3, "pine": 2}, seed=4)
    assert list(c) == ["maple_0", "maple_1", "maple_2", "pine_0", "pine_1"]
    assert all(s.detail.value == "lowpoly" for s in c.values())
    assert len({s.height for s in c.values()}) == 5
    assert catalog({"maple": 3, "pine": 2}, seed=4) == c
    same = catalog({"oak": 2}, vary=False)
    assert {s.height for s in same.values()} == {preset("oak").height}
    with pytest.raises(ValueError):
        catalog({"baobab": 1})
