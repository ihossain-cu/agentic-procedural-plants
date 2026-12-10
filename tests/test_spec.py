import pytest

from flora.spec import PRESETS, PlantSpec, preset, validate_spec
from flora.stress import layout


@pytest.mark.parametrize("name", list(PRESETS))
def test_presets_are_valid(name):
    s = preset(name)
    assert s.payload()["archetype"] == s.archetype.value


@pytest.mark.parametrize(
    "data, fragment",
    [
        ({"archetype": "palm"}, "palms have no branch levels"),
        ({"archetype": "conifer"}, "conifers need leaves.type 'needle'"),
        ({"leaves": {"type": "frond"}}, "only for palms"),
        ({"levels": []}, "at least one branch level"),
        ({"archetype": "shrub", "trunk_ratio": 0.6}, "shrubs branch low"),
        ({"height": 2, "trunk_radius": 0.5}, "too thick"),
        ({"leaves": {"color": "green"}}, "#RRGGBB"),
        ({"levels": [{}, {}, {}, {}]}, "levels"),
    ],
)
def test_invalid_specs_give_readable_errors(data, fragment):
    spec, errors = validate_spec(data)
    assert spec is None
    assert any(fragment in e for e in errors), errors


def test_default_spec_is_valid():
    assert PlantSpec().archetype.value == "broadleaf"


def test_stress_layout():
    meshes, instances = layout(100, variants=2, detail="lowpoly")
    assert len(meshes) == 2 * len(PRESETS) and len(instances) == 100
    assert all(0.8 <= p["scale"] <= 1.2 for _, p in instances)
