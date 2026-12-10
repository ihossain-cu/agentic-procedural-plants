"""Measurements, checked against the true parameters on real Blender renders (tests/data)."""

import json
from pathlib import Path

import pytest

from flora.measure import compare, describe, measure
from flora.seed_study import render_all, study

DATA = Path(__file__).parent / "data"
SPECIES = ["maple", "birch", "willow", "pine", "palm"]


def load(name):
    return json.loads((DATA / f"{name}_spec.json").read_text()), measure(DATA / f"{name}_front.png")


@pytest.mark.parametrize("name", SPECIES)
def test_proportions_match_the_spec(name):
    spec, m = load(name)
    assert m["aspect"] == pytest.approx(spec["crown_width_ratio"], abs=0.05)


@pytest.mark.parametrize("name", ["maple", "birch", "pine", "palm"])
def test_crown_base_tracks_bare_trunk(name):
    spec, m = load(name)
    assert m["crown_base"] == pytest.approx(spec["trunk_ratio"], abs=0.08)


def test_weeping_tree_reads_as_drooping():
    _, willow = load("willow")
    _, maple = load("maple")
    assert willow["crown_base"] < 0.05                       # foliage hangs to the ground
    assert willow["trunk_width"] is None                      # trunk hidden at the ground
    assert willow["low_foliage_share"] > maple["low_foliage_share"] + 0.1


@pytest.mark.parametrize("name", ["maple", "birch", "pine", "palm"])
def test_calibrated_estimates(name):
    spec, m = load(name)
    assert m["trunk_radius_ratio_estimate"] == pytest.approx(spec["trunk_radius"] / spec["height"], rel=0.15)
    est = [int(m["foliage_color_estimate"][i:i + 2], 16) for i in (1, 3, 5)]
    true = [int(spec["leaves"]["color"][i:i + 2], 16) for i in (1, 3, 5)]
    assert max(abs(a - b) for a, b in zip(est, true)) <= 14


@pytest.mark.parametrize("name", ["maple", "birch", "pine"])
def test_no_false_lean(name):
    _, m = load(name)
    assert m["lean_deg"] is not None and m["lean_deg"] < 3


def test_summary_and_comparison(tmp_path):
    _, m = load("maple")
    assert "Width / height" in describe(m) and m["summary"]
    same = compare(DATA / "maple_front.png", DATA / "maple_front.png", tmp_path / "o.png")
    assert same["score"] == pytest.approx(1.0) and same["notes"] == ["No measurable difference above the noise level."]
    diff = compare(DATA / "pine_front.png", DATA / "maple_front.png", tmp_path / "o2.png")
    assert diff["score"] < 0.7 and (tmp_path / "o2.png").is_file()
    assert any("too narrow" in n for n in diff["notes"])        # pine is much narrower than maple


def test_seeds_of_one_species_are_closer_than_other_species(tmp_path):
    names, seeds = ["maple", "pine", "willow"], [0, 1, 2]
    res = study(render_all(names, seeds, "preview", tmp_path, resolution=256), names, seeds)
    assert res["within_mean"] > res["between_mean"] + 0.2
    assert res["identified"] == "6/6"
    assert res["features"]["aspect"]["ratio"] > 5
