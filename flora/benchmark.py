"""Benchmark targets with known parameters, and how to score a reconstruction against them.

Targets are random variations of each species preset (size, proportions, bare trunk, drooping,
density, colours, seed), so the benchmark covers more than eight fixed trees. Because plants are
random, a reconstruction is judged against the ORACLE: the true spec grown from other seeds and
scored against the same target. normalised = reconstruction score / oracle score; 1.0 means the
reconstruction is as good as knowing the true parameters.
"""

from __future__ import annotations

import random

from .spec import BENCH_SPECIES, PlantSpec, preset, validate_spec


def _jitter_color(hex_color: str, rng: random.Random, amount: int = 14) -> str:
    c = [int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]
    return "#{:02x}{:02x}{:02x}".format(*(min(255, max(0, v + rng.randint(-amount, amount))) for v in c))


def sample_target(rng: random.Random, species: str) -> PlantSpec:
    """A random individual 'variety' of a species: the preset with its key parameters perturbed."""
    base = preset(species).model_dump(mode="json")
    for _ in range(200):
        s = {**base, "leaves": dict(base["leaves"]), "levels": [dict(lv) for lv in base["levels"]]}
        s["height"] = round(base["height"] * rng.uniform(0.8, 1.25), 2)
        s["crown_width_ratio"] = round(base["crown_width_ratio"] * rng.uniform(0.82, 1.2), 3)
        cap = 0.3 if base["archetype"] == "shrub" else 0.9
        s["trunk_ratio"] = round(min(max(base["trunk_ratio"] + rng.uniform(-0.07, 0.07), 0.0), cap), 3)
        s["trunk_radius"] = round(base["trunk_radius"] * s["height"] / base["height"] * rng.uniform(0.85, 1.15), 3)
        s["gravitropism"] = round(min(max(base["gravitropism"] + rng.uniform(-0.12, 0.12), -1.0), 1.0), 2)
        s["leaves"]["density"] = round(min(max(base["leaves"]["density"] + rng.uniform(-0.12, 0.12), 0.2), 1.0), 2)
        s["leaves"]["color"] = _jitter_color(base["leaves"]["color"], rng)
        s["leaves"]["color_alt"] = _jitter_color(base["leaves"]["color_alt"], rng)
        if s["levels"]:
            s["levels"][0]["children"] = max(1, round(base["levels"][0]["children"] * rng.uniform(0.8, 1.25)))
        s["seed"] = rng.randint(1000, 2**30)
        spec, _ = validate_spec(s)
        if spec is not None:
            return spec
    raise RuntimeError(f"could not sample a valid {species}")


def sample_targets(n: int, seed: int = 0, species: list[str] | None = None) -> list[tuple[str, PlantSpec]]:
    """n targets, cycling through the species so they are balanced."""
    rng = random.Random(seed)
    names = species or list(BENCH_SPECIES)
    return [(names[k % len(names)], sample_target(rng, names[k % len(names)])) for k in range(n)]


def _rgb(h: str) -> list[int]:
    return [int(h[i:i + 2], 16) for i in (1, 3, 5)]


def param_report(pred: dict, truth: dict) -> dict:
    """Parameter recovery for the parts an image can reveal (absolute height cannot be recovered)."""
    return {
        "archetype_correct": pred["archetype"] == truth["archetype"],
        "crown_shape_correct": pred["crown_shape"] == truth["crown_shape"],
        "width_ratio_rel_error": round(abs(pred["crown_width_ratio"] - truth["crown_width_ratio"]) / truth["crown_width_ratio"], 4),
        "trunk_ratio_abs_error": round(abs(pred["trunk_ratio"] - truth["trunk_ratio"]), 4),
        "gravitropism_abs_error": round(abs(pred["gravitropism"] - truth["gravitropism"]), 4),
        "density_abs_error": round(abs(pred["leaves"]["density"] - truth["leaves"]["density"]), 4),
        "leaf_color_error": round(sum((a - b) ** 2 for a, b in zip(_rgb(pred["leaves"]["color"]), _rgb(truth["leaves"]["color"]))) ** 0.5, 1),
    }
