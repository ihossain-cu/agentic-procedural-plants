"""Seed study: are the measurements stable across seeds yet different between species?

    python -m flora.seed_study                    # Blender renders (default)
    python -m flora.seed_study --renderer preview # software preview, no Blender
    python -m flora.seed_study --seeds 8

For every species preset, renders several seeds (front view), measures each, and reports:
  * similarity between seeds of the same species (the noise floor a perfect reconstruction reaches),
  * similarity between species,
  * how often one individual is closest to its own species' reference individual,
  * per measurement: spread between species / spread between seeds (higher = more useful).
Writes eval/seed_study.json; the per-species noise floors are used by the agents (P3).
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
from pathlib import Path

from .measure import envelope_iou, feature_distance, measure, similarity
from .spec import BENCH_SPECIES, PRESETS, preset

FEATURES = ("aspect", "crown_base", "density", "low_foliage_share", "widest_at")


def render_all(names, seeds, renderer: str, out: Path, resolution: int = 384) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    paths = {}
    if renderer == "preview":
        from .geometry import build_plant
        from .preview import colors_of, render
        for n in names:
            for s in seeds:
                spec = preset(n, seed=s).payload()
                g, _ = build_plant(spec)
                p = out / f"{n}_{s}.png"
                render(g, colors_of(spec), resolution, "front").save(p)
                paths[(n, s)] = str(p)
    else:
        from .blender_runner import BlenderRunner
        runner = BlenderRunner(Path("workspace"))
        keys = [(n, s) for n in names for s in seeds]
        results = runner.render_many([preset(n, seed=s) for n, s in keys], views=("front",), resolution=resolution)
        for k, r in zip(keys, results):
            if isinstance(r, Exception):
                raise SystemExit(f"render failed for {k}: {r}")
            paths[k] = r.renders["front"]
    return paths


def study(paths: dict, names: list[str], seeds: list[int]) -> dict:
    meas = {k: measure(p) for k, p in paths.items()}

    def sim(a, b):
        return similarity(envelope_iou(paths[a], paths[b]), feature_distance(meas[a], meas[b])["total"])

    within = {n: [sim((n, i), (n, j)) for i, j in itertools.combinations(seeds, 2)] for n in names}
    between = {f"{a}-{b}": statistics.mean(sim((a, s), (b, s)) for s in seeds)
               for a, b in itertools.combinations(names, 2)}
    ident = sum(max(names, key=lambda m: sim((n, s), (m, seeds[0]))) == n for n in names for s in seeds[1:])
    features = {}
    for f in FEATURES:
        w = statistics.mean(statistics.pstdev([meas[(n, s)][f] or 0.0 for s in seeds]) for n in names)
        b = statistics.pstdev([statistics.mean(meas[(n, s)][f] or 0.0 for s in seeds) for n in names])
        features[f] = {"within_sd": round(w, 4), "between_sd": round(b, 4), "ratio": round(b / max(w, 1e-6), 1)}
    return {
        "noise_floor": {n: round(statistics.mean(v), 3) for n, v in within.items()},
        "noise_floor_min": {n: round(min(v), 3) for n, v in within.items()},
        "within_mean": round(statistics.mean(v for vs in within.values() for v in vs), 3),
        "between_mean": round(statistics.mean(between.values()), 3),
        "closest_pairs": dict(sorted(between.items(), key=lambda kv: -kv[1])[:5]),
        "identified": f"{ident}/{len(names) * (len(seeds) - 1)}",
        "features": features,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--renderer", choices=["blender", "preview"], default="blender")
    p.add_argument("--seeds", type=int, default=6)
    p.add_argument("--out", default="eval/seed_study.json")
    args = p.parse_args()
    names, seeds = list(BENCH_SPECIES), list(range(args.seeds))
    paths = render_all(names, seeds, args.renderer, Path("workspace/seed_study"))
    res = study(paths, names, seeds)
    res["renderer"] = args.renderer
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(f"Same species, different seeds: mean similarity {res['within_mean']}")
    print(f"Different species:             mean similarity {res['between_mean']}")
    print(f"Species identified from another seed: {res['identified']}")
    print("Noise floor per species (similarity of two seeds of the same spec):")
    for n, v in res["noise_floor"].items():
        print(f"  {n:8s} {v:.3f}  (min {res['noise_floor_min'][n]:.3f})")
    print("Measurement usefulness (between-species spread / between-seed spread):")
    for f, v in res["features"].items():
        print(f"  {f:18s} {v['ratio']:>5}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
