"""Render every species preset in Blender, no LLM involved.

    python -m flora.smoke                   # full detail
    python -m flora.smoke --detail lowpoly  # what districts use
    python -m flora.smoke --seeds 3         # three individuals per species (seed variation)

Renders go to workspace/runs/<batch>_<k>/{front,three_quarter}.png; the paths and face
counts are printed for each plant.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .blender_runner import BlenderRunner
from .spec import PRESETS, preset


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--detail", choices=["full", "lowpoly"], default="full")
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--species", default=",".join(PRESETS))
    args = p.parse_args()
    runner = BlenderRunner(Path("workspace"))
    names = args.species.split(",")
    specs, ids = [], []
    for name in names:
        for seed in range(args.seeds):
            specs.append(preset(name, detail=args.detail, seed=seed))
            ids.append(f"{name}{'_lowpoly' if args.detail == 'lowpoly' else ''}{f'_s{seed}' if args.seeds > 1 else ''}")
    results = runner.render_many(specs, views=("front", "three_quarter"), resolution=512)
    for pid, res in zip(ids, results):
        if isinstance(res, Exception):
            print(f"{pid}: FAILED {res}")
            continue
        s = res.stats
        print(f"{pid:<22} {s['faces']:>6} faces, {s['stems']:>4} stems, {s['leaves']:>5} leaf cards, "
              f"{s['clumps']:>3} clumps, {s['fronds']:>2} fronds, height {s['bbox_m'][2]} m")
        print(f"   {res.renders['three_quarter']}")


if __name__ == "__main__":
    main()
