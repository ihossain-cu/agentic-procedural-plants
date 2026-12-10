"""Many plants in one scene: a park or a street-tree grid.

    python -m flora.stress --n 2000 --variants 3
    python -m flora.stress --n 300 --detail full

Builds `variants` seeds of every species, scatters `n` instances with random
rotation and scale, renders aerial and top-down views, and prints timings.
"""

from __future__ import annotations

import argparse
import math
import random
import time
from pathlib import Path

from .blender_runner import BlenderRunner
from .spec import PRESETS, preset


def layout(n: int, variants: int, detail: str, seed: int = 0, spacing: float = 9.0):
    rng = random.Random(seed)
    meshes = {f"{name}_{v}": preset(name, detail=detail, seed=v) for name in PRESETS for v in range(variants)}
    keys = list(meshes)
    cols = math.ceil(math.sqrt(n))
    instances = []
    for k in range(n):
        r, c = divmod(k, cols)
        instances.append((rng.choice(keys), {
            "x": round((c - (cols - 1) / 2) * spacing + rng.uniform(-2.5, 2.5), 2),
            "y": round((r - (cols - 1) / 2) * spacing + rng.uniform(-2.5, 2.5), 2),
            "rotation_deg": round(rng.uniform(-180, 180), 1),
            "scale": round(rng.uniform(0.8, 1.2), 2),
        }))
    return meshes, instances


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--variants", type=int, default=3, help="seeds per species")
    p.add_argument("--detail", choices=["full", "lowpoly"], default="lowpoly")
    p.add_argument("--resolution", type=int, default=1024)
    args = p.parse_args()
    meshes, instances = layout(args.n, args.variants, args.detail)
    t0 = time.time()
    res = BlenderRunner(Path("workspace")).render_scene(meshes, instances, resolution=args.resolution,
                                                        run_id=f"stress_{args.n}_{args.detail}")
    s = res.stats
    print(f"{s['instances']} plants ({s['unique_meshes']} distinct meshes, {args.detail}), {s['faces_in_scene']:,} faces, "
          f"extent {s['extent_m'][0]} x {s['extent_m'][1]} m")
    print(f"Blender: build {s['build_seconds']} s, render {s['render_seconds']} s; total {time.time() - t0:.1f} s "
          f"({s['blender_version']})")
    for view, path in res.renders.items():
        print(f"   {view}: {path}")


if __name__ == "__main__":
    main()
