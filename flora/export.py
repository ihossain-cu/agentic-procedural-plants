"""Plants for other projects: plain meshes and catalogues of species varieties.

Other tools (the urban scenes of agentic-procedural-buildings, a game engine, a glTF writer) do not need
to know about plant specs. They get a RAW MESH: vertices, faces, a material index per face and the
material list (role and colour), in metres, with the plant's base at the origin and +z up.

    from flora.export import catalog, raw_mesh
    specs = catalog({"maple": 3, "pine": 2}, seed=1)          # {"maple_0": spec, ...}, low-poly
    meshes = {key: raw_mesh(spec) for key, spec in specs.items()}

Placing the same key many times lets a renderer share one mesh between instances.
"""

from __future__ import annotations

import random

from .benchmark import sample_target
from .geometry import build_plant
from .materials import pbr_for
from .preview import colors_of
from .spec import AUTUMN, PRESETS, SEASONS, Detail, PlantSpec, preset


def raw_mesh(spec: PlantSpec | dict, textured: bool | None = None) -> dict:
    """verts [[x,y,z]], faces [[i,...]], face_materials [k], materials [{role, color}], bbox, radius.
    Materials are bark, leaf and leaf_alt, then "flower" and "fruit" only for plants that show them (flora 0.7),
    so older plants keep exactly three. Faces may have more than four corners (leaf outlines, flowers).
    textured: also write "uvs" (one [u, v] per face corner: bark in metres, leaf cards 0-1) and a
    "pbr" descriptor per material (flora.materials). By default only when the spec sets "bark"; the
    vertices and faces are the same either way."""
    payload = spec.payload() if isinstance(spec, PlantSpec) else spec
    textured = bool(payload.get("bark")) if textured is None else textured
    g, stats = build_plant(payload, uvs=textured)
    colors = colors_of(payload)
    xs, ys, zs = zip(*g.verts)
    mats = [{"role": role, "color": colors[role]} for role in g.roles]   # bark, leaf, leaf_alt (+ flower, fruit)
    if textured:
        for m in mats:
            m["pbr"] = pbr_for(m["role"], m["color"], payload)
    out = {
        "verts": [[round(c, 4) for c in v] for v in g.verts],
        "faces": [list(f) for f in g.faces],
        "face_materials": list(g.face_materials),
        "materials": mats,
        "bbox": [min(xs), max(xs), min(ys), max(ys), min(zs), max(zs)],
        "radius": max(max(abs(x), abs(y)) for x, y, _ in g.verts),   # crown reach from the trunk, for spacing
        "source": {"generator": "flora", "archetype": payload["archetype"], "stats": stats},
    }
    if textured:
        out["uvs"] = [[[round(u, 4), round(v, 4)] for u, v in f] for f in g.uvs]
    return out


def catalog(species: dict[str, int], seed: int = 0, detail: str = "lowpoly", vary: bool = True,
            season: str | None = None) -> dict[str, PlantSpec]:
    """`species` maps a preset name to how many varieties to make. With vary=True each variety is a random
    individual of the species (size, proportions, colour, seed), as in the benchmark; otherwise the
    preset with different seeds. season (flora 0.7): every variety in that season, with its species'
    autumn colour; None draws them as before. The varieties themselves (sizes, seeds) are the same in
    every season."""
    if season is not None and season not in SEASONS:
        raise ValueError(f"unknown season {season!r}; choose from {list(SEASONS)} or None")
    rng = random.Random(seed)
    out = {}
    for name, n in species.items():
        if name not in PRESETS:
            raise ValueError(f"unknown species {name!r}; choose from {list(PRESETS)}")
        for k in range(n):
            spec = sample_target(rng, name) if vary else preset(name, seed=rng.randint(1, 2**30))
            spec = spec.model_copy(update={"detail": Detail(detail)})
            if season is not None:
                leaves = spec.leaves
                if leaves.autumn_color is None and name in AUTUMN:
                    leaves = leaves.model_copy(update={"autumn_color": AUTUMN[name]})
                spec = spec.model_copy(update={"season": season, "leaves": leaves})
            out[f"{name}_{k}"] = spec
    return out
