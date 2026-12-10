"""MCP server exposing the plant generator and its measurement tools.

    python -m flora.mcp_server            (stdio; environment: FLORA_WORKSPACE, FLORA_READ_ROOTS, FLORA_ENGINE,
                                           FLORA_RENDERER=blender|preview)

Tools
-----
get_plant_schema     read-only    JSON schema of a plant spec
list_presets         read-only    species presets with a one-line description
get_preset           read-only    the full spec of a preset
validate_plant       read-only    check a spec; errors are written for an LLM to fix
render_plant         sandboxed    build + render in Blender into <workspace>/runs/<id>/
measure_plant        read-only    crown outline, proportions, density, colours, trunk from a front view
compare_to_target    sandboxed    envelope IoU, feature distances, notes, overlay image
score_variants       sandboxed    render candidates over several seeds and score each against the target
export_blend         destructive  save a .blend into <workspace>/exports/ (agents ask a human first)

Plants are random, so a candidate is judged by its MEAN score over seeds: one lucky seed must not
make a wrong spec win. Expected failures come back as {"ok": false, "errors": [...]}.
"""

from __future__ import annotations

import os
import re
import statistics
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from .blender_runner import VIEWS, BlenderError, BlenderRunner
from .measure import compare, envelope_iou, feature_distance, measure, similarity
from .spec import PRESETS, PlantSpec, preset, validate_spec

SAFE_NAME = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _public(m: dict) -> dict:
    return {k: v for k, v in m.items() if not k.startswith("_")}


def create_server(runner: BlenderRunner, extra_read_roots: list[Path] | None = None) -> MCPServer:
    workspace = runner.workspace
    read_roots = [workspace] + [Path(p).resolve() for p in (extra_read_roots or [])]
    server = MCPServer(
        "procedural-plants",
        instructions=(
            "Procedural plant generator backed by Blender. Plants are random: the same spec with another seed "
            "is a different individual of the same species, so compare plants with measurements, not pixels. "
            "Start from get_plant_schema or a preset; use score_variants to compare candidate specs fairly."
        ),
    )

    def readable(p: str) -> Path | None:
        path = Path(p)
        if not path.is_absolute():
            path = workspace / path
        return path if any(_inside(path, r) for r in read_roots) and path.is_file() else None

    def bad(msg: str) -> dict:
        return {"ok": False, "errors": [msg]}

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True))
    def get_plant_schema() -> dict:
        """JSON schema of a plant spec: field ranges, defaults and descriptions."""
        return PlantSpec.model_json_schema()

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True))
    def list_presets() -> dict:
        """Species presets, each with archetype, height, crown shape and leaf type."""
        out = {}
        for name in PRESETS:
            s = preset(name)
            out[name] = (f"{s.archetype.value}, {s.height:g} m, {s.crown_shape.value} crown, "
                         f"width/height {s.crown_width_ratio:g}, {s.leaves.type.value} foliage")
        return {"ok": True, "presets": out}

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True))
    def get_preset(name: str) -> dict:
        """The full spec of a species preset (a good starting point to edit)."""
        if name not in PRESETS:
            return bad(f"unknown preset {name!r}; choose from {list(PRESETS)}")
        return {"ok": True, "spec": preset(name).model_dump(mode="json")}

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True))
    def validate_plant(spec: dict) -> dict:
        """Validate a plant spec. Returns the normalised spec or a list of errors to fix."""
        parsed, errors = validate_spec(spec)
        return {"ok": False, "errors": errors} if parsed is None else {"ok": True, "spec": parsed.model_dump(mode="json")}

    @server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True))
    def render_plant(spec: dict, views: list[str] | None = None, resolution: int = 512) -> dict:
        """Build the plant in Blender and render it. views: any of 'front', 'three_quarter'."""
        parsed, errors = validate_spec(spec)
        if parsed is None:
            return {"ok": False, "errors": errors}
        views = views or ["front", "three_quarter"]
        if any(v not in VIEWS for v in views) or not 64 <= resolution <= 2048:
            return bad(f"views must be a subset of {list(VIEWS)} and resolution 64-2048")
        try:
            res = runner.render(parsed, views=views, resolution=resolution)
        except BlenderError as exc:
            return bad(str(exc))
        return {"ok": True, "run_id": res.run_id, "renders": res.renders, "stats": res.stats}

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True))
    def measure_plant(image_path: str) -> dict:
        """Measure a plant in a FRONT view image: outline profile, width/height, where the foliage starts,
        density, drooping, trunk, stems, colours (with estimates of the spec values). Includes a summary."""
        p = readable(image_path)
        if p is None:
            return bad("image must be an existing file inside the allowed folders")
        return {"ok": True, **_public(measure(p))}

    @server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True))
    def compare_to_target(render_path: str, target_path: str) -> dict:
        """Compare two FRONT views: crown-envelope IoU, feature distances, combined score (0-1), plain-language
        notes (largest difference first), and an overlay image (red = only in the target, blue = only in the render).
        Two seeds of the same correct spec typically score 0.65-0.86 depending on the species."""
        r, t = readable(render_path), readable(target_path)
        if r is None or t is None:
            return bad("both images must be existing files inside the allowed folders")
        out_dir = r.parent if _inside(r, workspace) else workspace / "runs"
        return {"ok": True, **compare(r, t, overlay_path=out_dir / f"overlay_{r.stem}.png")}

    @server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True))
    def score_variants(specs: list[dict], target_image: str, seeds: int = 2, resolution: int = 384) -> dict:
        """Render each candidate spec with `seeds` different seeds (front view) and score each render
        against the target FRONT view. Returns, per candidate, the mean and spread of the score and the mean
        feature distances. Use it to compare alternatives fairly despite randomness. Max 40 renders per call."""
        t = readable(target_image)
        if t is None:
            return bad("target_image must be an existing file inside the allowed folders")
        if not specs or not 1 <= seeds <= 6 or len(specs) * seeds > 40:
            return bad("give 1+ specs and 1-6 seeds, at most 40 renders in total")
        target_m = measure(t)
        if target_m.get("empty"):
            return bad("no plant found in the target image")
        results, jobs = [None] * len(specs), []
        for k, spec in enumerate(specs):
            parsed, errors = validate_spec(spec)
            if parsed is None:
                results[k] = {"ok": False, "errors": errors}
                continue
            for s in range(seeds):
                jobs.append((k, parsed.model_copy(update={"seed": (parsed.seed + 1000 * s) % (2**31 - 1)})))
        rendered = runner.render_many([p for _, p in jobs], views=("front",), resolution=resolution) if jobs else []
        per: dict[int, list] = {}
        for (k, _), res in zip(jobs, rendered):
            if isinstance(res, Exception):
                results[k] = {"ok": False, "errors": [str(res)]}
                continue
            m = measure(res.renders["front"])
            if m.get("empty"):
                continue
            dist = feature_distance(m, target_m)
            iou = envelope_iou(res.renders["front"], t)
            per.setdefault(k, []).append({"score": similarity(iou, dist["total"]), "iou": iou, "dist": dist,
                                          "render": res.renders["front"], "m": m})
        for k, rows in per.items():
            if results[k] is not None:
                continue
            scores = [r["score"] for r in rows]
            keys = rows[0]["dist"].keys()
            results[k] = {
                "ok": True,
                "score_mean": round(statistics.mean(scores), 4),
                "measurements_mean": {f: (round(statistics.mean(r["m"][f] for r in rows), 4)
                                          if all(r["m"][f] is not None for r in rows) else None)
                                      for f in ("aspect", "crown_base", "density", "low_foliage_share", "trunk_width")},
                "score_spread": round(max(scores) - min(scores), 4),
                "iou_mean": round(statistics.mean(r["iou"] for r in rows), 4),
                "distances_mean": {d: round(statistics.mean(r["dist"][d] for r in rows), 4) for d in keys},
                "renders": [r["render"] for r in rows],
            }
        for k in range(len(specs)):
            if results[k] is None:
                results[k] = {"ok": False, "errors": ["no usable render"]}
        return {"ok": True, "results": results}

    @server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=False))
    def export_blend(spec: dict, name: str) -> dict:
        """Save the plant as <workspace>/exports/<name>.blend, overwriting a file of that name.
        Callers should get human approval first."""
        if not SAFE_NAME.match(name):
            return bad("name may contain only letters, digits, '_' and '-' (max 64)")
        parsed, errors = validate_spec(spec)
        if parsed is None:
            return {"ok": False, "errors": errors}
        target = workspace / "exports" / f"{name}.blend"
        try:
            runner.render(parsed, views=("front",), resolution=128, save_blend=target)
        except BlenderError as exc:
            return bad(str(exc))
        return {"ok": True, "path": str(target)}

    return server


def main() -> None:
    workspace = Path(os.environ.get("FLORA_WORKSPACE", "workspace"))
    extra = [Path(p) for p in os.environ.get("FLORA_READ_ROOTS", "").split(os.pathsep) if p]
    if os.environ.get("FLORA_RENDERER", "blender") == "preview":
        from .preview_runner import PreviewRunner
        runner = PreviewRunner(workspace)
    else:
        runner = BlenderRunner(workspace, engine=os.environ.get("FLORA_ENGINE", "WORKBENCH"))
    create_server(runner, extra_read_roots=extra).run("stdio")


if __name__ == "__main__":
    main()
