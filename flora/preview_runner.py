"""A runner with the same interface as BlenderRunner that renders with the software preview.

The seed study shows the preview's measurements agree with Blender's to within 0.02, so it is a
valid stand-in for tests, for machines without Blender, and for fast searches
(FLORA_RENDERER=preview for the MCP server; --renderer preview for the CLI).
"""

from __future__ import annotations

import uuid
from pathlib import Path

from .blender_runner import RenderResult
from .geometry import build_plant
from .preview import colors_of, render


class PreviewRunner:
    def __init__(self, workspace: Path):
        self.workspace = Path(workspace).resolve()
        (self.workspace / "runs").mkdir(parents=True, exist_ok=True)
        (self.workspace / "exports").mkdir(parents=True, exist_ok=True)
        self.calls = 0

    def render(self, spec, views=("front",), resolution=384, save_blend=None, run_id=None):
        self.calls += 1
        out = self.workspace / "runs" / (run_id or uuid.uuid4().hex[:10])
        out.mkdir(parents=True, exist_ok=True)
        (out / "spec.json").write_text(spec.model_dump_json(indent=2))
        payload = spec.payload()
        g, stats = build_plant(payload)
        renders = {}
        for v in views:
            p = out / f"{v}.png"
            render(g, colors_of(payload), resolution, v).save(p)
            renders[v] = str(p)
        if save_blend is not None:
            Path(save_blend).write_text("preview renderer: no .blend file (render with Blender to export)\n")
        return RenderResult(out.name, out, renders, {"renders": renders, "faces": len(g.faces), **stats})

    def render_many(self, specs, views=("front",), resolution=384):
        return [self.render(s, views=views, resolution=resolution) for s in specs]
