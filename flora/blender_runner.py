"""Run blender/build_plant.py headless: one plant, a batch of plants, or a scene of placed plants."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

from .spec import PlantSpec

SCRIPT = Path(__file__).resolve().parent.parent / "blender" / "build_plant.py"
VIEWS = ("front", "three_quarter")                      # single-plant views (targets, agents)
SCENE_VIEWS = ("aerial", "top", "front", "three_quarter")


class BlenderError(RuntimeError):
    pass


@dataclass
class RenderResult:
    run_id: str
    out_dir: Path
    renders: dict[str, str]
    stats: dict


def blender_executable() -> str:
    exe = os.environ.get("BLENDER_PATH", "blender")
    if shutil.which(exe) is None and not Path(exe).is_file():
        raise BlenderError(f"Blender executable {exe!r} not found. Install Blender 4.x or 5.x, or set BLENDER_PATH.")
    return exe


def _run(cmd: list[str], timeout: int) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise BlenderError(f"Blender timed out after {timeout}s") from exc


class BlenderRunner:
    def __init__(self, workspace: Path, engine: str = "WORKBENCH", timeout_s: int = 180):
        self.workspace = Path(workspace).resolve()
        self.engine = engine
        self.timeout_s = timeout_s
        (self.workspace / "runs").mkdir(parents=True, exist_ok=True)
        (self.workspace / "exports").mkdir(parents=True, exist_ok=True)

    def _cmd(self, *args: str) -> list[str]:
        return [blender_executable(), "-b", "--factory-startup", "--python", str(SCRIPT), "--", *args,
                "--engine", self.engine]

    def render(self, spec: PlantSpec, views=("front",), resolution: int = 512, save_blend: Path | None = None,
               run_id: str | None = None) -> RenderResult:
        bad = [v for v in views if v not in SCENE_VIEWS]
        if bad:
            raise ValueError(f"unknown views {bad}; choose from {list(SCENE_VIEWS)}")
        run_id = run_id or uuid.uuid4().hex[:10]
        out_dir = self.workspace / "runs" / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "spec.json").write_text(spec.model_dump_json(indent=2))
        payload_path = out_dir / "plant.json"
        payload_path.write_text(json.dumps(spec.payload()))
        cmd = self._cmd("--payload", str(payload_path), "--out-dir", str(out_dir),
                        "--views", ",".join(views), "--resolution", str(resolution))
        if save_blend is not None:
            cmd[cmd.index("--engine"):cmd.index("--engine")] = ["--save-blend", str(save_blend)]
        proc = _run(cmd, self.timeout_s)
        stats_path = out_dir / "stats.json"
        if proc.returncode != 0 or not stats_path.exists():
            raise BlenderError(f"Blender build failed (exit {proc.returncode}):\n{(proc.stderr or proc.stdout or '')[-2000:]}")
        stats = json.loads(stats_path.read_text())
        return RenderResult(run_id=run_id, out_dir=out_dir, renders=stats["renders"], stats=stats)

    def render_many(self, specs: list[PlantSpec], views=("front",), resolution: int = 512) -> list:
        """Render many plants in ONE Blender process. Returns a RenderResult or BlenderError per spec."""
        batch_id = uuid.uuid4().hex[:10]
        jobs, dirs = [], []
        for k, spec in enumerate(specs):
            d = self.workspace / "runs" / f"{batch_id}_{k:02d}"
            d.mkdir(parents=True, exist_ok=True)
            (d / "spec.json").write_text(spec.model_dump_json(indent=2))
            (d / "plant.json").write_text(json.dumps(spec.payload()))
            jobs.append({"payload": str(d / "plant.json"), "out_dir": str(d)})
            dirs.append(d)
        batch_path = self.workspace / "runs" / f"{batch_id}_batch.json"
        batch_path.write_text(json.dumps(jobs))
        proc = _run(self._cmd("--batch", str(batch_path), "--views", ",".join(views), "--resolution", str(resolution)),
                    self.timeout_s + 20 * len(specs))
        out = []
        for k, d in enumerate(dirs):
            sp = d / "stats.json"
            if sp.exists():
                stats = json.loads(sp.read_text())
                out.append(RenderResult(run_id=d.name, out_dir=d, renders=stats["renders"], stats=stats))
            else:
                out.append(BlenderError(f"batch item {k} failed (exit {proc.returncode}):\n{(proc.stderr or '')[-1500:]}"))
        return out

    def render_scene(self, meshes: dict[str, PlantSpec], instances: list[tuple[str, dict]], views=("aerial", "top"),
                     resolution: int = 1024, run_id: str | None = None) -> RenderResult:
        """Many placed plants in one scene; instances with the same key share one mesh.
        Placement keys: x, y, rotation_deg, scale."""
        bad = [v for v in views if v not in SCENE_VIEWS]
        if bad:
            raise ValueError(f"unknown views {bad}; choose from {list(SCENE_VIEWS)}")
        missing = {k for k, _ in instances} - set(meshes)
        if missing:
            raise ValueError(f"instances refer to unknown mesh keys: {sorted(missing)[:5]}")
        run_id = run_id or f"scene_{uuid.uuid4().hex[:8]}"
        out_dir = self.workspace / "runs" / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        scene_path = out_dir / "scene.json"
        scene_path.write_text(json.dumps({"meshes": {k: s.payload() for k, s in meshes.items()},
                                          "instances": [{"key": k, "placement": dict(p)} for k, p in instances]}))
        proc = _run(self._cmd("--scene", str(scene_path), "--out-dir", str(out_dir), "--views", ",".join(views),
                              "--resolution", str(resolution)), self.timeout_s + len(instances))
        sp = out_dir / "stats.json"
        if proc.returncode != 0 or not sp.exists():
            raise BlenderError(f"Blender scene failed (exit {proc.returncode}):\n{(proc.stderr or proc.stdout or '')[-2000:]}")
        stats = json.loads(sp.read_text())
        return RenderResult(run_id=run_id, out_dir=out_dir, renders=stats["renders"], stats=stats)


def scratch_workspace() -> Path:
    return Path(tempfile.mkdtemp(prefix="flora_"))
