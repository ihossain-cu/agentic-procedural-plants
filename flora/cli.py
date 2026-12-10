"""Reconstruct a plant from a target image (or build one from a description).

    python -m flora.cli --target-front t_front.png --target-three-quarter t_tq.png
    python -m flora.cli --prompt "a weeping willow by a pond"
    python -m flora.cli --target-front t.png --renderer preview      # no Blender needed

Prints every stage (searches, calibration, critic turns) with its seed-averaged score and the plant's
noise floor, asks before exporting a .blend, and saves a session log under workspace/sessions/.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
import uuid
from pathlib import Path

from .agent.graph import build_graph, run_session
from .agent.llm import OpenAIStructuredLLM
from .agent.nodes import AgentSettings
from .agent.tools import McpTools


def load_dotenv(path: Path = Path(".env")) -> None:
    if path.is_file():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def ask_in_terminal(payload: dict) -> bool:
    print("\n=== Human approval required ===")
    print(payload["question"])
    if payload.get("score") is not None:
        print(f"Score {payload['score']:.3f} (noise floor {payload.get('floor') or float('nan'):.3f})")
    for view, path in payload["renders"].items():
        print(f"  {view}: {path}")
    return input("Export? [y/N] ").strip().lower() in ("y", "yes")


def settings_from(args) -> AgentSettings:
    return AgentSettings(seeds=args.seeds, max_critic_iterations=args.critic_iterations,
                         structure_search=not args.no_search, foliage_search=not args.no_search)


async def main_async(args) -> None:
    targets = {}
    if args.target_front:
        targets["front"] = str(Path(args.target_front).resolve())
    if args.target_three_quarter:
        targets["three_quarter"] = str(Path(args.target_three_quarter).resolve())
    if not args.prompt and not targets:
        raise SystemExit("Give --prompt and/or --target-front.")
    if targets and "front" not in targets:
        raise SystemExit("Measurements need a front view: give --target-front.")
    session = uuid.uuid4().hex[:8]
    llm = OpenAIStructuredLLM()
    workspace = Path(args.workspace)
    roots = sorted({Path(p).parent for p in targets.values()})
    async with McpTools.stdio(workspace, read_roots=roots, renderer=args.renderer) as tools:
        graph = build_graph(llm, tools, settings_from(args), require_approval=not args.no_export)
        inputs = {"target_images": targets, "export_name": args.export_name or f"plant_{session}"}
        if args.prompt:
            inputs["prompt"] = args.prompt
        t0 = time.time()
        result = await run_session(graph, inputs, session, ask_in_terminal)
        elapsed = time.time() - t0

    print("\n=== Stages ===")
    for n in result.get("notes", []):
        print(f"- {n}")
    print("\n=== Scores (mean over seeds) ===")
    for h in result["history"]:
        label = h.get("source") or f"critic {h['iteration']}"
        sc = "  n/a" if h["score"] is None else f"{h['score']:.3f}"
        print(f"{label:>17}: {sc}   changed: {h['changed'] or 'initial'}")
    if result.get("floor"):
        print(f"Noise floor (two seeds of the final spec): {result['floor']:.3f}")
    print(f"Stopped: {result.get('stop_reason')}   search: {result.get('search_changes', 0)} changes from "
          f"{result.get('search_renders', 0)} renders   critic edits reverted: {result.get('reverts', 0)}   "
          f"repairs: {result.get('repairs', 0)}   time: {elapsed:.0f}s")
    print(f"Best renders: {result['best']['renders']}")
    if result.get("export_result"):
        print(f"Export: {result['export_result']}")
    log = workspace / "sessions" / f"{session}.json"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(json.dumps({**{k: v for k, v in result.items() if not k.startswith("__")}, "elapsed_s": elapsed,
                               "model": llm.model_name}, indent=2, default=str))
    print(f"Session log: {log}")


def add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--renderer", choices=["blender", "preview"], default="blender")
    p.add_argument("--seeds", type=int, default=2, help="seeds per candidate in every comparison")
    p.add_argument("--critic-iterations", type=int, default=3)
    p.add_argument("--no-search", action="store_true", help="skip the render-and-test searches (ablation)")
    p.add_argument("--workspace", default="workspace")


def main() -> None:
    p = argparse.ArgumentParser(description="Plant reconstruction agent")
    p.add_argument("--prompt")
    p.add_argument("--target-front")
    p.add_argument("--target-three-quarter")
    p.add_argument("--export-name")
    p.add_argument("--no-export", action="store_true")
    add_common(p)
    load_dotenv()
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
