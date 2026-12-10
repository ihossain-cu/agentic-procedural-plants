"""Benchmark command line.

    python -m flora.bench targets --n 24                       # sample + render targets (Blender)
    python -m flora.bench run --configs full no_fill no_search no_critic planner_only
    python -m flora.bench run --configs full --limit 8         # quick check on the first 8 targets
    python -m flora.bench run --configs full free_type margin --out eval/results_identity
    python -m flora.bench report eval/results/results.csv      # rebuild the summary table
    add --renderer preview to any of them to run without Blender

Targets go to eval/targets/, results to eval/results/ (results.csv, summary.md, summary.json, sessions/).
The results file is rewritten after every session, so an interrupted run keeps what it finished;
--resume skips (target, config) pairs that already completed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from .agent.nodes import AgentSettings
from .benchmark import sample_targets
from .evaluation import CONFIGS, load_targets, read_results, report_markdown, run_benchmark, write_results


def make_runner(renderer: str, workspace: Path):
    if renderer == "preview":
        from .preview_runner import PreviewRunner
        return PreviewRunner(workspace)
    from .blender_runner import BlenderRunner
    return BlenderRunner(workspace)


def make_targets(n: int, seed: int, out: Path, runner, species: list[str] | None = None, resolution: int = 512) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    sampled = sample_targets(n, seed=seed, species=species)
    results = runner.render_many([s for _, s in sampled], views=("front", "three_quarter"), resolution=resolution)
    listing = []
    for k, ((sp, spec), res) in enumerate(zip(sampled, results)):
        if isinstance(res, Exception):
            raise RuntimeError(f"render failed for target {k} ({sp}): {res}")
        tid = f"t{k:03d}"
        for view in ("front", "three_quarter"):
            (out / f"{tid}_{view}.png").write_bytes(Path(res.renders[view]).read_bytes())
        (out / f"{tid}_spec.json").write_text(json.dumps(spec.model_dump(mode="json"), indent=1))
        listing.append({"id": tid, "species": sp})
    (out / "targets.json").write_text(json.dumps(listing, indent=1))
    return listing


async def run_async(args) -> None:
    from .agent.llm import OpenAIStructuredLLM
    from .agent.tools import McpTools
    from .cli import load_dotenv

    load_dotenv()
    targets = load_targets(Path(args.targets))
    if args.species:
        targets = [t for t in targets if t["species"] in args.species]
    targets = targets[:args.limit] if args.limit else targets
    out = Path(args.out)
    done = []
    if args.resume and (out / "results.csv").is_file():
        done = [r for r in read_results(out / "results.csv") if r["ok"]]
    skip = {(r["id"], r["config"]) for r in done}
    base = AgentSettings(seeds=args.seeds, max_critic_iterations=args.critic_iterations)
    llm = OpenAIStructuredLLM()
    print(f"{len(targets)} targets x {len(args.configs)} configs, model {llm.model_name}, renderer {args.renderer}")
    rows = list(done)
    async with McpTools.stdio(Path(args.workspace), read_roots=[Path(args.targets).resolve()], renderer=args.renderer) as tools:
        for t in targets:
            configs = [c for c in args.configs if (t["id"], c) not in skip]
            if configs:
                rows += await run_benchmark(lambda c, tg: llm, tools, [t], configs, base,
                                            log=print, eval_seeds=args.eval_seeds)
                write_results(rows, out, base)
    print(f"\nWrote {out / 'summary.md'}\n")
    print((out / "summary.md").read_text())


def main() -> None:
    p = argparse.ArgumentParser(description="Plant reconstruction benchmark")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("targets", help="sample and render benchmark targets")
    t.add_argument("--n", type=int, default=24)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--species", nargs="*")
    t.add_argument("--out", default="eval/targets")
    t.add_argument("--renderer", choices=["blender", "preview"], default="blender")
    t.add_argument("--workspace", default="workspace")

    r = sub.add_parser("run", help="run the agent on the targets under one or more configs")
    r.add_argument("--configs", nargs="+", default=["full"], choices=list(CONFIGS))
    r.add_argument("--targets", default="eval/targets")
    r.add_argument("--out", default="eval/results")
    r.add_argument("--limit", type=int)
    r.add_argument("--species", nargs="*")
    r.add_argument("--seeds", type=int, default=2)
    r.add_argument("--critic-iterations", type=int, default=3)
    r.add_argument("--eval-seeds", type=int, default=4, help="fresh seeds for held-out scoring of agent and oracle")
    r.add_argument("--resume", action="store_true")
    r.add_argument("--renderer", choices=["blender", "preview"], default="blender")
    r.add_argument("--workspace", default="workspace")

    rep = sub.add_parser("report", help="rebuild summary.md from a results.csv")
    rep.add_argument("csv", nargs="?", default="eval/results/results.csv")

    args = p.parse_args()
    if args.cmd == "targets":
        listing = make_targets(args.n, args.seed, Path(args.out), make_runner(args.renderer, Path(args.workspace)), args.species)
        print(f"Wrote {len(listing)} targets to {args.out}")
    elif args.cmd == "run":
        asyncio.run(run_async(args))
    else:
        print(report_markdown(read_results(Path(args.csv))))


if __name__ == "__main__":
    main()
