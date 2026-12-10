"""Benchmark harness: run the agent on targets with known parameters and compare ablations.

A target folder (made by eval/make_targets.py) holds tNNN_front.png, tNNN_three_quarter.png and
tNNN_spec.json (the true spec), plus targets.json listing id and species. For every target and config:

  score       HELD-OUT score: the agent's best spec re-grown from fresh seeds (never seen during the session),
              averaged and compared with the target front view
  search_score the score the session itself reported; it is biased upwards because the search picks the
              best of many candidates on the same seeds (selection_gap = search_score - score)
  oracle      the held-out score of the TRUE spec, grown from seeds other than the target's (the best a
              reconstruction can expect)
  normalised  score / oracle (1.0 = as good as knowing the true parameters)
  params      parameter recovery (benchmark.param_report)

The nodes are the same functions the LangGraph app runs; here they are driven in graph order without
the approval/export step, so the harness needs neither langgraph nor a human.
"""

from __future__ import annotations

import csv
import json
import statistics
import time
from dataclasses import asdict, replace
from pathlib import Path

from .agent.nodes import ORDER, AgentSettings, make_nodes, route_after_critic
from .benchmark import param_report

CONFIGS: dict[str, dict] = {
    "full": {},
    "no_fill": {"measurement_fill": False},
    "no_search": {"structure_search": False, "foliage_search": False},
    "no_critic": {"max_critic_iterations": 1},
    "planner_only": {"measurement_fill": False, "structure_search": False, "foliage_search": False,
                     "max_critic_iterations": 1},
    "free_type": {"lock_archetype": False},
    "margin": {"lock_archetype": False, "switch_margin": 0.03},
}
DESCRIPTIONS = {
    "full": "planners + measurement fill-in + render-and-test search + critic; the planner's archetype is kept",
    "no_fill": "planner numbers are kept (no values measured from the target)",
    "no_search": "no structure/foliage search or calibration",
    "no_critic": "stops after the searches",
    "planner_only": "the LLM planners alone, one shot",
    "free_type": "full, but the search and critic may change the archetype",
    "margin": "free_type, but changing archetype or crown shape must win by 0.03 more than other changes",
}
HELD_OUT_OFFSET = 500   # seed offset for held-out scoring; search uses seed + 1000*k, the noise floor seed + 1 + 1000*k
PROMPT = "Reconstruct the plant shown in the target images as closely as possible."


def settings_for(config: str, base: AgentSettings | None = None) -> AgentSettings:
    return replace(base or AgentSettings(), **CONFIGS[config])


def load_targets(folder: Path) -> list[dict]:
    folder = Path(folder)
    out = []
    for t in json.loads((folder / "targets.json").read_text()):
        out.append({**t, "images": {"front": str((folder / f"{t['id']}_front.png").resolve()),
                                    "three_quarter": str((folder / f"{t['id']}_three_quarter.png").resolve())},
                    "truth": json.loads((folder / f"{t['id']}_spec.json").read_text())})
    return out


async def run_agent(nodes: dict, state: dict, max_turns: int = 20) -> dict:
    """Drive the nodes in graph order (no approval/export)."""
    def merge(update):
        for k, v in update.items():
            state[k] = state.get(k, []) + v if k in ("history", "notes") else v

    for name in ORDER[:ORDER.index("critic")]:
        merge(await nodes[name](state))
    for _ in range(max_turns):
        merge(await nodes["critic"](state))
        if route_after_critic(state) != "evaluate":
            break
        merge(await nodes["evaluate"](state))
    return state


async def held_out_score(tools, spec: dict, target_front: str, seeds: int) -> float:
    """Score a spec on fresh seeds: spec.seed + 500 + 1000*k, which neither the search nor the noise floor used."""
    fresh = {**spec, "seed": (spec["seed"] + HELD_OUT_OFFSET) % (2**31 - 1)}
    r = await tools.call("score_variants", {"specs": [fresh], "target_image": target_front, "seeds": seeds})
    if not r.get("ok") or not r["results"][0].get("ok"):
        raise RuntimeError(f"held-out scoring failed: {r}")
    return r["results"][0]["score_mean"]


async def oracle_score(tools, target: dict, seeds: int) -> float:
    # the target was grown from truth.seed; the held-out seeds are offset from it, so never the same plant
    return await held_out_score(tools, target["truth"], target["images"]["front"], seeds)


async def evaluate_target(llm, tools, target: dict, config: str, settings: AgentSettings, oracle: float,
                          eval_seeds: int = 4) -> dict:
    t0 = time.time()
    nodes = make_nodes(llm, tools, settings, None)
    row = {"id": target["id"], "species": target["species"], "config": config, "oracle": round(oracle, 4)}
    try:
        s = await run_agent(nodes, {"prompt": PROMPT, "target_images": target["images"], "history": [], "notes": []})
    except Exception as e:  # a failed session is a result, not a crash of the benchmark
        return {**row, "ok": False, "error": f"{type(e).__name__}: {e}", "seconds": round(time.time() - t0, 1)}
    best = s["best"]
    held = await held_out_score(tools, best["spec"], target["images"]["front"], eval_seeds)
    row.update({
        "ok": True, "score": round(held, 4), "search_score": round(best["score"], 4),
        "selection_gap": round(best["score"] - held, 4), "normalised": round(held / oracle, 4),
        "floor": round(s.get("floor") or 0.0, 4), "critic_turns": s.get("iteration", 0),
        "search_renders": s.get("search_renders", 0), "reverts": s.get("reverts", 0),
        "repairs": s.get("repairs", 0), "overrules": s.get("overrules", 0),
        "stop_reason": s.get("stop_reason", ""), "seconds": round(time.time() - t0, 1),
        **param_report(best["spec"], target["truth"]),
    })
    row["_session"] = {"spec": best["spec"], "notes": s.get("notes", []),
                       "history": [{k: h.get(k) for k in ("stage", "source", "iteration", "score", "changed")} for h in s["history"]]}
    return row


async def run_benchmark(llm_factory, tools, targets: list[dict], configs: list[str], base: AgentSettings | None = None,
                        out: Path | None = None, log=print, eval_seeds: int = 4) -> list[dict]:
    """llm_factory(config, target) -> llm, so scripted tests can give each session its own script.
    Agent and oracle are both scored on `eval_seeds` held-out seeds."""
    base = base or AgentSettings()
    oracles, rows = {}, []
    for target in targets:
        oracles[target["id"]] = await oracle_score(tools, target, eval_seeds)
        for config in configs:
            row = await evaluate_target(llm_factory(config, target), tools, target, config,
                                        settings_for(config, base), oracles[target["id"]], eval_seeds)
            rows.append(row)
            log(f"{target['id']} {target['species']:8s} {config:13s} "
                + (f"score {row['score']:.3f}  oracle {row['oracle']:.3f}  norm {row['normalised']:.2f}  {row['seconds']}s"
                   if row["ok"] else f"FAILED {row['error']}"))
            if out:
                write_results(rows, out, base)
    return rows


# ---------------------------------------------------------------- reporting

FIELDS = ["id", "species", "config", "ok", "score", "search_score", "selection_gap", "oracle", "normalised", "floor", "archetype_correct",
          "crown_shape_correct", "width_ratio_rel_error", "trunk_ratio_abs_error", "gravitropism_abs_error",
          "density_abs_error", "leaf_color_error", "critic_turns", "search_renders", "reverts", "repairs",
          "overrules", "seconds", "stop_reason", "error"]


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


def summarise(rows: list[dict]) -> dict:
    by_config: dict[str, dict] = {}
    for config in dict.fromkeys(r["config"] for r in rows):
        rs = [r for r in rows if r["config"] == config]
        ok = [r for r in rs if r["ok"]]
        by_config[config] = {
            "n": len(rs), "completed": len(ok),
            "score": _mean([r["score"] for r in ok]), "normalised": _mean([r["normalised"] for r in ok]),
            "selection_gap": _mean([r.get("selection_gap") for r in ok]),
            "normalised_median": statistics.median([r["normalised"] for r in ok]) if ok else None,
            "reach_95": _mean([r["normalised"] >= 0.95 for r in ok]),
            "archetype_acc": _mean([r["archetype_correct"] for r in ok]),
            "crown_shape_acc": _mean([r["crown_shape_correct"] for r in ok]),
            "width_err": _mean([r["width_ratio_rel_error"] for r in ok]),
            "trunk_err": _mean([r["trunk_ratio_abs_error"] for r in ok]),
            "density_err": _mean([r["density_abs_error"] for r in ok]),
            "color_err": _mean([r["leaf_color_error"] for r in ok]),
            "seconds": _mean([r["seconds"] for r in ok]), "search_renders": _mean([r["search_renders"] for r in ok]),
            "species": {sp: _mean([r["normalised"] for r in ok if r["species"] == sp])
                        for sp in dict.fromkeys(r["species"] for r in rows)},
        }
    return by_config


def _f(x, fmt):
    return "–" if x is None else format(x, fmt)


def report_markdown(rows: list[dict], settings: AgentSettings | None = None) -> str:
    summ = summarise(rows)
    configs = list(summ)
    species = list(next(iter(summ.values()))["species"]) if summ else []
    n_targets = len({r["id"] for r in rows})
    lines = [f"# Benchmark: {n_targets} targets x {len(configs)} configs", ""]
    if settings:
        lines += [f"Settings: seeds {settings.seeds}, critic iterations {settings.max_critic_iterations}, "
                  f"floor fraction {settings.floor_fraction}, min gain {settings.min_gain}.", ""]
    lines += ["Scores are held out: the final spec is re-grown from fresh seeds. normalised = agent score / oracle score "
              "(the true spec, also on fresh seeds). reach 95% = share of targets with normalised >= 0.95. "
              "Sel. gap = in-session score minus held-out score (the search's selection bias).", "",
              "| Config | Done | Score | Normalised | Median | Reach 95% | Sel. gap | Archetype | Crown shape | Width err | "
              "Trunk err | Density err | Colour err | Renders | Time (s) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in configs:
        s = summ[c]
        lines.append(f"| {c} | {s['completed']}/{s['n']} | {_f(s['score'], '.3f')} | {_f(s['normalised'], '.3f')} | "
                     f"{_f(s['normalised_median'], '.3f')} | {_f(s['reach_95'], '.0%')} | {_f(s['selection_gap'], '+.3f')} | "
                     f"{_f(s['archetype_acc'], '.0%')} | "
                     f"{_f(s['crown_shape_acc'], '.0%')} | {_f(s['width_err'], '.0%')} | {_f(s['trunk_err'], '.3f')} | "
                     f"{_f(s['density_err'], '.3f')} | {_f(s['color_err'], '.1f')} | {_f(s['search_renders'], '.0f')} | "
                     f"{_f(s['seconds'], '.0f')} |")
    lines += ["", "## Normalised score by species", "",
              "| Species | " + " | ".join(configs) + " |", "|---|" + "---|" * len(configs)]
    for sp in species:
        lines.append(f"| {sp} | " + " | ".join(_f(summ[c]["species"].get(sp), ".3f") for c in configs) + " |")
    lines += ["", "## Configs", ""] + [f"- **{c}**: {DESCRIPTIONS.get(c, '')}" for c in configs]
    failed = [r for r in rows if not r["ok"]]
    if failed:
        lines += ["", "## Failed sessions", ""] + [f"- {r['id']} ({r['config']}): {r['error']}" for r in failed]
    return "\n".join(lines) + "\n"


def write_results(rows: list[dict], out: Path, settings: AgentSettings | None = None) -> None:
    out = Path(out)
    (out / "sessions").mkdir(parents=True, exist_ok=True)
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        if "_session" in r:
            (out / "sessions" / f"{r['id']}_{r['config']}.json").write_text(json.dumps(r["_session"], indent=1))
    (out / "summary.md").write_text(report_markdown(rows, settings))
    (out / "summary.json").write_text(json.dumps({"settings": asdict(settings) if settings else None,
                                                  "configs": summarise(rows)}, indent=1))


def read_results(path: Path) -> list[dict]:
    def conv(k, v):
        if v in ("", None):
            return None
        if k in ("ok", "archetype_correct", "crown_shape_correct"):
            return v == "True"
        if k in ("id", "species", "config", "stop_reason", "error"):
            return v
        return float(v)
    with open(path) as f:
        return [{k: conv(k, v) for k, v in row.items()} for row in csv.DictReader(f)]
