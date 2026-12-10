"""Plant reconstruction agents as plain async functions over a state dict (graph.py wires them).

  measure_target      MCP measure_plant on the target's front view
  structure_planner   LLM: archetype, crown shape, stems, trunk, leaf type; measured values filled in
  structure_search    render-and-test: other crown shapes / archetypes / widths, then one calibration step
  foliage_planner     LLM: branch levels, drooping, density, leaf size, colours
  foliage_search      render-and-test: drooping, density, leaf size, branch count, curvature
  noise_floor         how similar two seeds of the current spec are: the best score it can reach
  evaluate            mean score over seeds + notes, overlay and a three-quarter render for the critic
  critic              LLM: revise the spec, or stop at the noise floor; an edit that lowers the score is
                      reverted and the critic continues from the best spec (the loop can only climb)
  approval, exporter  human-in-the-loop before the only destructive tool

Every score is averaged over seeds (MCP score_variants), so randomness cannot pick a winner.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Callable

from ..spec import apply_measurements, foliage_of, merge, structure_of, template_foliage, validate_spec
from .llm import StructuredLLM, image_block
from .prompts import CRITIC, FOLIAGE_PLANNER, STRUCTURE_PLANNER, Critique, FoliagePlan, StructurePlan, to_json
from .search import calibrate, foliage_candidates, structure_candidates
from .tools import McpTools


class SpecRepairError(RuntimeError):
    pass


@dataclass
class AgentSettings:
    seeds: int = 2                  # seeds per candidate in every comparison
    max_critic_iterations: int = 3
    floor_fraction: float = 0.95    # stop when the score reaches this share of the noise floor
    min_gain: float = 0.01          # a search alternative must beat the current spec by this much
    measurement_fill: bool = True   # overwrite the planner's numbers with values measured from the target
    structure_search: bool = True
    lock_archetype: bool = True     # the planner's archetype is kept: not searched, and critic edits may not change it
                                    # (benchmark: same held-out score, archetype 100% vs 62% correct)
    switch_margin: float = 0.0      # extra gain a search candidate needs to change the archetype or crown shape
    foliage_search: bool = True
    max_repairs: int = 3
    resolution: int = 384


def diff(old: dict | None, new: dict) -> str:
    def flat(d, p=""):
        out = {}
        for k, v in (d.items() if isinstance(d, dict) else enumerate(d)):
            out.update(flat(v, f"{p}{k}.") if isinstance(v, (dict, list)) else {f"{p}{k}": v})
        return out
    if old is None:
        return ""
    a, b = flat(old), flat(new)
    ch = [f"{k}: {a.get(k)} -> {b.get(k)}" for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
    return ", ".join(ch) if ch else "nothing"


async def structured_with_repair(llm, messages, schema, to_spec, max_repairs, check=None):
    msgs, last = list(messages), ""
    for attempt in range(max_repairs + 1):
        parsed, err = await asyncio.to_thread(llm, msgs, schema)
        if parsed is not None:
            spec, errors = validate_spec(to_spec(parsed))
            if spec is not None and check:
                errors = check(spec.model_dump(mode="json"), parsed)
                spec = None if errors else spec
            if spec is not None:
                return parsed, spec.model_dump(mode="json"), attempt
            err = "; ".join(errors)
            msgs = msgs + [{"role": "assistant", "content": parsed.model_dump_json()}]
        last = err or "unknown error"
        msgs = msgs + [{"role": "user", "content": f"That answer is invalid: {last}\nReturn a corrected answer."}]
    raise SpecRepairError(f"no valid spec after {max_repairs} repairs: {last}")


def _goal(state) -> list[dict]:
    blocks = []
    if state.get("prompt"):
        blocks.append({"type": "text", "text": f"Request: {state['prompt']}"})
    for view, path in (state.get("target_images") or {}).items():
        blocks += [{"type": "text", "text": f"Target, {view} view:"}, image_block(path)]
    if state.get("target_measure"):
        blocks.append({"type": "text", "text": "Measurements of the target (calibrated, reliable):\n"
                       + state["target_measure"]["summary"]})
    return blocks


def make_nodes(llm: StructuredLLM, tools: McpTools, settings: AgentSettings, ask_human: Callable | None):
    async def score(specs: list[dict], target: str) -> list[dict]:
        out = await tools.call("score_variants", {"specs": specs, "target_image": target, "seeds": settings.seeds,
                                                  "resolution": settings.resolution})
        if not out.get("ok"):
            raise RuntimeError(f"score_variants failed: {out.get('errors')}")
        return out["results"]

    async def search(state, spec, candidates, label):
        """Score the current spec and all candidates (seed-averaged); keep the best if it clearly wins."""
        front = state["target_images"]["front"]
        res = await score([spec] + [c for _, c in candidates], front)
        base = res[0]["score_mean"] if res[0].get("ok") else 0.0
        def needed(c):  # changing what kind of plant it is must win by more than a parameter tweak
            switch = c["archetype"] != spec["archetype"] or c["crown_shape"] != spec["crown_shape"]
            return settings.min_gain + (settings.switch_margin if switch else 0.0)
        scored = [(r["score_mean"], lab, c, r) for (lab, c), r in zip(candidates, res[1:]) if r.get("ok")]
        winners = [t for t in scored if t[0] > base + needed(t[2])]
        best = max(winners or scored, key=lambda t: t[0]) if scored else None
        notes = [f"{label}: current {base:.3f}"]
        if best and winners:
            notes.append(f"{label}: {best[1]} ({base:.3f} -> {best[0]:.3f})")
            return best[2], best[0], best[3], notes, len(candidates) + 1, 1
        return spec, base, res[0], notes + [f"{label}: kept (best alternative {best[0]:.3f} {best[1]})" if best else ""], len(candidates) + 1, 0

    async def measure_target(state):
        front = (state.get("target_images") or {}).get("front")
        if not front:
            return {}
        m = await tools.call("measure_plant", {"image_path": front})
        if not m.get("ok") or m.get("empty"):
            raise RuntimeError(f"could not measure the target: {m.get('errors') or m.get('summary')}")
        return {"target_measure": m}

    async def structure_planner(state):
        tm = state.get("target_measure") or {}
        content = _goal(state) + [{"type": "text", "text": "Propose the plant's structure."}]
        messages = [{"role": "system", "content": STRUCTURE_PLANNER}, {"role": "user", "content": content}]

        def to_spec(p):
            st = p.structure.model_dump(mode="json")
            spec = merge(st, template_foliage(st["archetype"]))
            return apply_measurements(spec, tm)[0] if tm and settings.measurement_fill else spec

        parsed, spec, repairs = await structured_with_repair(llm, messages, StructurePlan, to_spec, settings.max_repairs)
        return {"spec": spec, "repairs": repairs, "notes": [f"structure planner: {parsed.rationale}"]}

    async def structure_search(state):
        if not settings.structure_search or not state.get("target_measure"):
            return {}
        spec, s, res, notes, n, ch = await search(state, state["spec"], structure_candidates(state["spec"], settings.lock_archetype), "structure search")
        renders, changes = n, ch
        cal, cal_notes = calibrate(spec, res.get("measurements_mean") or {}, state["target_measure"])
        if cal_notes:
            r = (await score([cal], state["target_images"]["front"]))[0]
            renders += 1
            if r.get("ok") and r["score_mean"] >= s - settings.min_gain:
                notes += [f"calibration: {n_}" for n_ in cal_notes] + [f"calibration: {s:.3f} -> {r['score_mean']:.3f}"]
                spec, s, changes = cal, r["score_mean"], changes + 1
        rec = {"stage": "structure", "iteration": 0, "spec": spec, "score": s, "changed": diff(state["spec"], spec),
               "source": "structure search"}
        return {"spec": spec, "history": [rec], "notes": [n_ for n_ in notes if n_],
                "search_renders": state.get("search_renders", 0) + renders * settings.seeds,
                "search_changes": state.get("search_changes", 0) + changes}

    async def foliage_planner(state):
        spec = state["spec"]
        tm = state.get("target_measure") or {}
        content = _goal(state) + [{"type": "text", "text": (
            f"Fixed structure:\n{to_json(structure_of(spec))}\n\nCurrent (template) foliage:\n{to_json(foliage_of(spec))}\n\n"
            + (f"Measured foliage colour estimate: {tm.get('foliage_color_estimate')}; crown density "
               f"{tm.get('density')}; foliage below mid-crown {tm.get('low_foliage_share')}.\n" if tm else "")
            + "Propose the foliage.")}]
        messages = [{"role": "system", "content": FOLIAGE_PLANNER}, {"role": "user", "content": content}]
        parsed, new, repairs = await structured_with_repair(
            llm, messages, FoliagePlan, lambda p: merge(structure_of(spec), p.foliage.model_dump(mode="json"), spec),
            settings.max_repairs)
        return {"spec": new, "repairs": state.get("repairs", 0) + repairs, "notes": [f"foliage planner: {parsed.rationale}"]}

    async def foliage_search(state):
        if not settings.foliage_search or not state.get("target_measure"):
            return {}
        spec, notes, renders, changes, s = state["spec"], [], 0, 0, None
        prior = next((h["spec"] for h in reversed(state.get("history", [])) if h.get("source") == "structure search"), None)
        for round_ in range(2):  # up to two greedy rounds
            cands = foliage_candidates(spec)
            if round_ == 0 and prior is not None and prior != spec:
                # the planner's foliage must beat the template foliage it replaced, or it is dropped
                cands = [("keep the structure stage's template foliage", prior)] + cands[:18]
            spec, s, _, n_notes, n, ch = await search(state, spec, cands, "foliage search")
            notes += n_notes
            renders += n
            changes += ch
            if not ch:
                break
        rec = {"stage": "foliage", "iteration": 0, "spec": spec, "score": s, "changed": diff(state["spec"], spec),
               "source": "foliage search"}
        return {"spec": spec, "history": [rec], "notes": [n_ for n_ in notes if n_],
                "search_renders": state.get("search_renders", 0) + renders * settings.seeds,
                "search_changes": state.get("search_changes", 0) + changes}

    async def noise_floor(state):
        if not state.get("target_measure"):
            return {"iteration": 0}
        spec = state["spec"]
        ref = await tools.call("render_plant", {"spec": spec, "views": ["front"], "resolution": settings.resolution})
        if not ref.get("ok"):
            raise RuntimeError(f"render_plant failed: {ref.get('errors')}")
        other = {**spec, "seed": (spec["seed"] + 1) % (2**31 - 1)}
        r = (await score([other], ref["renders"]["front"]))[0]
        return {"floor": r["score_mean"], "iteration": 0,
                "notes": [f"noise floor: two seeds of this spec score {r['score_mean']:.3f} against each other"]}

    async def evaluate(state):
        spec, it = state["spec"], state.get("iteration", 0)
        view = await tools.call("render_plant", {"spec": spec, "views": ["front", "three_quarter"], "resolution": 512})
        if not view.get("ok"):
            raise RuntimeError(f"render_plant failed: {view.get('errors')}")
        rec = {"stage": "critic", "iteration": it, "spec": spec, "renders": view["renders"], "score": None,
               "changed": diff(state["history"][-1]["spec"] if state.get("history") else None, spec)}
        targets = state.get("target_images") or {}
        if "front" in targets:
            r = (await score([spec], targets["front"]))[0]
            c = await tools.call("compare_to_target", {"render_path": view["renders"]["front"], "target_path": targets["front"]})
            rec.update({"score": r["score_mean"], "spread": r["score_spread"], "notes": c.get("notes", []),
                        "overlay": c.get("overlay")})
        best = state.get("best")
        if best is None or rec["score"] is None or (best.get("score") is not None and rec["score"] > best["score"]):
            best = rec
        return {"history": [rec], "best": best}

    async def critic(state):
        last, it = state["history"][-1], state.get("iteration", 0)
        floor = state.get("floor")
        best = state.get("best") or last
        reverted = None
        if last["score"] is not None and best.get("score") is not None and last["score"] < best["score"] - settings.min_gain:
            # the previous edit made things worse: continue from the best spec instead
            reverted = (f"Your previous change lowered the score from {best['score']:.3f} to {last['score']:.3f}, so it was "
                        f"reverted (it changed: {last['changed']}). Try a different change from the spec below.")
            last = best
        if last["score"] is not None and floor and last["score"] >= settings.floor_fraction * floor:
            return {"done": True, "spec": last["spec"],
                    "stop_reason": f"score {last['score']:.3f} reached {settings.floor_fraction:.0%} of the noise floor {floor:.3f}"}
        if it + 1 >= settings.max_critic_iterations:
            return {"done": True, "spec": last["spec"], "stop_reason": "max critic iterations reached",
                    "reverts": state.get("reverts", 0) + (1 if reverted else 0)}
        content = _goal(state)
        for view, path in last["renders"].items():
            content += [{"type": "text", "text": f"Current reconstruction, {view} view:"}, image_block(path)]
        if last.get("overlay"):
            content += [{"type": "text", "text": "Outline overlay (RED = missing, BLUE = extra):"}, image_block(last["overlay"])]
        scores = [f"{h.get('source') or h['stage']} {h['iteration']}: {h['score']:.3f}" for h in state["history"] if h.get("score") is not None]
        content.append({"type": "text", "text": (
            f"Current spec:\n{to_json(last['spec'])}\n\n"
            + (f"Score (mean over seeds) {last['score']:.3f}; noise floor {floor:.3f}.\n" if last["score"] is not None and floor else "")
            + "Measured differences, largest first:\n- " + "\n- ".join(last.get("notes") or ["n/a (no target image)"])
            + f"\nScore history: {'; '.join(scores) or 'none'}\n"
            + (f"\n{reverted}\n" if reverted else "")
            + (f"\nThe archetype is fixed to {last['spec']['archetype']}; do not change it.\n" if settings.lock_archetype else "")
            + "\nReturn the revised spec.")})
        messages = [{"role": "system", "content": CRITIC}, {"role": "user", "content": content}]
        keep_seed = lambda p: {**p.spec.model_dump(mode="json"), "seed": last["spec"]["seed"]}
        arch = last["spec"]["archetype"]
        check = ((lambda sp, p: [] if p.matches_goal or sp["archetype"] == arch else
                  [f"archetype is fixed to {arch} for this session; change other parameters"])
                 if settings.lock_archetype else None)
        parsed, spec, repairs = await structured_with_repair(llm, messages, Critique, keep_seed, settings.max_repairs, check)
        overrules = 0
        if (parsed.matches_goal or spec == last["spec"]) and last["score"] is not None and floor and last["score"] < 0.85 * floor:
            retry = messages + [{"role": "assistant", "content": parsed.model_dump_json()},
                                {"role": "user", "content": (f"The score {last['score']:.3f} is well below the noise floor "
                                                             f"{floor:.3f}: a visible difference remains (see the notes). Change something.")}]
            parsed, spec, more = await structured_with_repair(llm, retry, Critique, keep_seed, settings.max_repairs, check)
            repairs, overrules = repairs + more, 1
        update = {"repairs": state.get("repairs", 0) + repairs, "overrules": state.get("overrules", 0) + overrules,
                  "reverts": state.get("reverts", 0) + (1 if reverted else 0),
                  "notes": ([f"critic {it}: reverted the previous edit (score {state['history'][-1]['score']:.3f} < best {best['score']:.3f})"]
                            if reverted else []) + [f"critic {it}: {parsed.assessment} Issues: {parsed.issues}"]}
        if parsed.matches_goal or spec == last["spec"]:
            return {**update, "spec": last["spec"], "done": True, "stop_reason": "critic judged it a match"}
        return {**update, "spec": spec, "iteration": it + 1}

    async def approval(state):
        if ask_human is None:
            return {"approved": False}
        best = state["best"]
        answer = ask_human({"question": "Export the best reconstruction to a .blend file?", "score": best["score"],
                            "floor": state.get("floor"), "renders": best["renders"]})
        return {"approved": bool(answer)}

    async def exporter(state):
        return {"export_result": await tools.call("export_blend", {"spec": state["best"]["spec"], "name": state["export_name"]})}

    return {"measure_target": measure_target, "structure_planner": structure_planner, "structure_search": structure_search,
            "foliage_planner": foliage_planner, "foliage_search": foliage_search, "noise_floor": noise_floor,
            "evaluate": evaluate, "critic": critic, "approval": approval, "exporter": exporter}


ORDER = ["measure_target", "structure_planner", "structure_search", "foliage_planner", "foliage_search",
         "noise_floor", "evaluate", "critic"]


def route_after_critic(state: dict) -> str:
    return "approval" if state.get("done") else "evaluate"
