"""Benchmark sampler and harness, end to end with the preview renderer and a schema-driven fake LLM."""

import anyio
import pytest

from flora.agent.nodes import AgentSettings
from flora.agent.prompts import Critique, FoliagePlan, StructurePlan
from flora.agent.tools import McpTools
from flora.bench import make_targets
from flora.benchmark import param_report, sample_targets
from flora.evaluation import CONFIGS, load_targets, read_results, run_benchmark, settings_for, summarise, write_results
from flora.mcp_server import create_server
from flora.agent.nodes import make_nodes
from flora.spec import BENCH_SPECIES, PRESETS, FoliageFields, PlantSpecFields, StructureFields, preset, structure_of, template_foliage, validate_spec

from .conftest import ScriptedLLM


def test_sampler_is_valid_balanced_and_deterministic():
    a = sample_targets(40, seed=3)
    assert [sp for sp, _ in a[:len(BENCH_SPECIES)]] == list(BENCH_SPECIES)   # new presets stay out of the benchmark
    assert all(validate_spec(s.model_dump(mode="json"))[0] is not None for _, s in a)
    assert [s.model_dump() for _, s in a] == [s.model_dump() for _, s in sample_targets(40, seed=3)]
    maples = [s for sp, s in a if sp == "maple"]
    assert len({s.height for s in maples}) == len(maples)          # real variation, not copies of the preset
    assert all(s.archetype.value == "palm" for sp, s in a if sp == "palm")


def test_param_report_errors():
    t = sample_targets(1)[0][1].model_dump(mode="json")
    p = {**t, "crown_width_ratio": t["crown_width_ratio"] * 1.5, "crown_shape": "conical",
         "leaves": {**t["leaves"], "color": "#000000"}}
    r = param_report(p, t)
    assert r["archetype_correct"] and not r["crown_shape_correct"]
    assert r["width_ratio_rel_error"] == pytest.approx(0.5, abs=1e-3)
    assert r["leaf_color_error"] > 50


def test_ablation_settings():
    assert settings_for("planner_only") == AgentSettings(measurement_fill=False, structure_search=False,
                                                         foliage_search=False, max_critic_iterations=1)
    assert settings_for("no_fill", AgentSettings(seeds=3)).seeds == 3
    assert set(CONFIGS) == {"full", "no_fill", "no_search", "no_critic", "planner_only", "free_type", "margin"}
    assert settings_for("full").lock_archetype and not settings_for("free_type").lock_archetype
    assert settings_for("margin").switch_margin == 0.03 and not settings_for("margin").lock_archetype


class GuessingLLM:
    """Plans the right archetype but a deliberately wrong width, shape and trunk; the critic declares a match.
    So any gain over planner_only comes from measurement fill-in and search."""

    def __init__(self, truth):
        self.truth, self.calls = truth, []

    def __call__(self, messages, schema):
        self.calls.append(schema.__name__)
        if schema is StructurePlan:
            st = {**structure_of(self.truth), "crown_width_ratio": round(min(self.truth["crown_width_ratio"] * 1.7, 2.0), 3),
                  "trunk_ratio": 0.0 if self.truth["archetype"] != "palm" else 0.8,
                  "seed": 5}
            return StructurePlan(rationale="guess", structure=StructureFields.model_validate(st)), None
        if schema is FoliagePlan:
            return FoliagePlan(rationale="template", foliage=FoliageFields.model_validate(template_foliage(self.truth["archetype"]))), None
        return Critique(assessment="fine", issues=[], matches_goal=True, spec=PlantSpecFields()), None


@pytest.fixture
def targets(runner, tmp_path):
    make_targets(3, seed=1, out=tmp_path / "targets", runner=runner, species=["maple", "pine", "shrub"], resolution=384)
    return load_targets(tmp_path / "targets")


def test_make_targets_writes_images_and_truth(targets):
    assert [t["species"] for t in targets] == ["maple", "pine", "shrub"]
    for t in targets:
        assert all(p.endswith(".png") for p in t["images"].values())
        assert validate_spec(t["truth"])[0] is not None


def test_harness_runs_ablations_and_reports(runner, targets, tmp_path):
    llms = {}

    def factory(config, target):
        llms[(target["id"], config)] = GuessingLLM(target["truth"])
        return llms[(target["id"], config)]

    async def main():
        async with McpTools.in_process(create_server(runner, extra_read_roots=[tmp_path])) as tools:
            return await run_benchmark(factory, tools, targets, ["full", "planner_only"], AgentSettings(seeds=2),
                                       out=tmp_path / "results", log=lambda *_: None)

    rows = anyio.run(main)
    assert len(rows) == 6 and all(r["ok"] for r in rows), [r.get("error") for r in rows]
    for r in rows:
        assert 0.3 < r["oracle"] <= 1.0 and r["normalised"] == pytest.approx(r["score"] / r["oracle"], abs=1e-3)
        assert r["selection_gap"] == pytest.approx(r["search_score"] - r["score"], abs=1e-3)
        assert r["archetype_correct"]
    only = {r["id"]: r for r in rows if r["config"] == "planner_only"}
    full = {r["id"]: r for r in rows if r["config"] == "full"}
    assert all(r["search_renders"] == 0 and r["critic_turns"] == 0 for r in only.values())
    assert all(llms[(i, "planner_only")].calls == ["StructurePlan", "FoliagePlan"] for i in only)
    # measurement fill-in and search repair the wrong width the planner guessed
    assert sum(r["width_ratio_rel_error"] for r in full.values()) < sum(r["width_ratio_rel_error"] for r in only.values())
    assert sum(r["normalised"] for r in full.values()) > sum(r["normalised"] for r in only.values())

    out = tmp_path / "results"
    md = (out / "summary.md").read_text()
    assert "| full |" in md and "| planner_only |" in md and "| pine |" in md and "Sel. gap" in md
    # the search's in-session scores are optimistic on average; held-out scores remove that
    assert sum(r["selection_gap"] for r in full.values()) > -0.03
    assert len(list((out / "sessions").glob("*.json"))) == 6
    back = read_results(out / "results.csv")
    assert summarise(back)["full"]["normalised"] == pytest.approx(summarise(rows)["full"]["normalised"], abs=1e-3)


def test_failed_session_is_recorded_not_raised(runner, targets, tmp_path):
    def broken(messages, schema):
        return None, "model unavailable"

    async def main():
        async with McpTools.in_process(create_server(runner, extra_read_roots=[tmp_path])) as tools:
            return await run_benchmark(lambda c, t: broken, tools, targets[:1], ["planner_only"],
                                       AgentSettings(seeds=1, max_repairs=1), log=lambda *_: None)

    rows = anyio.run(main)
    assert not rows[0]["ok"] and "model unavailable" in rows[0]["error"]
    write_results(rows, tmp_path / "r")
    assert "Failed sessions" in (tmp_path / "r" / "summary.md").read_text()


# ------------------------------------------------------------ identifiability and held-out scoring

class FakeTools:
    """score_variants returns a score chosen by a function of the spec; records every call."""

    def __init__(self, score_of):
        self.score_of, self.calls = score_of, []

    async def call(self, name, args):
        self.calls.append((name, args))
        assert name == "score_variants"
        return {"ok": True, "results": [{"ok": True, "score_mean": self.score_of(sp), "score_spread": 0.0,
                                         "measurements_mean": {}} for sp in args["specs"]]}


def maple_state():
    spec = preset("maple").model_dump(mode="json")
    return {"spec": spec, "target_measure": {"aspect": 0.8}, "target_images": {"front": "t.png"}, "history": [], "notes": []}


def search_once(settings, score_of):
    tools = FakeTools(score_of)
    nodes = make_nodes(None, tools, settings, None)
    return anyio.run(nodes["structure_search"], maple_state()), tools


def test_locked_archetype_is_not_searched():
    from flora.agent.search import structure_candidates
    spec = preset("maple").model_dump(mode="json")
    assert any(lab.startswith("archetype") for lab, _ in structure_candidates(spec))
    assert not any(lab.startswith("archetype") for lab, _ in structure_candidates(spec, lock_archetype=True))
    # a conifer that scores much better is still not chosen when locked
    out, _ = search_once(AgentSettings(lock_archetype=True), lambda sp: 0.9 if sp["archetype"] == "conifer" else 0.7)
    assert out["spec"]["archetype"] == "broadleaf"


def test_switch_margin_needs_a_bigger_win_to_change_plant_type():
    # conical scores 0.02 better than the current spherical crown: enough without a margin, not with 0.03
    score = lambda sp: 0.72 if sp["crown_shape"] == "conical" and sp["archetype"] == "broadleaf" else 0.70
    plain, _ = search_once(AgentSettings(lock_archetype=False), score)
    assert plain["spec"]["crown_shape"] == "conical"
    held, _ = search_once(AgentSettings(lock_archetype=False, switch_margin=0.03), score)
    assert held["spec"]["crown_shape"] == preset("maple").crown_shape.value
    # a width change needs only min_gain, margin or not
    wider = lambda sp: 0.72 if sp["crown_width_ratio"] > preset("maple").crown_width_ratio * 1.05 and sp["crown_shape"] == "spherical" else 0.70
    w, _ = search_once(AgentSettings(switch_margin=0.03), wider)
    assert w["spec"]["crown_width_ratio"] > preset("maple").crown_width_ratio


def test_locked_critic_cannot_change_archetype():
    pine = preset("pine").model_dump(mode="json")
    maple = preset("maple").model_dump(mode="json")
    llm = ScriptedLLM([Critique(assessment="a", issues=["x"], matches_goal=False, spec=PlantSpecFields.model_validate(pine)),
                       Critique(assessment="b", issues=["y"], matches_goal=False,
                                spec=PlantSpecFields.model_validate({**maple, "crown_width_ratio": 0.7}))])
    nodes = make_nodes(llm, FakeTools(lambda sp: 0.5), AgentSettings(lock_archetype=True), None)
    last = {"stage": "critic", "iteration": 0, "spec": maple, "renders": {}, "score": 0.6, "changed": "", "notes": []}
    out = anyio.run(nodes["critic"], {"history": [last], "best": last, "floor": 0.8, "iteration": 0, "notes": []})
    assert out["spec"]["archetype"] == "broadleaf" and out["spec"]["crown_width_ratio"] == 0.7
    assert out["repairs"] == 1 and "archetype is fixed" in llm.calls[1][0][-1]["content"]


def test_held_out_scoring_uses_unseen_seeds():
    from flora.evaluation import HELD_OUT_OFFSET, held_out_score
    tools = FakeTools(lambda sp: 0.5)
    spec = preset("maple", seed=42).model_dump(mode="json")
    assert anyio.run(held_out_score, tools, spec, "t.png", 4) == 0.5
    used = tools.calls[0][1]
    assert used["seeds"] == 4 and used["specs"][0]["seed"] == 42 + HELD_OUT_OFFSET
    # score_variants grows seed + 1000k; the search uses 42 + 1000k and the noise floor 43 + 1000k
    held = {42 + HELD_OUT_OFFSET + 1000 * k for k in range(4)}
    assert not held & ({42 + 1000 * k for k in range(6)} | {43 + 1000 * k for k in range(6)})
