"""End-to-end agent tests: scripted LLM, in-process MCP server, preview renderer (no Blender, no API key).
The driver follows graph.ORDER and route_after_critic, like the LangGraph wiring."""

import anyio
import pytest

from flora.agent.nodes import ORDER, AgentSettings, make_nodes, route_after_critic
from flora.agent.prompts import Critique, FoliagePlan, StructurePlan
from flora.agent.tools import McpTools
from flora.mcp_server import create_server
from flora.spec import FoliageFields, PlantSpecFields, StructureFields, foliage_of, preset, structure_of

from .conftest import ScriptedLLM


async def drive(nodes, state):
    def merge(u):
        for k, v in u.items():
            state[k] = state.get(k, []) + v if k in ("history", "notes") else v
    for name in ORDER[:-1]:
        merge(await nodes[name](state))
    for _ in range(20):
        merge(await nodes["critic"](state))
        if route_after_critic(state) == "approval":
            break
        merge(await nodes["evaluate"](state))
    merge(await nodes["approval"](state))
    if state.get("approved"):
        merge(await nodes["exporter"](state))
    return state


def run(runner, llm, settings, state, ask=None):
    async def main():
        async with McpTools.in_process(create_server(runner)) as tools:
            return await drive(make_nodes(llm, tools, settings, ask), state)
    try:
        return anyio.run(main)
    except BaseExceptionGroup as g:
        e = g
        while isinstance(e, BaseExceptionGroup):
            e = e.exceptions[0]
        raise e


def plan_structure(**over):
    st = structure_of(preset("maple").model_dump(mode="json"))
    return StructurePlan(rationale="r", structure=StructureFields.model_validate({**st, **over}))


def plan_foliage(name="maple", **over):
    return FoliagePlan(rationale="r", foliage=FoliageFields.model_validate({**foliage_of(preset(name).model_dump(mode="json")), **over}))


def match():
    return Critique(assessment="close", issues=[], matches_goal=True, spec=PlantSpecFields())


@pytest.fixture
def birch_target(runner):
    r = runner.render(preset("birch", seed=77), views=("front", "three_quarter"))
    return r.renders


def test_measurements_and_search_fix_a_wrong_first_guess(runner, birch_target):
    # The planners guess a spherical maple-like tree, 0.8 wide; the target is a narrow birch.
    llm = ScriptedLLM([plan_structure(crown_width_ratio=0.8, crown_shape="spherical"),
                       plan_foliage("maple"), match()])
    s = run(runner, llm, AgentSettings(seeds=2), {"target_images": birch_target, "export_name": "b"})
    assert len(llm.outputs) <= 1          # the critic is skipped if the searches already reach the noise floor
    tm = s["target_measure"]
    assert tm["aspect"] < 0.55
    assert s["history"][0]["source"] == "structure search"
    assert s["best"]["spec"]["crown_width_ratio"] < 0.6                      # measured width replaced the guess
    assert any(n.startswith("structure search") for n in s["notes"]) and any(n.startswith("foliage search") for n in s["notes"])
    assert 0.5 < s["floor"] <= 1.0
    assert s["best"]["score"] >= 0.8 * s["floor"]                             # close to what seeds of one spec reach
    assert s["search_renders"] > 20


def test_repair_text_mode_and_export(runner):
    bad = plan_structure(archetype="palm", leaf_type="broad")                 # palms need fronds -> repair
    good = plan_structure(archetype="palm", leaf_type="frond", stems=1, crown_shape="spherical", trunk_ratio=0.85,
                          trunk_radius=0.2, height=10)
    llm = ScriptedLLM([bad, good, plan_foliage("palm"), match()])
    asked = []
    s = run(runner, llm, AgentSettings(), {"prompt": "a coconut palm", "target_images": {}, "export_name": "palm_1"},
            ask=lambda p: asked.append(p) or True)
    assert s["repairs"] == 1 and "frond" in llm.calls[1][0][-1]["content"]
    assert s["best"]["score"] is None and set(s["best"]["renders"]) == {"front", "three_quarter"}
    assert s["stop_reason"] == "critic judged it a match"
    assert asked and s["export_result"]["ok"] and s["export_result"]["path"].endswith("palm_1.blend")


def test_critic_overruled_when_far_below_the_noise_floor(runner):
    # No search: a pine survives as the guess for a maple target; the score is far below the noise floor,
    # yet the critic says "match" and is sent back once.
    target = runner.render(preset("maple", seed=31), views=("front", "three_quarter")).renders
    pine = structure_of(preset("pine").model_dump(mode="json"))
    llm = ScriptedLLM([StructurePlan(rationale="r", structure=StructureFields.model_validate(pine)),
                       plan_foliage("pine"), match(),
                       Critique(assessment="fix", issues=["it is a broadleaf"], matches_goal=False,
                                spec=PlantSpecFields.model_validate(preset("maple").model_dump(mode="json"))),
                       match(), match()])
    s = run(runner, llm, AgentSettings(structure_search=False, foliage_search=False, lock_archetype=False),
            {"target_images": target, "export_name": "x"})
    assert s["overrules"] == 1
    assert "well below the noise floor" in llm.calls[3][0][-1]["content"]
    scores = [h["score"] for h in s["history"] if h["stage"] == "critic"]
    assert scores[-1] > scores[0] + 0.1                                       # the forced revision helped


def test_search_candidates_are_valid():
    from flora.agent.search import foliage_candidates, structure_candidates
    for name in ("maple", "pine", "palm", "shrub"):
        spec = preset(name).model_dump(mode="json")
        sc, fc = structure_candidates(spec), foliage_candidates(spec)
        assert sc and all(c != spec for _, c in sc + fc)
        assert len(sc) + 1 <= 20 and len(fc) + 1 <= 20                        # fits one score_variants call at 2 seeds


def test_foliage_planner_cannot_lose_the_structure_stage_score(runner):
    target = runner.render(preset("oak", seed=123), views=("front",)).renders
    oak = structure_of(preset("oak").model_dump(mode="json"))
    bad = plan_foliage("willow", leaf_density=0.2)                 # drooping, sparse: wrong for an oak
    llm = ScriptedLLM([StructurePlan(rationale="r", structure=StructureFields.model_validate(oak)), bad, match(), match()])
    s = run(runner, llm, AgentSettings(max_critic_iterations=1), {"target_images": target, "export_name": "x"})
    structure_score = next(h["score"] for h in s["history"] if h.get("source") == "structure search")
    foliage_score = next(h["score"] for h in s["history"] if h.get("source") == "foliage search")
    assert foliage_score >= structure_score - 0.011
    assert any("keep the structure stage's template foliage" in n for n in s["notes"])


def test_critic_edit_that_lowers_the_score_is_reverted(runner):
    target = runner.render(preset("maple", seed=31), views=("front",)).renders
    maple = structure_of(preset("maple").model_dump(mode="json"))
    pine = PlantSpecFields.model_validate(preset("pine").model_dump(mode="json"))
    llm = ScriptedLLM([StructurePlan(rationale="r", structure=StructureFields.model_validate(maple)), plan_foliage("maple"),
                       Critique(assessment="try a conifer", issues=["?"], matches_goal=False, spec=pine),   # makes it worse
                       match()])
    s = run(runner, llm, AgentSettings(structure_search=False, foliage_search=False, floor_fraction=1.5, lock_archetype=False),
            {"target_images": target, "export_name": "x"})
    assert s["reverts"] == 1
    assert "lowered the score" in " ".join(b.get("text", "") for b in llm.calls[3][0][1]["content"])
    assert s["best"]["spec"]["archetype"] == "broadleaf" and s["spec"]["archetype"] == "broadleaf"
