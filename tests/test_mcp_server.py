import anyio
import pytest
from mcp import Client

from flora.mcp_server import create_server
from flora.spec import preset

MAPLE = preset("maple").model_dump(mode="json")


def call(runner, tool, args):
    async def main():
        async with Client(create_server(runner)) as c:
            res = await c.call_tool(tool, args)
            import json
            return json.loads("".join(getattr(x, "text", "") for x in res.content))
    return anyio.run(main)


def test_tools_and_annotations(runner):
    async def main():
        async with Client(create_server(runner)) as c:
            return {t.name: t.annotations for t in (await c.list_tools()).tools}
    tools = anyio.run(main)
    assert set(tools) == {"get_plant_schema", "list_presets", "get_preset", "validate_plant", "render_plant",
                          "measure_plant", "compare_to_target", "score_variants", "export_blend"}
    assert tools["export_blend"].destructive_hint is True and tools["measure_plant"].read_only_hint is True


def test_presets_and_validation(runner):
    assert "pine" in call(runner, "list_presets", {})["presets"]
    assert call(runner, "get_preset", {"name": "palm"})["spec"]["archetype"] == "palm"
    out = call(runner, "validate_plant", {"spec": {**MAPLE, "leaves": {**MAPLE["leaves"], "type": "frond"}}})
    assert out["ok"] is False and "only for palms" in out["errors"][0]


def test_render_measure_compare(runner):
    r = call(runner, "render_plant", {"spec": MAPLE, "views": ["front"]})
    m = call(runner, "measure_plant", {"image_path": r["renders"]["front"]})
    assert m["ok"] and m["aspect"] == pytest.approx(0.75, abs=0.08) and "summary" in m
    pine = call(runner, "render_plant", {"spec": preset("pine").model_dump(mode="json"), "views": ["front"]})
    c = call(runner, "compare_to_target", {"render_path": pine["renders"]["front"], "target_path": r["renders"]["front"]})
    assert c["ok"] and c["score"] < 0.7 and c["notes"] and c["overlay"].endswith(".png")


def test_score_variants_prefers_the_right_species_across_seeds(runner):
    target = runner.render(preset("maple", seed=99), views=("front",)).renders["front"]
    cands = [preset(n).model_dump(mode="json") for n in ("pine", "maple", "oak")] + [{**MAPLE, "levels": []}]
    out = call(runner, "score_variants", {"specs": cands, "target_image": target, "seeds": 3})["results"]
    assert out[3]["ok"] is False                                      # invalid spec reported, not rendered
    scores = [r["score_mean"] for r in out[:3]]
    assert scores.index(max(scores)) == 1                             # maple wins
    assert len(out[1]["renders"]) == 3 and out[1]["score_spread"] >= 0


def test_limits_and_sandbox(runner, tmp_path):
    outside = tmp_path / "x.png"
    outside.write_bytes(b"x")
    assert call(runner, "measure_plant", {"image_path": str(outside)})["ok"] is False
    assert call(runner, "score_variants", {"specs": [MAPLE] * 15, "target_image": str(outside), "seeds": 3})["ok"] is False
    assert call(runner, "export_blend", {"spec": MAPLE, "name": "../x"})["ok"] is False
    assert call(runner, "export_blend", {"spec": MAPLE, "name": "maple_01"})["path"].endswith("exports/maple_01.blend")
