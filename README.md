# Agentic Procedural Plants

**Procedural trees and plants for Blender, and LLM agents that rebuild a plant from an image or a short description.**

- A **parametric plant generator** with 21 species presets, from maple and palm to apple, cypress, bamboo, pampas grass and clipped hedges, in any season. It runs in plain Python and renders in Blender, from close-up detail to parks of thousands of low-poly plants.
- **Measurements** that describe a plant image by what stays stable across random seeds: outline, proportions, crown density, drooping, trunk and colour.
- **LangGraph agents**, connected to the generator through an **MCP server**, that infer a plant's parameters from a target image. LLMs decide what kind of plant it is, measurements and render-and-test search set the numbers, and a critic refines the result.
- A **benchmark** with known ground truth, oracle-normalised scores, held-out seeds and ablations.

![All species in full detail and low-poly (each scaled to the same height)](docs/gallery.png)

## Features

**Generator** (`flora/spec.py`, `flora/geometry.py`), in the spirit of Weber and Penn's tree model:

- **Trunk:** height, radius, taper, lean and kinks, or several stems for shrubs.
- **Up to three branch levels**, each with a child count, angle, length ratio, curvature and phyllotaxis.
- **Crown shape** (spherical, hemispherical, conical, columnar, tapered columnar, flame, inverse conical) and **gravitropism**, so branches rise like a poplar's or droop like a willow's.
- **Foliage:** broadleaf clusters with leaf outlines (ovate, lanceolate, lobed, palmate), needle sprays, palm fronds or grass blades.
- **Archetypes:** trees, shrubs, palms, grass tufts, bamboo clumps and clipped hedges (box or rounded profile, 0.5–12 m long).
- **Seasons, flowers and fruit:** spring blossom, autumn colours and bare winter branches. A tree keeps the same skeleton all year.
- **Calibrated size:** width and height land within about 5% of the spec, so a crown asked for at 8 m comes out 8 m wide.
- **Two levels of detail:** `full` (about 4,000–16,000 faces) for close views, and `lowpoly` (at most 2,000) for large scenes.
- **Textures:** optional bark and leaf UVs, five bark styles and procedural Eevee/Cycles materials. Workbench keeps the flat colours.
- **Deterministic:** the same spec and seed give the same plant, and the same park plant for plant.

| Seasons: maple, cherry, apple and lilac | Grasses, bamboo and hedges |
|---|---|
| ![Maple, cherry, apple and lilac in spring, summer, autumn and winter](docs/seasons.png) | ![Grasses, bamboo and hedges in full detail and low-poly](docs/gallery_grass_hedge.png) |

![The flora 0.7 trees and shrubs in full detail and low-poly](docs/gallery_new.png)

![Oak, birch, pine and palm with bark and leaf textures, Cycles](docs/materials_cycles.png)

| A park of 400 low-poly plants | The same park at full detail |
|---|---|
| ![A park of 400 low-poly plants](docs/park.png) | ![The same 400 plants at full detail](docs/park_full.png) |

*Identical plants share one mesh, so 2,000 low-poly plants of all 21 species (1.77 million faces) build in 2.1 s and render in 6.1 s in Blender 5.3.1. Figures are Blender Workbench, except the textured row (Cycles).*

## How it works

Plants are random by nature: two trees grown from the same parameters with different seeds never match pixel for pixel. So the agents match **statistics** (crown outline, density, trunk proportion, colour) rather than pixels, and every candidate is scored over several seeds. Every score is judged against a **noise floor**, how similar two individuals of the same correct plant are: 0.85 for a maple, but only 0.64 for a palm.

```mermaid
flowchart LR
    T[Target image] --> M[Measure target]
    M --> SP[Structure planner]
    SP --> SS[Structure search + calibration]
    SS --> FP[Foliage planner]
    FP --> FS[Foliage search]
    FS --> NF[Noise floor]
    NF --> E[Evaluate]
    E --> C[Critic]
    C -->|revise| E
    C -->|done| H{Human approval}
    H -->|yes| X[Export .blend]
```

1. **Structure planner (LLM, vision):** plant type, crown shape, stems, trunk and leaf type. Crown width, bare trunk, trunk radius and colours are filled in from measurements.
2. **Structure search:** the other crown shapes and the width ±12%, each scored over several seeds, then one calibration step.
3. **Foliage planner and search:** drooping, density, leaf size, branch count and curvature. The planner's foliage is kept only if it scores better than the template's.
4. **Critic (LLM, vision):** sees both images, an outline overlay and plain-language notes such as *"Outline in the upper third of the height is narrower than the target by 22%."* It stops at 95% of the noise floor, and an edit that lowers the score is reverted.
5. **Human approval** before the only destructive tool, the export.

## Example

```bash
cp .env.example .env    # add OPENAI_API_KEY and FLORA_MODEL
python -m flora.cli --prompt "a weeping willow by a pond"                                  # from a description
python -m flora.cli --target-front target_front.png --target-three-quarter target_tq.png   # from images
python -m flora.cli --target-front target_front.png --renderer preview                     # without Blender
```

Each run keeps its renders, overlays, measurements and critic notes in `workspace/runs/`.

## Results

On 24 benchmark targets (random varieties of the eight original species, rendered in Blender), with `gpt-5.6-luna`, scored on fresh seeds the agent never saw:

| | Result |
|---|---|
| Score relative to the oracle (the true parameters on other seeds) | **0.975** |
| Targets within 95% of the oracle | 79% |
| Plant type correct | **24 of 24** |
| Crown shape correct | 58% |
| Time and renders per plant | about 50 s, 70 renders |

**Where the gains come from** (ablation, first run):

| Agent | Score / oracle | Within 95% |
|---|---|---|
| Full agent | 1.02 | 100% |
| Without render-and-test search | 0.93 | 33% |
| LLM planners only | 0.88 | 17% |

Search does most of the work. Measured values mainly fix colour (without them the leaf-colour error almost doubles), and the critic lifts the last few targets over 95%. This first run predates held-out scoring, so its full-agent score is about 0.02 optimistic.

**Two findings worth knowing.** A better image match is not a better parameter match: when the search may change the plant type, it finds look-alikes and gets only 62% of types right, so the type the planner names is locked. This costs no measurable similarity (−0.003 on average, 95% interval −0.018 to +0.011). And a session's own score overstates the held-out score by about 0.02, because of selection.

**New species** (flora 0.7, 2026-12-12, one run): one target of each of the 13 new species scores **0.982** of the oracle (planner alone: 0.904), with 12 of 13 plant types right. The first 8 benchmark targets score 0.969, in line with the full benchmark.

Full tables and per-target results: [docs/DETAILS.md](docs/DETAILS.md#benchmark) and [`docs/results/`](docs/results/).

## Quick start

Requires Python 3.10+ and Blender 4.x or 5.x (`blender` on your PATH, or `BLENDER_PATH`). The agents need an OpenAI API key and a vision-capable model.

```bash
git clone https://github.com/ihossain-cu/agentic-procedural-plants && cd agentic-procedural-plants
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest -q                                  # 454 tests, no Blender or API key needed
python -m flora.smoke                      # every species, full detail (--detail lowpoly for large scenes)
python -m flora.preview oak oak.png        # software preview, no Blender
python -m flora.stress --n 2000            # a park of 2,000 low-poly plants: build and render times
python -m flora.gallery                    # re-render the figures in docs/
python -m flora.mcp_server                 # MCP server (stdio)
```

Benchmark:

```bash
python -m flora.bench targets --n 24                                  # sample and render targets
python -m flora.bench run --configs full planner_only --limit 8       # quick look
python -m flora.bench run --configs full no_fill no_search no_critic planner_only   # ablations
```

**MCP tools:** `get_plant_schema`, `list_presets`, `get_preset`, `validate_plant`, `measure_plant` (read-only); `render_plant`, `compare_to_target`, `score_variants` (sandboxed, workspace only); `export_blend` (destructive, needs human approval).

**Use in other projects.** `flora.export` gives plain meshes (vertices, faces, a material per face, colours; metres, base at the origin), optionally with UVs and material descriptors. [agentic-procedural-urban](https://github.com/ihossain-cu/agentic-procedural-urban) uses it for street trees, parks and hedges.

```python
from flora.export import catalog, raw_mesh

specs = catalog({"oak": 3, "pine": 2}, seed=1, season="autumn")   # random low-poly varieties
meshes = {key: raw_mesh(spec, textured=True) for key, spec in specs.items()}
```

## Version history

| Version | Change |
|---|---|
| 0.5 | Generator with eight species, measurements, MCP server, agents and benchmark: 0.975 of the oracle, 24 of 24 plant types |
| 0.6 | Bark and leaf UVs, bark styles and procedural materials; Workbench renders differ by 0 pixels |
| 0.7 | Thirteen new species, seasons, leaf outlines, flowers and fruit, grass, bamboo and hedge archetypes, seasonal catalogues. The eight original presets hash the same as in 0.6 |

The full notes on the generator, measurements, agents and benchmark studies are in [docs/DETAILS.md](docs/DETAILS.md).

## Project layout

```
flora/spec.py            plant specification (Pydantic), validation, species presets
flora/geometry.py        growth model and mesh in plain Python
flora/season.py          seasons, flowers and fruit
flora/measure.py         measurements and comparison from front-view images
flora/preview.py         software preview renderer
flora/mcp_server.py      MCP server: generator, measurements, seed-averaged scoring
flora/agent/             LangGraph agents: planners, searches, noise floor, critic, approval
flora/benchmark.py, evaluation.py, bench.py   benchmark targets, harness and command
flora/export.py          plain meshes and species catalogues for other projects
blender/                 mesh writing, rendering and procedural materials inside Blender
tests/                   unit and end-to-end tests (preview renderer and scripted LLM)
docs/                    figures, detailed notes and raw benchmark results
```

## Limitations

- **Synthetic targets only.** Real photos would need the plant segmented from its background.
- **The plant-type lock trusts the planner.** A wrong first guess cannot be corrected unless the lock is turned off (`free_type`).
- **One front view** cannot separate shapes that differ only in depth.
- **The measurements take foliage to be green.** Rebuilding an autumn, flowering or fruiting plant from an image is untested.
- **Hedges are straight runs**, and every flower is the same five-petalled star.
