# Agentic Procedural Plants

**Procedural trees and plants for Blender, and LLM agents that rebuild a plant from a photo-like image or a short description.**

- A **parametric plant generator** (twenty-one species presets, from maple and palm to apple, cypress, bamboo, pampas grass and clipped hedges, in any season) that runs in plain Python and renders in Blender, from close-up detail to parks of thousands of low-poly plants.
- **Measurement tools** that describe a plant image by what stays stable across random seeds: outline, proportions, crown density, drooping, trunk and colour.
- **LangGraph agents**, connected to the generator through an **MCP server**, that infer a plant's parameters from a target image: LLM planners decide what kind of plant it is, measurements and render-and-test search set the numbers, and a critic refines the result.
- A **benchmark** with known ground truth, oracle-normalised scores, held-out seeds and ablations.

![All species in full detail and low-poly (each scaled to the same height)](docs/gallery.png)

| Low-poly park | The same park at full detail |
|---|---|
| ![A park of 400 low-poly plants](docs/park.png) | ![The same 400 plants at full detail](docs/park_full.png) |

*400 plants of mixed species, seeds and sizes, in low-poly (about 500–1,400 faces a plant, for large scenes) and full detail (about 4,000–16,000 faces, for close views); the same seed gives the same park plant for plant.*

![A closer view of 36 full-detail plants](docs/park_full_close.png)

## Results at a glance

On 24 benchmark targets (random varieties of the eight species, rendered in Blender), the agent with `gpt-5.6-luna`:

- reaches **0.975 of the oracle score**, the similarity that the *true* parameters reach, scored on fresh seeds the agent never saw;
- identifies the **plant type in 24 of 24** targets and the crown shape in 58%;
- takes about **50 s and 70 renders** per reconstruction.

In the ablation study, the LLM planners alone reached 0.88 of the oracle; render-and-test search contributed most of the gain. Details and caveats are in [Benchmark](#benchmark).

## Why plants are harder than buildings

This project is the companion of [agentic-procedural-buildings](https://github.com/ihossain-cu/agentic-procedural-buildings), which applies the same idea, *inverse procedural modelling*, to buildings. Plants add one difficulty: they are random by nature. Two trees grown from identical parameters with different seeds never match pixel for pixel. So the agents match **statistics** (crown outline, density, trunk proportion, colour) rather than images, and every score is judged against a **noise floor**: how similar two individuals of the same correct plant are. That floor is 0.85 for a maple but only 0.64 for a palm, whose random fronds make each individual quite different.

## How it works

### Generator

A plant is a parametric program (`flora/spec.py`), in the spirit of Weber and Penn's tree model:

- **Trunk:** height, radius, taper, lean, random kinks; several stems for shrubs.
- **Up to three branch levels**, each with a child count, angle from the parent and its variation, length ratio, curvature and segment count, plus phyllotaxis.
- **Crown shape:** spherical, hemispherical, conical, columnar, tapered columnar, flame or inverse conical; it sets branch length by height and so gives the crown its outline.
- **Gravitropism:** branches rise (poplar) or droop (willow).
- **Foliage:** broad-leaf clusters, needle sprays or palm fronds, with density, size and two colours.
- **Seed:** a different individual of the same species.
- **Detail:** `full` for close-ups and target images; `lowpoly` (at most 2,000 faces) for large scenes.
- **Seasons, flowers and fruit (flora 0.7, optional):** see below.

**Species presets.** maple, oak, birch, poplar, willow, pine, palm and shrub (the eight of the benchmark), and since flora 0.7 apple, cherry, olive, cypress, spruce, lilac, hydrangea, ground cover, grass, pampas, bamboo, box hedge and privet hedge. The benchmark, the seed study and the measurement calibration use only the first eight (`BENCH_SPECIES`), so their targets and numbers are unchanged.

**Seasons, leaf outlines, flowers and fruit (flora 0.7).** All of these are optional fields whose default (null) draws the plant exactly as before. A test checks that the meshes of the eight original presets, at both levels of detail, flat and textured, hash the same as in flora 0.6, and that the benchmark targets are unchanged.

- `season`: null (summer, as before), spring, summer, autumn or winter. Deciduous plants turn lighter and sparser in spring, take `leaves.autumn_color` in autumn (the original presets have typical autumn colours, used only when a season is asked for), and are bare in winter. Conifers, palms and plants with `leaves.evergreen` don't change. **The branches stay the same all year:** a winter tree has the same skeleton as its summer self (tested).
- `leaves.shape`: diamond (null), ovate, lanceolate, lobed or palmate. Each leaf card becomes that outline (8 to 18 corners, still one face per card), at the same position, so the plant's layout and face count don't change. The outlines are geometry, not textures, so they show in Workbench too.
- `flowers` {density, size, colour, bloom season} and `fruit` {density, size, colour}: blossom as five-petalled star cards and fruit as small octahedra (8 faces) on the outer twigs. Low-poly plants show blossom by colouring a share of the crown-clump faces (no extra faces) and carry at most 40 fruit (320 faces). They draw from their own random streams, so adding or removing them leaves every leaf in place. They show only in their season: fruit in summer and autumn, flowers in their bloom season. Not on conifers or palms.
- Raw meshes get two more material roles, `flower` and `fruit`, **only when the plant shows them**; every other plant keeps exactly bark, leaf and leaf_alt.

![The flora 0.7 trees and shrubs in full detail and low-poly, Blender Workbench](docs/gallery_new.png)

![Maple, cherry, apple and lilac in spring, summer, autumn and winter, Blender Workbench](docs/seasons.png)

*Cherry and apple blossom in spring before most of their leaves; lilac flowers in spring; the trees keep their branches in winter. Apples (8 cm) are only a few pixels at this scale.*

**Grasses, bamboo and hedges (flora 0.7).** Three new archetypes:

- `grass`: a tuft of arching blades from one point (no branches; `leaves.type` "blade", `leaves.size` is the blade width, negative gravitropism arches the blades over). The tuft is scaled exactly to the spec's height and width. Flowers become plumes on stalks (pampas). Grasses keep their blades all year and turn straw-coloured in autumn and winter.
- `bamboo`: a clump of up to 40 straight culms of varied height (`stems`, the only archetype allowed more than 12), with leafy twigs on the upper part; ringed bark by default. Low-poly bamboo uses three-sided culms with two crown clumps each (1,066 faces).
- `hedge`: a clipped hedge along x, set by the new `hedge` block (`length` 0.5–12 m, `profile` box or rounded); height is the hedge's height and `crown_width_ratio` its depth / height. Full detail plants shrubs every 45 cm, clips their branches and leaves to the profile and covers the clipped faces with leaf cards. Low-poly hedges are a few slightly uneven prisms of the profile: 18 faces for a 3 m box hedge, 33 for a 4 m rounded one, made to be instanced along garden fronts.

![Grasses, bamboo and hedges in full detail and low-poly, Blender Workbench](docs/gallery_grass_hedge.png)

The archetype search (`free_type`) still switches only among broadleaf, conifer, palm and shrub, so the benchmark studies are unchanged; the planner picks grass, bamboo or hedge.

Faces per plant for the new trees and shrubs: 524 to 1,926 at low detail (budget 2,000), 2,633 to 9,552 at full detail; for grasses, bamboo and hedges 18 to 1,066 at low detail and 450 to 13,139 at full detail. Building the eight new trees and shrubs takes 0.18 s at low detail and 0.46 s at full detail, the same as the eight original ones (0.19 s and 0.43 s); the five grasses, bamboo and hedges take 0.07 s and 0.53 s. The 2,000-plant stress scene (`flora.stress`, Blender 5.3.1, now three seeds of all 21 species) builds in 2.1 s and renders in 6.1 s at 512 px (1.77 million faces), against 1.2 s and 6.4 s (1.70 million faces, 8 species) before.

**Width and height are calibrated per plant.** The generator grows the skeleton, measures it, rescales branch reach and regrows, so width and height land within about 5% of the spec. When an agent asks for a crown 8 m wide, it gets one.

The geometry is plain Python (no Blender needed, unit-tested); Blender only writes the meshes and renders. Identical plants share one mesh, so **2,000 low-poly plants (1.7 million faces) build and render in 3.7 s**.

### Measurements

`flora/measure.py` reads a front-view image and reports:

- **outline:** width in ten height bands;
- **proportions:** width/height, where the foliage starts and ends;
- **crown density:** the filled share of the crown outline;
- **drooping:** the share of foliage below mid-crown;
- **trunk:** width, lean, and the number of stems at the ground;
- **colour:** foliage and wood colours.

Calibrated against Blender renders, the estimates recover the spec within a few percent: width/height within 0.05, foliage start within 0.08, trunk radius within 15%, foliage colour within 14/255 per channel. `compare` combines a crown-envelope IoU with weighted feature distances into a score from 0 to 1, draws an outline overlay, and writes plain-language notes for the critic, largest first, such as *"Outline in the upper third of the height is narrower than the target by 22%."*

**Seed study** (`python -m flora.seed_study`, 8 species × 6 seeds): the same spec with different seeds scores 0.80 on average, different species 0.43, and the species is identified from a single other individual in 38 of 40 cases. Width/height varies 14 times more between species than between seeds; where the foliage starts, 11 times. A software preview renderer gives the same numbers to within 0.02, so tests and fast searches can run without Blender.

### MCP server

`python -m flora.mcp_server` exposes the generator to any MCP client (LangGraph, a desktop assistant, an IDE agent):

| Tool | Kind | Purpose |
|---|---|---|
| `get_plant_schema`, `list_presets`, `get_preset` | read-only | Spec schema and species presets |
| `validate_plant` | read-only | Check a spec; errors are written for an LLM to fix |
| `render_plant` | sandboxed | Build and render in Blender |
| `measure_plant` | read-only | The measurements above, with a readable summary |
| `compare_to_target` | sandboxed | Envelope IoU, feature distances, notes, overlay image |
| `score_variants` | sandboxed | Render candidates over several seeds; mean and spread of the score per candidate |
| `export_blend` | destructive | Save a `.blend` (agents ask a human first) |

File access is confined to a workspace, and candidates are always compared over several seeds, so one lucky seed cannot make a wrong spec win.

### Reconstruction agents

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

The LLMs decide **what kind of plant** it is; measurements and search set **the numbers**.

1. **Structure planner (LLM, vision):** plant type, crown shape, stems, trunk character, leaf type.
2. **Measured values filled in:** crown width, bare-trunk fraction, trunk radius, foliage and bark colour.
3. **Structure search:** every other crown shape and the width ±12%, each scored over several seeds, then one calibration step that corrects width and bare-trunk fraction by their measured error. The plant type stays as planned (see the identity study below).
4. **Foliage planner (LLM):** branch levels, drooping, density, leaf size, colours.
5. **Foliage search:** drooping, density, leaf size, branch count and curvature alternatives. The template foliage is always one of the candidates, so the planner's foliage is kept only if it scores better.
6. **Noise floor:** two seeds of the current spec scored against each other, measured per plant.
7. **Critic (LLM, vision):** sees both images, the outline overlay and the notes, and stops at 95% of the noise floor. An edit that lowers the score is reverted, and the critic is told by how much; a critic that declares a match far below the floor is sent back once.
8. **Human approval** before the only destructive tool, the export.

Invalid LLM output is fed back with the validation errors for self-repair. The guards in steps 5 and 7 came from live runs: in an early oak reconstruction the planner's own foliage scored 0.66 against 0.79 for the template it replaced, and the critic oscillated between two crown widths, lowering the score each time.

```bash
cp .env.example .env    # add OPENAI_API_KEY and FLORA_MODEL
python -m flora.cli --target-front target_front.png --target-three-quarter target_tq.png
python -m flora.cli --prompt "a weeping willow by a pond"
python -m flora.cli --target-front target_front.png --renderer preview    # without Blender
```

## Benchmark

**Targets.** `flora.benchmark` samples varieties of each species: the preset with its height, crown width, bare trunk, drooping, density, leaf colours, branch count and seed changed at random. Each target is rendered from the front and three-quarter views, and its true spec is kept.

**Oracle.** A reconstruction can never match a random plant exactly, so its score is divided by the score of the **true spec grown from other seeds**, against the same target: `normalised = agent / oracle`, where 1.0 means as good as knowing the true parameters.

**Held-out scoring.** The search picks the best of many candidates on the same seeds, which makes a session's own score optimistic. The benchmark re-grows the final spec from fresh seeds that the session never used and scores the oracle the same way. The difference is reported as the *selection gap*.

### Plant-type study (held-out, 4 fresh seeds)

| Agent | Normalised | Reach 95% | Selection gap | Plant type | Crown shape | Trunk err | Density err |
|---|---|---|---|---|---|---|---|
| **plant type locked (default)** | 0.975 | 79% | +0.015 | **100%** | **58%** | 0.069 | 0.159 |
| plant type free to change | 0.979 | 83% | +0.023 | 62% | 38% | 0.087 | 0.090 |
| free, with a 0.03 switching margin | 0.967 | 75% | +0.023 | 75% | 46% | 0.077 | 0.117 |

*Reach 95%: share of targets with a normalised score of at least 0.95.*

- **A better image match is not a better parameter match.** When the search may change the plant type, it sometimes picks another type that looks the same from the front (on willows, shrubs, palms and a poplar), and only 62% of plant types are right.
- **Locking the plant type costs no measurable similarity.** Per target, locked minus free averages −0.003 (bootstrap 95% interval −0.018 to +0.011; locked better on 10 of 24), while plant-type accuracy rises to 100% and crown-shape accuracy from 38% to 58%. Locked is the default.
- **A switching margin is not enough:** it recovers only part of the accuracy and scores slightly lower.
- **Held-out scoring matters:** sessions overstate their own score by about 0.02 because of selection.

### Ablations (first run)

| Agent | Normalised | Reach 95% | Colour err | Renders | Time (s) |
|---|---|---|---|---|---|
| full | 1.018 | 100% | 9.7 | 75 | 52 |
| no measured values | 1.000 | 88% | 17.1 | 70 | 52 |
| no search | 0.927 | 33% | 10.4 | 0 | 27 |
| no critic | 1.016 | 92% | 9.7 | 73 | 43 |
| planners only | 0.882 | 17% | 19.9 | 0 | 17 |

This run predates held-out scoring and the plant-type lock, so the search configurations carry the selection gap of about +0.02 shown above (the planners-only and no-search rows involve no selection). The comparison still shows where the gains come from:

- **Render-and-test search does most of the work:** without it, the share of targets within 95% of the oracle falls from 100% to 33%.
- **Measured values mainly fix colour:** without them the leaf-colour error almost doubles.
- **The critic adds little on average** but lifts the last few targets over 95%; most sessions reach the noise floor before it is needed.

### Quick runs with flora 0.7 (2026-12-12, gpt-5.6-luna, held-out, 4 fresh seeds)

| Targets | Config | Normalised | Median | Reach 95% | Plant type | Crown shape | Renders | Time (s) |
|---|---|---|---|---|---|---|---|---|
| first 8 benchmark targets (`--limit 8`) | full | 0.969 | 0.965 | 75% | 100% | 62% | 68 | 62 |
| | planner only | 0.896 | 0.921 | 0% | 100% | 75% | 0 | 21 |
| one of each flora 0.7 species (13 targets) | full | 0.982 | 0.986 | 85% | 92% | 62% | 62 | 51 |
| | planner only | 0.904 | 0.917 | 31% | 100% | 62% | 0 | 20 |

- **The eight benchmark species score as before**: 0.969 on the first 8 targets, against 0.975 on all 24 in the plant-type study.
- **The new species reconstruct as well as the old ones.** This is their first agent run: `python -m flora.bench targets --n 13 --species apple cherry olive cypress spruce lilac hydrangea groundcover grass pampas bamboo box_hedge privet_hedge --out eval/targets_new`. The full agent lifts every species except cherry over the planner alone. Cherry scored 1.034 with the full agent and 1.065 with the planner alone, both above the oracle. The lowest are lilac (0.938) and grass (0.944).
- **One plant type was missed**: the full agent kept the hydrangea's score at 0.990 but with the wrong plant type, where the planner alone had it right.
- **The width error means nothing on hedges** (1.43 and 2.82): a hedge's crown width is its length, not a ratio to height. On the other 11 new species it averages 0.08.
- One run, 13 targets: a difference of one target is 8 points of "reach 95%".

Raw per-target results are in [`docs/results/`](docs/results/).

```bash
python -m flora.bench targets --n 24                                     # sample and render targets
python -m flora.bench run --configs full planner_only --limit 8          # quick look
python -m flora.bench run --configs full no_fill no_search no_critic planner_only
python -m flora.bench run --configs full free_type margin --out eval/results_identity
python -m flora.bench report docs/results/identity_study.csv             # rebuild a table
```

## Quick start

Requires Python 3.10+ and Blender 4.x or 5.x (`blender` on your PATH, or `BLENDER_PATH`). The agents need an OpenAI API key and a vision-capable model.

```bash
git clone https://github.com/ihossain-cu/agentic-procedural-plants && cd agentic-procedural-plants
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest -q                                  # 135 tests, no Blender or API key needed
python -m flora.smoke                      # every species, full detail
python -m flora.smoke --detail lowpoly     # the version used in large scenes
python -m flora.stress --n 2000            # a park of 2,000 low-poly plants: build and render times
python -m flora.preview oak oak.png        # software preview, no Blender
python -m flora.gallery                    # re-render the figures in docs/ (--only park_full for the high-detail parks)
python -m flora.mcp_server                 # MCP server (stdio)
```

## Use in other projects

Install the package (`pip install -e .`, or `pip install -e ".[agent]"` for the agents) and use `flora.export` for plain meshes: vertices, faces, a material per face and the material colours, in metres, with the base at the origin.

```python
from flora.export import catalog, raw_mesh

specs = catalog({"oak": 3, "pine": 2}, seed=1)        # random low-poly varieties of each species
meshes = {key: raw_mesh(spec) for key, spec in specs.items()}
```

**Textured plants (flora 0.6).** `raw_mesh(spec, textured=True)` also writes `uvs` (one [u, v] per face corner) and a `pbr` descriptor per material, in the format of the buildings project. Bark UVs run around the stem (metres of the base circumference) and along it (arc length); leaf cards, needle sprays and fronds use their own 0–1 space, and low-poly crown clumps a planar projection. The vertices and faces are identical with and without UVs (tested on every preset at both details). The bark style comes from the new optional `bark` field (smooth, furrowed, plated, peeling, ringed) or, when it is null, from the plant's kind: palms ringed, conifers plated, pale bark peeling, shrubs smooth, other trees furrowed. `blender/pbr_materials.py` turns these into procedural node trees for Eevee and Cycles; Workbench still uses the flat colours, so the measurements, seed studies and benchmark are unchanged (an oak rendered in Workbench before and after differs by 0 pixels). Low-poly plants stay within 2,000 faces. Building all 8 presets takes 0.18 s flat and 0.21 s textured at low detail, 0.42 s and 0.63 s at full detail.

![Oak, birch, pine and palm with bark and leaf textures, Cycles](docs/materials_cycles.png)

**Seasonal catalogues (flora 0.7).** `catalog(species, seed, season="autumn")` returns the same varieties (same sizes and seeds) in a season, with each original species' typical autumn colour; `season=None` is the catalogue as before.

[agentic-procedural-buildings](https://github.com/ihossain-cu/agentic-procedural-buildings) uses this for street trees, parks and courtyards in its town scenes.

## Project layout

```
flora/spec.py            plant specification (Pydantic), validation, species presets
flora/season.py          seasons, flowers and fruit: what a plant looks like at a time of year
flora/geometry.py        growth model and mesh in plain Python
flora/preview.py         software preview renderer
flora/blender_runner.py  headless Blender runner: one plant, a batch, or a scene of placed plants
flora/measure.py         measurements and comparison from front-view images
flora/seed_study.py      stability of the measurements across seeds and species
flora/mcp_server.py      MCP server: generator, measurements, seed-averaged scoring
flora/agent/             LangGraph agents: planners, searches, noise floor, critic, approval
flora/cli.py             reconstruction command
flora/benchmark.py       benchmark targets with known parameters, parameter recovery
flora/evaluation.py      benchmark harness: oracle, held-out scoring, ablations, reports
flora/bench.py           benchmark command (targets, run, report)
flora/export.py          plain meshes and species catalogues for other projects
flora/smoke.py, stress.py, gallery.py   species gallery, large-scene test, README figures
blender/build_plant.py   mesh writing and rendering inside Blender
tests/                   unit and end-to-end tests (preview renderer and scripted LLM)
docs/                    figures and raw benchmark results
```

## Limitations

- **Synthetic targets only.** Targets are rendered with the same generator; real photos would need segmentation of the plant from its background.
- **The plant-type lock trusts the planner.** It named every plant type correctly on this benchmark, but the targets are varieties of eight species; on unusual plants a wrong first guess cannot be corrected unless the lock is turned off (`free_type`).
- **With the plant type fixed, the search fits the outline partly through leaf density,** whose error rises from 0.09 to 0.16.
- **One front view** cannot separate some shapes that differ only in depth.
- **The measurements take foliage to be green.** Autumn leaves, blossom and fruit count as wood in `flora.measure`, so the foliage colour, crown base and trunk estimates are unreliable for those plants. The benchmark never shows them; rebuilding an autumn or flowering plant from an image is untested.
- **Hedges are straight.** A hedge is one straight run; corners and curves are made by placing several (as the town scenes do along lot fronts).
- **Flowers are generic.** Every blossom is the same five-petalled star; lilac panicles and hydrangea heads differ only in size and colour.
