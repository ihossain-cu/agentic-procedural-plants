# Benchmark results

Raw results behind the tables in the main README: one row per target and configuration, 24 targets (3 per species), Blender renders, `gpt-5.6-luna`.

| File | What it is |
|---|---|
| `ablation_first_run.csv` | Five ablations (`full`, `no_fill`, `no_search`, `no_critic`, `planner_only`). Scored **in session**, before held-out scoring existed, and with the archetype free to change (today's `free_type`). |
| `identity_study.csv` | `full` (archetype locked, the current default), `free_type` and `margin`, with **held-out** scores on 4 fresh seeds, the in-session score and the selection gap. |

In `identity_study.csv` the configurations are renamed to the current names: the run itself called the locked agent `lock_type` and the free agent `full`.

Rebuild a summary table from either file with:

```bash
python -m flora.bench report docs/results/identity_study.csv
```
