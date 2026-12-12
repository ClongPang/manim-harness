# Benchmarks

| File | Tasks | Description |
| --- | ---: | --- |
| `manim_bench_mini.json` | 15 | Curated stratified set (5 easy / 5 medium / 5 hard) |
| `manibench_pilot.json` | 12 | **ManiBench** Pilot ([`nabin2004/ManiBench`](https://github.com/nabin2004/ManiBench), MIT): 3Blue1Brown-style teaching scenes with per-task VLM rubrics |
| `manim_bench_v1.json` | 100 | Official **ManimBench (v1)** test split, converted from [`SuienR/ManimBench-v1`](https://huggingface.co/datasets/SuienR/ManimBench-v1) |

## `manim_bench_v1.json`

- **Source**: `SuienR/ManimBench-v1` test split (mirrored in [`SuienS/manim-trainer`](https://github.com/SuienS/manim-trainer) as `data/manim_sft_dataset_test_v2.parquet`).
- **License**: CC BY-NC-SA 4.0 (non-commercial, share-alike; attribution required).
- **Difficulty mapping**: `Basic -> easy` (60), `Intermediate -> medium` (35), `Advanced -> hard` (5). The original label is kept in `source_type`.
- **Categories** (derived deterministically from the reference code's AST): `text_tex` 22, `geometry` 20, `plotting_axes` 16, `tables_matrices` 9, `updater_motion` 8, `graph_network` 7, `transform_animation` 6, `3d_geometry` 5, `animation` 5, `camera_zoom` 2.
- **Schema**: `id` (`mbNNN_<scene_snake_case>`), `difficulty`, `category`, `prompt` (human-reviewed description), `expected_concepts` (Manim symbols used by the reference code, max 8), `source`, `source_type`, `scene_name`, `reference_code` (ground-truth Manim CE code; not shown to the generator).

### Re-import

```bash
uv run --with pyarrow python scripts/import_manimbench_v1.py \
  --input path/to/manim_sft_dataset_test_v2.parquet \
  --output benchmarks/manim_bench_v1.json
# omit --input to download the parquet from GitHub automatically
```

### Usage

```bash
# Hard subset
uv run manim-harness eval --benchmark benchmarks/manim_bench_v1.json --variant v3 --difficulty hard --out eval_outputs_v1

# First 20 tasks, resumable (skips completed non-error tasks recorded in summary.json)
uv run manim-harness eval --benchmark benchmarks/manim_bench_v1.json --variant v0 --offset 0 --limit 20 --resume --out eval_outputs_v1

# Filter by category or specific task IDs
uv run manim-harness eval --benchmark benchmarks/manim_bench_v1.json --category plotting_axes
uv run manim-harness eval --benchmark benchmarks/manim_bench_v1.json --task-id mb001_show_increasing_subsets_scene

# Offline VLM grading of baselines
uv run manim-harness report --out eval_outputs_v1 --grade-baseline --benchmark benchmarks/manim_bench_v1.json
```

## `manibench_pilot.json`

- **Source**: `nabin2004/ManiBench` Pilot dataset (schema v2.0, 12 problems `MB-001`..`MB-012`), MIT license.
- **Difficulty mapping**: level <=2 -> easy (2), level 3 -> medium (5), level >=4 -> hard (5); original level kept in `source_type`.
- **Rubric fields**: `pedagogical_intent`, `required_visual_events` (critical ones prefixed `[CRITICAL]`), `coverage_requirements`, `common_failure_modes`, `version_conflict_notes`.
- **Automatic VLM rubric injection**: when a task has rubric fields, `report --grade-baseline` / `--grade-all` passes `BenchmarkTask.format_vlm_rubric()` to the offline VLM judge (so the judge checks required visual events without leaking ground-truth rubrics into the generator/in-loop reviewer during `eval`). Tasks without rubric fields (mini, v1) behave identically.

```bash
python3 scripts/import_manibench.py --input path/to/ManiBench_Pilot_Dataset.json --output benchmarks/manibench_pilot.json
uv run manim-harness eval --benchmark benchmarks/manibench_pilot.json --variant all --out eval_outputs_manibench --fresh-memory
uv run manim-harness report --out eval_outputs_manibench --grade-baseline --benchmark benchmarks/manibench_pilot.json
```

## Leak-Free Evaluation Protocol (`EMB@K` + Heterogeneous Judge)

To avoid **judge == player** bias and **same-task memory leakage**, run held-out split evaluation with a frozen memory snapshot and an independent external judge:

```bash
# 1. Warm up episodic memory on the first 40 tasks of ManimBench v1
uv run manim-harness eval --benchmark benchmarks/manim_bench_v1.json \
  --variant v3 --offset 0 --limit 40 --fresh-memory \
  --memory-db data/emb_v1_40.db --out eval_v1_warmup

# 2. Evaluate V0..V3 on the held-out 60 tasks using the FROZEN memory snapshot (read-only)
uv run manim-harness eval --benchmark benchmarks/manim_bench_v1.json \
  --variant all --offset 40 --limit 60 --resume \
  --memory-db data/emb_v1_40.db --freeze-memory --out eval_v1_heldout

# 3. Re-grade ALL variants (v0..v3) with an independent heterogeneous VLM judge (outputs 95% Wilson CI)
uv run manim-harness report --out eval_v1_heldout \
  --benchmark benchmarks/manim_bench_v1.json \
  --grade-all --judge-model gemini/gemini-2.5-flash --judge-api-key "$GEMINI_API_KEY"
```

### Reporting Guarantees
- **Locked Denominator `N`**: `Visual Pass`, `Render Pass`, and `Avg Visual Score` always divide by all `N` benchmark tasks (infra errors and ungraded tasks count as `0`), preventing inflated pass rates.
- **Mixed-Judge Warning**: If variants in `ablation_report.md` were scored by different judges (e.g., `V0/V1` offline vs. `V2/V3` in-loop), `report` emits a warning banner; run `report --grade-all --judge-model <model>` to align all variants under one external judge.
