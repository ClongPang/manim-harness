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
uv run manim-harness eval --benchmark benchmarks/manim_bench_v1.json --difficulty hard --run-name v1_hard
uv run manim-harness eval --benchmark benchmarks/manim_bench_v1.json --offset 0 --limit 20 --run-name v1_first20
uv run manim-harness eval --benchmark benchmarks/manim_bench_v1.json --offset 0 --limit 20 --run-name v1_first20 --resume
uv run manim-harness eval --benchmark benchmarks/manim_bench_v1.json --category plotting_axes
uv run manim-harness report eval_outputs/v1_hard --grade --judge-model gemini/gemini-2.5-flash
```

## `manibench_pilot.json`

- **Source**: `nabin2004/ManiBench` Pilot dataset (schema v2.0, 12 problems `MB-001`..`MB-012`), MIT license.
- **Difficulty mapping**: level <=2 -> easy (2), level 3 -> medium (5), level >=4 -> hard (5); original level kept in `source_type`.
- **Rubric fields**: `pedagogical_intent`, `required_visual_events` (critical ones prefixed `[CRITICAL]`), `coverage_requirements`, `common_failure_modes`, `version_conflict_notes`.
- **Automatic VLM rubric injection**: when a task has rubric fields, `report <run_dir> --grade` passes `BenchmarkTask.format_vlm_rubric()` to the offline VLM judge (so the judge checks required visual events without leaking ground-truth rubrics into the generator/in-loop reviewer during `eval`). Tasks without rubric fields (mini, v1) behave identically.

```bash
python3 scripts/import_manibench.py --input path/to/ManiBench_Pilot_Dataset.json --output benchmarks/manibench_pilot.json
uv run manim-harness eval --benchmark benchmarks/manibench_pilot.json --fresh-memory --run-name manibench_pilot
uv run manim-harness report eval_outputs/manibench_pilot --grade --judge-model gemini/gemini-2.5-flash
```

## Leak-Free Evaluation Protocol

```bash
# Warm up episodic memory on the first 40 tasks.
uv run manim-harness eval --benchmark benchmarks/manim_bench_v1.json \
  --offset 0 --limit 40 --fresh-memory --memory-db data/emb_v1_40.db \
  --run-name v1_warmup

# Evaluate the held-out 60 tasks with frozen memory.
uv run manim-harness eval --benchmark benchmarks/manim_bench_v1.json \
  --offset 40 --limit 60 --memory-db data/emb_v1_40.db --freeze-memory \
  --run-name v1_heldout

# Score rendered videos with an independent model.
uv run manim-harness report eval_outputs/v1_heldout --grade \
  --judge-model gemini/gemini-2.5-flash --judge-api-key "$GEMINI_API_KEY"

# Compare two runs aligned by task ID, content hash, and acceptance/judge protocol.
uv run manim-harness report --compare eval_outputs/v1_heldout_a eval_outputs/v1_heldout_b
```

`run_meta.json` locks the ordered task set, content hashes, model, effective harness settings, code identity, and frozen memory fingerprint. Operational flags (`--fresh-memory` on initial run, `--save-io`, and gateway retry policies) do not break `--resume`, while contract fields are strictly enforced. Visual metrics use all N tasks as denominator; ungraded tasks count as zero.
