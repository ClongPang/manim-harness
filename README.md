# manim-harness

> **Render Pass != Visual Usability.** On 5 hard mathematical & algorithmic animation tasks, raw LLM generation (`V0`) compiles and renders 100% of scenes to `.mp4` — yet only **40%** pass unified multimodal visual review due to incomplete diagrams, colliding labels, and broken pedagogy.

`manim-harness` is a self-healing Manim animation generation agent harness built around **Docker sandbox isolation**, **10ms AST static precheck**, **deterministic geometry bounding-box probing**, **motion-aware VLM visual review**, and **relevance-gated dual-channel episodic memory ($M^+/M^-$)** orchestrated via **LangGraph**. It raises unified Visual Pass Rate on hard tasks from **40% to 80–100%** and achieves **80% Pass@1** once episodic memory is warmed.

---

## Architecture (V3 Self-Evolving Pipeline)

```text
START
  │
  ▼
[retrieve_memory]  (SQLite WAL + FAISS embeddings + FTS5 BM25 + bilingual cosine + pattern tags)
  │
  ▼
[generate]         (LiteLLM + exponential backoff retry + timeout guard)
  │
  ▼
[precheck]         (10ms AST check: syntax, Scene, class_members methods, ManimGL traps, LaTeX braces, 586 CE symbols)
  ├── fail ──▶ [fix] (prior-attempt history anti-oscillation + duration feedback)
  ▼ pass
[docker_render + layout_probe]  (--network=none --read-only sandbox + rest-frame AABB OOB/overlap/curve probe + dynamic camera)
  ├── crash / geometry violation / duration mismatch ──▶ [fix]
  ▼ pass
[vlm_review]       (4fps motion-aware settled keyframe sampling -> qwen3.8-flash review)
  ├── visual reject ──▶ [fix]
  ▼ pass
[distill_memory]   (Quality-gated M+ / M- extraction & utility tracking -> SQLite + FAISS, skipped when --freeze-memory)
  │
  ▼
 END
```

---

## Evaluation Results

All experiments below were evaluated on the 5 `hard` tasks from `benchmarks/manim_bench_mini.json` (`h01_attention_mechanism`, `h02_fourier_epicycles`, `h03_quicksort_partition`, `h04_bayes_theorem_area`, `h05_3d_saddle_surface`) using `deepseek/deepseek-flash` as the code generator and `openai/qwen3.8-flash` (Alibaba Bailian) as the unified visual judge (pass threshold: score >= 7/10).

Baseline outputs (`V0`, `V1`) were graded offline with `manim-harness report --grade-baseline` without altering their generation pipeline.

### 1. Multi-Variant Ablation (`V0` -> `V1` -> `V2` -> `V3 Cold`)

| Metric | V0 (Raw Sandbox) | V1 (+AST Precheck) | V2 (+Geometry + VLM) | V3 Cold (+Memory) | V3 vs V0 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Render Pass Rate** | 5/5 (100.0%) | 5/5 (100.0%) | 5/5 (100.0%) | 5/5 (100.0%) | 0.0pp |
| **Visual Pass Rate** | **2/5 (40.0%)** | **3/5 (60.0%)** | **4/5 (80.0%)** | **5/5 (100.0%)** | **+60.0pp** |
| **Avg VLM Score** | 6.00 | 6.60 | 7.60 | 7.40 | +1.40 |
| **Zero-Overlap Rate** | N/A | N/A | 80.0% | 100.0% | — |
| **Avg Attempts** | 1.00 | 1.00 | 2.20 | 1.40 | +0.40 |
| **Layout Probe Catches** | 0 | 0 | 2 | 0 | 0 |
| **VLM Rejections** | 0 | 0 | 5 | 2 | +2 |
| **Total Tokens** | 71,783 | 76,290 | 171,323 | 118,459 | +46,676 |

### 2. Episodic Memory Evolution (`No Memory` vs `Cold Start` vs `Warm Memory`)

| Metric | V2 (No Memory) | V3 Cold (`--fresh-memory`) | V3 Warm (Reused DB) |
| --- | ---: | ---: | ---: |
| **Pass@1 Rate** | 1/5 (20.0%) | 3/5 (60.0%) | **4/5 (80.0%)** |
| **Visual Pass Rate** | 4/5 (80.0%) | **5/5 (100.0%)** | 4/5 (80.0%) |
| **Avg VLM Score** | 7.60 | 7.40 | **7.80** |
| **Avg Attempts** | 2.20 | 1.40 | **1.40** |
| **Memory Hits / Saved** | 0 / 0 | 0 / 4 | **4 / 4** |

> In the `V3 Warm` run, all **3 tasks that hit relevant episodic memory** (`h01_attention_mechanism`, `h03_quicksort_partition`, `h04_bayes_theorem_area`) passed on the **very first attempt (3/3 = 100% Pass@1)** with an average VLM score of **8.33** (`8`, `9`, `8`). Cross-domain tasks (`h02_fourier_epicycles`, `h05_3d_saddle_surface`) were cleanly gated out (`0` spurious hits). *(Note: N=5 pilot showcase; see ManiBench & ManimBench v1 protocols below for larger-scale evaluation.)*

### 3. ManiBench Pilot (12-Task 3Blue1Brown-Style Benchmark, `eval_manibench`)

Evaluated on all 12 tasks from `benchmarks/manibench_pilot.json` (`deepseek/deepseek-flash` generator, locked denominator `N=12` where infra errors count as 0, Wilson 95% CI):

| Metric | V0 | V1 | V2 | V3 | V3 vs V0 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Render Pass** | 7/12 (58.3%) | 12/12 (100.0%) | 11/12 (91.7%) | 12/12 (100.0%) | +41.7pp |
| **Visual Pass** | 1/12 (8.3%) | 3/12 (25.0%) | 4/12 (33.3%) | 5/12 (41.7%) | +33.3pp |
| **Visual Pass 95% CI** | [1.5%, 35.4%] | [8.9%, 53.2%] | [13.8%, 60.9%] | [19.3%, 68.0%] | — |
| **Avg Visual Score** | 3.17 | 5.17 | 4.67 | 4.92 | +1.75 |
| **Infra Errors** | 5 | 0 | 0 | 0 | -5 |
| **Precheck / Layout Catches** | 0 / 0 | 1 / 0 | 3 / 15 | 2 / 13 | +2 / +13 |

> **Caveat**: In this snapshot (`eval_manibench/ablation_report.md`), V0/V1 were graded by external judge `openai/qwen4-35b-a3b` while V2/V3 still retain in-loop `qwen3.8-flash` scores (V0 also hit 5 transient API infra errors). Re-run `uv run manim-harness report --out eval_manibench --benchmark benchmarks/manibench_pilot.json --grade-all` for strict single-judge alignment across all variants.

---

## Before / After Visual Showcase

Real keyframes extracted directly from the `eval_outputs_hard` (`V0`) and `eval_outputs_hard_warm` (`V3 Warm`) benchmark runs:

| Task | V0 Baseline (Rendered, Failed Unified VLM Review) | V3 Warm (+Geometry Probe + VLM + Memory) |
| --- | --- | --- |
| **`h01_attention_mechanism`** | ![V0 Attention](docs/assets/h01_attention_v0.png)<br>**`RENDER_ONLY` (VLM 5/10, Attempt 1)** — Stops halfway at `Scores QK^T / sqrt(d_k)` with raw ASCII caret text and missing `A · V -> Output` flow. | ![V3 Attention](docs/assets/h01_attention_v3.png)<br>**`PASS` (VLM 8/10, Attempt 1, Mem Hits=1)** — Complete end-to-end `Input tokens -> Q/K/V -> Attention weights A -> A · V -> Output = AV` layout. |
| **`h02_fourier_epicycles`** | ![V0 Fourier](docs/assets/h02_fourier_v0.png)<br>**`RENDER_ONLY` (VLM 4/10, Attempt 1)** — Draws an ideal square outline through the axis with missing Fourier harmonics and overlapping sub-circles. | ![V3 Fourier](docs/assets/h02_fourier_v3.png)<br>**`PASS` (VLM 9/10, Attempt 1)** — Renders true Fourier partial-sum square-wave approximation (with Gibbs ringing) synced cleanly with the epicycles. |

---

## Key Engineering Decisions

- **Two-Stage Deterministic + Multimodal Funnel**: Instead of sending every render straight to an expensive VLM, `layout_probe.py` injects a lightweight post-render wrapper inside the Docker sandbox to check rest-frame axis-aligned bounding boxes (AABB) for out-of-bounds clipping and foreground label overlaps at zero LLM cost; only geometrically clean renders invoke `qwen3.8-flash`.
- **Motion-Aware Settled Keyframe Sampling**: Evenly spaced timestamp sampling frequently hits Manim `Transform` or fade transitions, causing VLM false-positive "ghosting/garbled text" rejections. `vlm_reviewer.py` probes 4fps `64x36` grayscale rawvideo frames and picks low-motion, non-blank settled frames within each target window.
- **Relevance-Gated Dual-Channel Memory ($M^+/M^-$)**: Early V3 tests revealed that unconditional FTS5/similarity top-k retrieval polluted unrelated tasks (e.g., injecting gradient-descent pitfalls into graph BFS scenes, dropping Pass@1 to 0%). Enforcing stopword filtering, `min_relevance=0.25` gating (hybrid FTS5 BM25 + unigram/bigram cosine similarity), `snippet_min_relevance=0.45`, and Manim render-log stripping eliminated cross-domain pollution while lifting memory-hit tasks to 100% Pass@1.

---

## Module Layout

```text
manim-harness/
├── benchmarks/
│   ├── manim_bench_mini.json       # 15 stratified tasks (5 easy / 5 medium / 5 hard)
│   ├── manim_bench_v1.json         # 100 official ManimBench (v1) test tasks (see benchmarks/README.md)
│   └── manibench_pilot.json        # 12 ManiBench pilot tasks with VLM rubrics
├── docker/
│   └── Dockerfile                  # Hardened sandbox pinned to manimcommunity/manim:v0.22.1
├── docs/assets/                    # Before/After benchmark keyframe PNGs
├── scripts/
│   ├── export_manim_symbols.py     # Exports Manim CE 0.22.1 symbol table from sandbox
│   ├── import_manimbench_v1.py     # Converts ManimBench v1 test parquet -> benchmarks/manim_bench_v1.json
│   └── import_manibench.py         # Converts ManiBench pilot JSON -> benchmarks/manibench_pilot.json
├── src/manim_harness/
│   ├── cli.py                      # check / build-sandbox / run / eval / report / serve / memory CLI
│   ├── config.py                   # Pydantic settings (.env, LLM + VLM + Judge + Embedding + Memory)
│   ├── llm_retry.py                # Shared exponential backoff retry & billing fail-fast guard
│   ├── agent/
│   │   ├── state.py                # LangGraph HarnessState (incl. target_duration_sec & vlm_rubric)
│   │   ├── prompts.py              # Manim CE v0.18+ prompts & code extractor
│   │   └── graph.py                # V0..V3 loop, anti-oscillation fix history, duration check & freeze_memory
│   ├── audio/
│   │   └── tts.py                  # Edge TTS voiceover planner, timing constraints & FFmpeg muxing
│   ├── pipeline/
│   │   └── multi_scene.py          # Multi-scene LLM planner, concurrent worker pool & FFmpeg stitcher
│   ├── server/
│   │   ├── app.py                  # FastAPI async jobs, SQLite WAL jobs.db/job_events, SSE & media endpoints
│   │   └── static/index.html       # Single-page Web Studio preview UI
│   ├── precheck/
│   │   ├── manim_symbols.json      # 586 exported Manim CE 0.22.1 public symbols + class_members
│   │   └── ast_checker.py          # 10ms syntax, Scene, class_members, ManimGL traps & LaTeX brace check
│   ├── sandbox/
│   │   └── docker_runner.py        # --network=none --read-only sandbox, cancel/timeout kill & probe wrapper
│   ├── verify/
│   │   ├── layout_probe.py         # Rest-frame AABB OOB, text-overlap, text-on-curve & dynamic camera probe
│   │   └── vlm_reviewer.py         # Settled keyframe extraction, optional rubric & VLM review
│   ├── memory/
│   │   └── episodic_memory.py      # SQLite WAL + FAISS (LiteLLMEmbedder) + FTS5 BM25 + bilingual cosine
│   └── eval/
│       └── runner.py               # Batch evaluator, resume/freeze-memory, external judge & Wilson 95% CI
└── tests/                          # Unit tests + 5 live Docker sandbox tests
```

---

## Quickstart & Reproducible Evaluation

1. **Install dependencies & configure API keys**:

```bash
uv sync
cp .env.example .env
# Fill in DEEPSEEK_API_KEY (or OPENAI_API_KEY / GEMINI_API_KEY)
# Optional VLM visual review (Alibaba Bailian / DashScope):
# VLM_MODEL=openai/qwen3.8-flash
# VLM_API_KEY=sk-xxx
# VLM_API_BASE=https://dashscope.aliyuncs.com/compatible-mode/v1
```

2. **Verify environment & build sandbox**:

```bash
uv run manim-harness check
uv run manim-harness build-sandbox
```

3. **Run a single animation task**:

```bash
uv run manim-harness run "Animate gradient descent on f(x) = x^2 with a tangent line and clear labels"

# With free Edge TTS voiceover synchronized to Manim run_time + self.wait durations:
uv run manim-harness run --narration "用中文动画演示梯度下降过程"
```

4. **Reproduce 4-variant ablation & leak-free heterogeneous grading**:

```bash
# Quick 5-task hard ablation
uv run manim-harness eval --variant all --difficulty hard --fresh-memory --out eval_outputs_hard
uv run manim-harness report --out eval_outputs_hard --grade-all --judge-model openai/qwen4-35b-a3b

# Leak-free ManimBench v1 split (40-task warmup -> frozen 60-task held-out test, see benchmarks/README.md)
uv run manim-harness eval --benchmark benchmarks/manim_bench_v1.json --variant v3 --offset 0 --limit 40 --fresh-memory --memory-db data/emb_v1_40.db --out eval_v1_warmup
uv run manim-harness eval --benchmark benchmarks/manim_bench_v1.json --variant all --offset 40 --limit 60 --resume --memory-db data/emb_v1_40.db --freeze-memory --out eval_v1_heldout
uv run manim-harness report --out eval_v1_heldout --benchmark benchmarks/manim_bench_v1.json --grade-all
```

---

## Web Studio & Multi-Scene Concurrent Service (Week 6)

Start the FastAPI + LangGraph SSE studio server for multi-scene storyboard planning, concurrent Docker rendering, FFmpeg video stitching, and live browser preview:

```bash
uv run manim-harness serve --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000 in your browser
```

Key endpoints:
- `GET /` — Single-page Studio UI with live scene cards, SSE log stream, keyframe gallery, and video player
- `GET /api/health` — Docker, sandbox image, LLM/VLM config, and M+/M- memory stats
- `POST /api/jobs` — Submit an async single- or multi-scene job (`num_scenes: 1..4`, `max_concurrency: 1..4`, `variant: v0..v3`)
- `GET /api/jobs/{job_id}/events` — Real-time Server-Sent Events (SSE) stream of planner, LangGraph node transitions, and completion updates
- `GET /api/jobs/{job_id}/video` — Final stitched MP4 playback (`GET /api/jobs/{job_id}/scenes/{idx}/video` for per-scene clips)

---

## Running Tests

```bash
# Run all unit tests (no Docker required; currently 78 passed, 5 deselected)
uv run pytest -m "not docker" -v

# Run all 5 live Docker security, render & layout probe tests (requires Docker Desktop)
uv run pytest -m docker -v
```
