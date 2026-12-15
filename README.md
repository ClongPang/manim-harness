<h1 align="center"><img src="assets/manim-harness.gif" width="100%" alt="Manim Harness — rotating Fourier vectors trace a square wave"></h1>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#gallery">Gallery</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#web-studio">Web Studio</a>
</p>

**Manim Harness** turns a text prompt into editable Manim Python code and an MP4. It checks for overlapping labels and clipped objects, then uses an optional vision model to check what the animation actually teaches. When a check fails, the agent revises the code and renders again.

## A video can render perfectly and still teach the wrong thing

In a self-attention demo, the first render passed every layout check. The heatmap showed **attention weights** under a label for **raw scores**. The visual reviewer caught the mismatch and scored the scene **6/10**.

<p align="center">
  <img src="assets/attention-repaired.gif" width="100%" alt="Repaired scene showing a raw score matrix, row-wise softmax, a separate color-coded weight matrix and weighted outputs">
</p>

**Attempt 2 · 7/10 · Passed.** The agent split the matrices, added a softmax arrow between them and gave the weights a color legend. The clip shows the corrected scene from the [five-task pilot](docs/DELIVERY_REPORT.md).

## Quickstart

Install Python 3.11+, [uv](https://docs.astral.sh/uv/), Docker and FFmpeg (including `ffprobe`). Start Docker, then run these commands from the repository root.

```bash
uv sync
cp -n .env.example .env
```

Set `DEEPSEEK_API_KEY` in `.env` for the default model, or change `LLM_MODEL` and set the matching provider key. To enable visual review, set `VLM_API_KEY` for the configured `VLM_MODEL` and `VLM_API_BASE`. Without that key, the harness skips visual review and still checks geometry.

```bash
uv run manim-harness build-sandbox
uv run manim-harness check
uv run manim-harness run "Animate gradient descent on f(x) = x^2 with a tangent line and clear labels"
```

Find the generated code and video under `outputs/`. For Chinese narration with Edge TTS, try

```bash
uv run manim-harness run --narration "用中文动画演示梯度下降过程"
```

## Gallery

### One prompt, two renders

> Animate Fourier series approximation of a square wave using rotating epicycles (circles and rotating vectors) tracing the waveform over time.

| Raw LLM · 4/10 | Manim Harness · 9/10 |
| :---: | :---: |
| ![Rotating circles beside a static square outline](assets/v0-h02_fourier_epicycles.gif) | ![Rotating vectors trace a Fourier approximation with ripples at each jump](assets/v3-h02_fourier_epicycles.gif) |
| The square outline is already on screen. | The trace grows as the vectors rotate. |

These are independent runs of the same prompt. The harness version passed on its first attempt.

### More examples

| Scaled dot-product attention | Quicksort partition |
| :---: | :---: |
| ![Tokens split into queries, keys and values, then combine into outputs](assets/v3-h01_attention_mechanism.gif) | ![Lomuto partition moves array elements around pivot 5](assets/v3-h03_quicksort_partition.gif) |
| **Bayes’ theorem** | **3D saddle surface** |
| ![Area diagrams compare two conditional probabilities](assets/v3-h04_bayes_theorem_area.gif) | ![A rotating saddle surface for z equals x squared minus y squared](assets/v3-h05_3d_saddle_surface.gif) |

Gallery previews play at about 1.8× speed. The saddle surface comes from the cold run. The other harness clips in this gallery come from the warm run.

<details>
<summary>Inspect full-resolution frames from two tasks</summary>

| Task | Raw LLM | Full harness |
| --- | --- | --- |
| Attention | [5/10 · stops at attention scores](docs/assets/h01_attention_v0.png) | [8/10 · includes the weighted output](docs/assets/h01_attention_v3.png) |
| Fourier | [4/10 · static outline](docs/assets/h02_fourier_v0.png) | [9/10 · partial sum with ringing](docs/assets/h02_fourier_v3.png) |

</details>

## How it works

```mermaid
flowchart LR
    A[Prompt + relevant lessons] --> B[Generate code]
    B --> C{AST check}
    C -->|Pass| D{Docker render + layout}
    D -->|Pass| E{Visual review}
    E -->|Pass or disabled| F[Save video + lessons]
    C -->|Fail| G[Repair code]
    D -->|Fail| G
    E -->|Fail| G
    G -->|Retry budget left| C
```

- **Before rendering**, the [AST checker](src/manim_harness/precheck/ast_checker.py) catches syntax errors, missing scenes and common ManimGL mix-ups.
- **During rendering**, Docker runs with networking disabled and a read-only root filesystem. The [layout probe](src/manim_harness/verify/layout_probe.py) flags clipped objects and overlapping labels at rest.
- **After rendering**, the [visual reviewer](src/manim_harness/verify/vlm_reviewer.py) samples low-motion frames to avoid grading a half-finished transition. It can catch missing steps, such as an attention diagram that never shows the output.
- **Across runs**, [episodic memory](src/manim_harness/memory/episodic_memory.py) retrieves relevant successes and failures using SQLite, FTS5 and FAISS. Relevance thresholds keep unrelated advice out of the prompt.

<details>
<summary>Explore the source tree</summary>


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
│   ├── llm/
│   │   ├── policy.py               # L1 transport retry policies, GatewayCallContext & CallTelemetry
│   │   └── gateway.py              # ModelGateway (per-modality retry, thread-isolated context & telemetry)
│   ├── agent/
│   │   ├── state.py                # LangGraph HarnessState (incl. trace_steps, narration & vlm_rubric)
│   │   ├── prompts.py              # Manim CE v0.18+ prompts & code extractor
│   │   ├── llm_client.py           # LLMClient protocol & LiteLLMClient backed by ModelGateway
│   │   ├── retry_policy.py         # L2 stage-aware retry & token budget governance
│   │   ├── nodes.py                # LangGraph node handlers & ActiveStepTracker
│   │   ├── trajectory.py           # TaskTrajectory, TraceStep, attempt snapshots & deterministic attribution
│   │   └── graph.py                # Self-healing LangGraph loop, best-video rollback & trajectory persistence
│   ├── audio/
│   │   ├── tts.py                  # Edge TTS voiceover planner, timing constraints & FFmpeg muxing
│   │   └── timeline.py             # Beat-timeline narration sync, audio stitching & WebVTT rendering
│   ├── pipeline/
│   │   ├── style_guide.py          # Visual Style Contract generator & VLM rubric formatter
│   │   └── multi_scene.py          # Multi-scene planner, concurrent worker pool & fps-preserving FFmpeg stitcher
│   ├── server/
│   │   ├── models.py               # CreateJobRequest & bounded JobRecord schemas
│   │   ├── repository.py           # SQLite WAL persistence & lazy summary/event queries
│   │   ├── serializers.py          # Job & SSE event payload serializers
│   │   ├── manager.py              # Fixed worker pool, bounded LRU cache, event ring buffer & queue limit (429)
│   │   ├── app.py                  # FastAPI async jobs, SSE replay & media endpoints
│   │   └── static/index.html       # Single-page Web Studio preview UI
│   ├── precheck/
│   │   ├── manim_symbols.json      # 586 exported Manim CE 0.22.1 public symbols + class_members
│   │   └── ast_checker.py          # 10ms syntax, Scene, ManimGL traps, LaTeX braces & advisory method warnings
│   ├── sandbox/
│   │   └── docker_runner.py        # --network=none --read-only sandbox, cancel/timeout kill & probe wrapper
│   ├── verify/
│   │   ├── layout_probe.py         # Rest-frame AABB OOB, text-overlap, text-on-curve & dynamic camera probe
│   │   └── vlm_reviewer.py         # Settled keyframe extraction, optional rubric & VLM review
│   ├── memory/
│   │   ├── models.py               # MemoryEntry & RetrievalResult schemas
│   │   ├── text_features.py        # Bilingual tokenization, topic/snippet relevance & log stripping
│   │   ├── vector_index.py         # FAISS cosine vector index helper
│   │   ├── distill.py              # LLM-based M+/M- lesson distillation
│   │   └── episodic_memory.py      # SQLite WAL + FAISS + FTS5 BM25 dual-channel memory bank
│   └── eval/
│       ├── models.py               # BenchmarkTask, TaskEvalResult, EvalSummary & Judge schemas
│       ├── metrics.py              # Locked-denominator aggregation & Wilson 95% CI
│       ├── attribution.py          # FailureCategory taxonomy & deterministic attribution facade
│       ├── run_meta.py             # Immutable RunMeta contract (worktree diff, memory fingerprint, --resume checks)
│       ├── judge.py                # Offline unified VLM grading with 5-tuple protocol cache
│       ├── reporting.py            # Single-run attribution & protocol-aligned Fixed/Regressed comparison reports
│       └── runner.py               # Run-centric batch evaluator & --resume / --allow-code-drift support
└── tests/                          # Unit tests + 6 live Docker sandbox tests
```

</details>

## Benchmarks

On **60 held-out ManimBench v1 tasks**, frozen memory with LLM filtering helped **7 more scenes pass on the first attempt** and reduced visual rejections by **41.7%**.

| Metric | Memory off | Frozen memory + LLM filter |
| --- | ---: | ---: |
| Pipeline Pass@1 | 37/60 (61.7%) | **44/60 (73.3%)** |
| Visual rejections | 24 | **14** |
| Offline visual pass | 41/60 (68.3%) | **42/60 (70.0%)** |

[Full ManimBench v1 evaluation report (中文)](docs/MANIM_BENCH_V1_EVAL_REPORT.md)

## Web Studio

```bash
uv run manim-harness serve --host 127.0.0.1 --port 8000
```

Open [localhost:8000](http://127.0.0.1:8000) to plan up to four scenes, follow the render logs and preview the stitched video. Scenes share a style guide and can render concurrently.

<details>
<summary>Studio API</summary>

- `GET /` — Single-page Studio UI with live scene cards, SSE log stream, keyframe gallery, and video player
- `GET /api/health` — Docker, sandbox image, LLM/VLM config, and M+/M- memory stats
- `POST /api/jobs` — Submit an async single- or multi-scene job (`num_scenes: 1..4`, `max_concurrency: 1..4`); the full harness is the default.
- `GET /api/jobs/{job_id}/events` — Real-time Server-Sent Events (SSE) stream of planner, LangGraph node transitions, and completion updates
- `GET /api/jobs/{job_id}/video` — Final stitched MP4 playback (`GET /api/jobs/{job_id}/scenes/{idx}/video` for per-scene clips)

</details>

## Tests

```bash
# Run all unit tests (no Docker required)
uv run pytest -m "not docker" -v

# Run live Docker security, render & layout probe tests (requires Docker Desktop)
uv run pytest -m docker -v
```
