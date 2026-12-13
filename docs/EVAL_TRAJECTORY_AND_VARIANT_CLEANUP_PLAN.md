# 评测体系升级与 V0–V3 预设清理执行计划

> **状态**：实施与验收完成
> **目标**：移除面向用户的 V0–V3 消融档位预设，默认即完整最终形态；建立以单次 Run 为中心（Run-centric）的评测归档、全链路结构化轨迹（Trajectory）与确定性归因报告体系，并补齐 `eval` 层的 `ModelGateway` 遥测上下文关联。

---

## 1. 背景与已确认边界

当前评测层（`eval/` + `cli.py`）与执行层（`agent/`、`pipeline/`、`server/`）仍围绕论文式 `v0/v1/v2/v3` 四档消融组织，在工程迭代上存在以下问题：
- 评测目录与报表强绑定 `v0..v3`，无法按独立 Run（模型版本 / 代码提交 / 策略调整）归档并做跨版本回归对比。
- 现有 `trace.json` 只记录部分阶段：缺失 `generate` / `fix` 步骤耗时与 token、`precheck` 的非阻断 `warnings`、`memory` 具体命中 ID、`best_video` 回滚记录；`layout_probe` 与 `duration_check` 混在 `render` 中；每轮重写 `scene.py` 导致无法 diff 演变过程。
- `cli.py:eval_cmd` 未像 `run` 一样注入共享 `ModelGateway`，且 `CallTelemetry` 缺少 `task_id / scene_id / attempt / stage` 上下文，传输层重试与限流耗时无法归因到具体步骤。

### 已确认的三条边界
1. **清理范围**：移除所有面向用户的 V0–V3 预设，包括 `cli.py`（`eval`/`report`）、`server/static/index.html` 切换按钮、`server/models.py`（`CreateJobRequest.variant`）、`pipeline/multi_scene.py` 的 `variant` 映射，以及调用方迁移后的 `build_v0_graph` / `run_v0_pipeline` / `_resolve_variant`。底层 `enable_precheck` / `enable_layout_probe` / `enable_vlm_review` / `enable_memory` 布尔参数保留用于定向调试（默认全开）。历史 SQLite 作业和旧 `summary.json` 保持只读兼容。
2. **评测对象**：本期仍聚焦**单场景 benchmark**，不把多场景分镜、并发拼接与旁白同步硬塞入当前单场景通过率口径；但在轨迹 schema 中预留 `scene_id` 字段，`multi_scene.py` 透传 `scene_id="scene_{index}"`，为后续多场景评测留口。
3. **原始 I/O 落盘**：默认落盘结构化步骤、每轮代码快照（`attempts/attempt_N.py`）、模型名、token、耗时、传输重试次数与错误类别；完整 LLM/VLM prompt 与原始响应仅在 `--save-io` 开启时逐调用落盘，并由对应 `TraceStep` 记录相对路径。

### 归因语义边界
- **单条轨迹只记录客观事实，不宣称因果净收益**：
  - 未通过题目：记录 `terminal_failure_stage` + `terminal_failure_category` + `encountered_failure_categories`（历次遇到的所有失败类别）。
  - 通过题目：记录 `recovered_stages`（允许记录先后经过的多个恢复阶段，如 `["ast_precheck", "vlm_reject"]`），而不宣称“某一层单独带来了净收益”。
- **净收益与退化判定仅来自跨 Run 对比**：按同一 `task_id` 对齐 `Run A` 与 `Run B`，输出 `Fixed`（FAIL→PASS）、`Regressed`（PASS→FAIL）与失败类别分布变化。

---

## 2. 改动模块清单

### 2.1 L1 网关遥测上下文
- [src/manim_harness/llm/policy.py](file:///Users/pclong/projects_dev/vibe_projects/manim-harness/src/manim_harness/llm/policy.py)
  - `CallTelemetry` 新增可选字段：`task_id: str | None = None`、`scene_id: str | None = None`、`attempt: int | None = None`、`stage: str | None = None`。
  - 新增 `@dataclass(frozen=True) class GatewayCallContext`（包含上述 4 个可选字段）。
- [src/manim_harness/llm/gateway.py](file:///Users/pclong/projects_dev/vibe_projects/manim-harness/src/manim_harness/llm/gateway.py)
  - 引入 `_CALL_CONTEXT: ContextVar[GatewayCallContext | None]` 与 `gateway_call_context(...)` 上下文管理器，在上下文中挂载**当前步骤私有的 `list[CallTelemetry]` 收集器**（不采用共享环形队列切片，避免多场景并发交错与 `max_telemetry` 淘汰影响）。
  - `_run_completion()` 与 `embed()` 在构造 `CallTelemetry` 时自动读取 `_CALL_CONTEXT.get()` 填充上下文；`ModelGateway.record()` 写入全局队列的同时追加到当前上下文私有列表，供节点直接读取本步骤精确的 `transport_retries` 与 `gateway_elapsed_ms`，**不修改** `LLMClient.complete` / `VLMVisualReviewer.review` / `Embedder.embed` 对外签名。

### 2.2 轨迹 Schema 与单场景执行埋点
- `src/manim_harness/agent/trajectory.py`（新增）
  - 定义 Pydantic 模型 `TraceStep`、`TrajectoryAttribution`、`TaskTrajectory`（`schema_version = 1`，含 `scene_id` 预留字段）。
  - 提供辅助函数：`save_attempt_code(output_dir, attempt, code)`、`save_step_io(output_dir, step_index, stage, payload)`、`write_task_trajectory(output_dir, trajectory)`。
- [src/manim_harness/agent/state.py](file:///Users/pclong/projects_dev/vibe_projects/manim-harness/src/manim_harness/agent/state.py)
  - `HarnessState` 新增 `task_id: str | None`、`scene_id: str | None`、`trace_steps: list[dict[str, Any]]`、`used_best_rollback: bool`。
- [src/manim_harness/agent/nodes.py](file:///Users/pclong/projects_dev/vibe_projects/manim-harness/src/manim_harness/agent/nodes.py)
  - `GraphRuntimeConfig` 默认开关全开：`enable_precheck: bool = True`、`enable_layout_probe: bool = True`、`enable_vlm_review: bool = True`、`enable_memory: bool = True`；新增 `task_id: str | None = None`、`scene_id: str | None = None`、`save_io: bool = False`。
  - **统一节点包装器与 `ActiveStepTracker`**：`MemorySaver` 只在节点正常返回后落 checkpoint，节点内部抛异常时 checkpoint 不含失败节点自身。在 `HarnessNodeSet` 统一节点入口处维护局部 `ActiveStepTracker`（记录 `current_stage`、`current_attempt`、`started_at`），配合 `gateway_call_context(task_id=..., scene_id=..., attempt=..., stage=...)` 包裹模型调用，向 `trace_steps` 追加标准 `TraceStep`：
    - `memory_retrieve`：记录命中的 `memory_ids`、pos/neg 命中数、耗时。
    - `generate` / `fix`：记录 `prompt_tokens`、`completion_tokens`、`duration_ms`、`transport_retries`、落盘 `attempts/attempt_N.py`（`code_snapshot_path`）；当 `save_io=True` 时落盘完整 messages/response 并写 `io_path`。
    - `precheck`：`pass` / `warn` / `fail` 均记录，包含非阻断 `warnings` 列表（`code` / `line` / `message`）与 `duration_ms`。
    - `render`、`layout_probe`、`duration_check`：拆分为三个独立 `stage` 记录，不再全部混在 `stage="render"` 中。其中布局探针的帧采样在容器内渲染过程中执行，宿主机仅执行 `analyze_frame_snapshots()`，因此 `SandboxResult` 单独记录 `layout_analyze_ms`，`render` 标注为包含容器内探针采样，总耗时统计不重复累加。
    - `vlm_review`：记录 `score`（跳过时为 `None`，不再伪造 10 分）、`skipped`、`passed`、`prompt_tokens`、`completion_tokens`、`duration_ms`、`transport_retries`、是否刷新 `best_video`；`save_io=True` 时落盘 VLM 原始响应。**修复最佳分数比较（`nodes.py:468`）**：比较 `vlm_res.score >= prev_best` 前必须先守卫 `vlm_res.score is not None`，避免 `TypeError`。引入三态 `visual_status: Literal["passed", "failed", "ungraded"]`：若启用了 VLM 但抽帧失败、或启用了布局探针但 `layout_probe.json` 缺失/损坏，该题判为失败并在锁定分母 `N` 中计 0，归因记录为 `outcome="fail", error_category="infra_or_llm"`，但**保持 `visual_status="ungraded"`**（不写成视觉裁判判了 `False` / `vlm_reject`）。
    - `distill_memory`：记录写入 `M+` / `M-` 数量、token 与耗时。
- [src/manim_harness/agent/graph.py](file:///Users/pclong/projects_dev/vibe_projects/manim-harness/src/manim_harness/agent/graph.py) & [src/manim_harness/agent/__init__.py](file:///Users/pclong/projects_dev/vibe_projects/manim-harness/src/manim_harness/agent/__init__.py)
  - `build_graph()` 与 `run_pipeline()` 默认完整形态（全 `True`），新增 `task_id: str | None = None`、`scene_id: str | None = None`、`save_io: bool = False`。
  - **异常题轨迹落盘**：`run_pipeline()` 外层包裹 `try / except / finally`；节点抛出未捕获异常（如 `generate`/`fix`/`vlm_review` 网络/限流/空响应）时，从 `graph.get_state(config).values` 恢复已完成步骤（若在入图前失败则回退 `initial_state`），并结合 `ActiveStepTracker` 的当前节点阶段、耗时及 `gateway_call_context` 私有列表采集的失败 `CallTelemetry`，追加**失败节点自身**的 `TraceStep(outcome="fail", error_category="infra_or_llm")`；在 `finally` 中落盘 `trajectory.json` 并清理 `.best_scene.mp4`，然后**原样 `re-raise`**，保证 `runner.py` 在 `_error_task_result()` 中仍可归档并关联 `trajectory_path`。
  - `_restore_best_artifact()` 触发回滚时设置 `used_best_rollback=True` 并追加 `rollback_best` 步骤。
  - `_write_trace()` 写入标准 `trajectory.json`；为兼容仍读取 `trace.json` 的外部脚本，可在 `output_dir` 保留精简 `trace.json`（或让内部测试统一迁移至 `trajectory.json`）。
  - 在所有内部调用方与测试迁移完成后，删除 `build_v0_graph`、`run_v0_pipeline` 及 `_resolve_variant`。
- [src/manim_harness/verify/vlm_reviewer.py](file:///Users/pclong/projects_dev/vibe_projects/manim-harness/src/manim_harness/verify/vlm_reviewer.py) & [src/manim_harness/sandbox/docker_runner.py](file:///Users/pclong/projects_dev/vibe_projects/manim-harness/src/manim_harness/sandbox/docker_runner.py)
  - `VLMReviewResult.score` 改为 `int | None = None`；任何 `skipped=True` 返回必须置 `score=None`（消除假 10 分）；抽帧为空时标记检查失败且保持 `visual_status="ungraded"`。
  - 在 `vlm_reviewer.py` 定义 `judge_protocol_hash`（基于裁判系统提示词、`num_frames` 与解析协议版本计算 SHA-256）。
  - `SandboxResult` 新增 `layout_analyze_ms: float = 0.0` 与 `layout_probe_missing: bool = False`（区分“未启用探针”与“已启用但结果缺失/损坏”）。

### 2.3 确定性归因与 Run-centric 评测层
- `src/manim_harness/eval/attribution.py`（新增）
  - 定义 `FailureCategory` 枚举：
    - `ast_precheck`（AST 阻断项）
    - `latex_compile`（LaTeX / `dvisvgm` / `Missing $` 等编译报错）
    - `manim_runtime`（Python/Manim 运行时报错，提取 `terminal_error_subtype` 如 `AttributeError` / `TypeError`）
    - `sandbox_timeout`（沙箱渲染超时）
    - `layout_overlap`（几何探针碰撞/越界）
    - `duration_overflow`（音画时长/beat 溢出）
    - `vlm_reject`（VLM 视觉未达标）
    - `infra_or_llm`（LLM 网络/限流/空响应、Docker 异常）
    - `cancelled`（主动取消）
    - `unknown`
  - 实现纯规则函数 `build_attribution(trajectory: TaskTrajectory) -> TrajectoryAttribution`，产出：
    - `terminal_failure_stage` / `terminal_failure_category` / `terminal_error_subtype`
    - `encountered_failure_categories: list[str]`（去重保序）
    - `recovered_stages: list[str]`（仅通过题记录曾触发并恢复的阶段列表）
    - `used_best_rollback: bool`
    - `diagnostic_flags: list[str]`：
      - `repeated_same_error`（相邻两次失败同类别或同错误特征）
      - `fix_regressed_vlm`（fix 后 VLM 分数下降）
      - `precheck_warning_then_render_fail`（precheck 给出非阻断 warning 后，后续 render 失败）
      - `inloop_pass_offline_fail`（环内通过但离线独立裁判判不通过）
- [src/manim_harness/eval/models.py](file:///Users/pclong/projects_dev/vibe_projects/manim-harness/src/manim_harness/eval/models.py)
  - `TaskEvalResult` 新增：`trajectory_path: str | None = None`、`attribution: TrajectoryAttribution | None = None`、`visual_status: Literal["passed", "failed", "ungraded"] = "ungraded"`（`visual_passed` 作为派生兼容字段，仅 `"passed"` 为 `True`）、`code_identity: str | None = None`、`transport_retries: int = 0`、`stage_latency_ms: dict[str, float]`、`stage_tokens: dict[str, int]`。
  - `EvalSummary` 新增：`run_id: str | None = None`、`created_at: float | None = None`、`git_sha: str | None = None`、`worktree_diff_hash: str | None = None`、`memory_db_fingerprint: str | None = None`、`code_identities: list[str]`、`config_snapshot: dict[str, Any]`、`failure_category_counts: dict[str, int]`、`recovered_stage_counts: dict[str, int]`、`diagnostic_flag_counts: dict[str, int]`、`stage_latency_ms: dict[str, float]`、`stage_tokens: dict[str, int]`、`gateway_stats: dict[str, Any]`；`variant: str | None = None` 降级为可选历史兼容字段。
- [src/manim_harness/eval/metrics.py](file:///Users/pclong/projects_dev/vibe_projects/manim-harness/src/manim_harness/eval/metrics.py)
  - `build_eval_summary()` 聚合上述失败分布、恢复阶段分布、诊断信号计数、分阶段耗时与 token，同时保持锁定分母 `N` 与 `wilson_ci` 不变。
- [src/manim_harness/eval/runner.py](file:///Users/pclong/projects_dev/vibe_projects/manim-harness/src/manim_harness/eval/runner.py)
  - `run_benchmark()` 默认启用完整形态（全 `True`），去掉 `_resolve_variant_name`；产物目录改为 `output_dir / run_id`（默认 `<YYYYMMDD_HHMMSS>_<model_slug>_<short_sha>`）。
  - **Run 不可变契约（`run_meta.json`）**：启动时写入 `run_meta.json`，固定有序 `task_ids`、`task_content_hashes: dict[str, str]`（逐题 `prompt + rubric` 的 SHA-256）、`tasks_content_hash`、`model`、`config_snapshot`、`git_sha`、`worktree_diff_hash`（仅对 `src/` 与 `benchmarks/` 的 tracked diff + untracked 文件算 SHA-256，干净时记 `"clean"`，排除 `eval_outputs/` / `outputs/` / `data/`）以及冻结记忆模式下的 `memory_db_fingerprint`（按 `entries` 表逻辑内容 `ORDER BY id` 计算 SHA-256，不依赖物理 `.db` 字节）。新 Run 遇到已存在目录且未传 `--resume` 时拒绝覆盖；`--resume` 必须指向已有 Run，硬校验 `task_ids` / `tasks_content_hash` / `model` / `config_snapshot` / `memory_db_fingerprint`（`git_sha` 或 `worktree_diff_hash` 不一致默认拒绝，仅传 `--allow-code-drift` 时放行，记录 `code_identities` 并在每道新执行题的 `TaskEvalResult` 与 `TaskTrajectory` 标记所用 `code_identity`）。
- **有效配置快照**：`config_snapshot` 固定解析后的实际值，覆盖四层开关、生成与在线 VLM 模型及阈值、沙箱镜像/画质/超时、全局与分阶段重试预算、Gateway 策略、记忆库路径与检索参数、冻结状态及 `save_io`；不保存密钥。恢复时逐项硬校验。
  - 还记录 `fresh_memory`、在线 VLM 抽帧数、生成温度、嵌入模型；API endpoint 仅存 SHA-256，不存可能带鉴权参数的原文。
  - `--resume` 重跑异常题前，将旧题目录归档到 `retry_sessions/<task_id>/session_<timestamp>/`，保留先前轨迹和代码快照；`TaskEvalResult.previous_trajectory_paths` 指向旧轨迹，并将先前尝试与成本计入本 Run 聚合。重跑成功仍不算 `Pass@1`。
  - 新增 `run_id: str | None = None`、`save_io: bool = False`、`allow_code_drift: bool = False`、`gateway: ModelGateway | None = None` 参数；异常捕获后关联已落盘的 `trajectory.json` 写入 `TaskEvalResult`（`visual_status="ungraded"`）。benchmark 的 rubric 只存入轨迹供离线裁判使用，不传给环内生成器或 VLM。
- [src/manim_harness/eval/judge.py](file:///Users/pclong/projects_dev/vibe_projects/manim-harness/src/manim_harness/eval/judge.py)
  - `grade_summary_with_vlm()` 支持直接对 `<run_dir>/judge.json` 读写（同时兼容旧目录 `<eval_dir>/<variant>/judge.json`）；**移除**“遇到环内 `r.vlm_score` 就直接跳过”的旧分支，`--grade` 对所有有视频的题调用独立裁判，包括渲染后发生节点异常但仍保有视频的题。`VariantJudgeSummary` 记录 `judge_protocol_hash` 与 `min_score`。
  - **严格缓存键（五元组）**：仅当 `(judge_model, judge_protocol_hash, min_score, video_sha256, prompt_rubric_hash)` 五元组完全匹配且未传 `--force` 时才复用 `judge.json` 中的离线缓存。
  - `inloop_pass_offline_fail` 仅作为加载 `judge.json` 时的叠加诊断视图动态计算并回填 `EvalSummary`，**不写回**不可变的原始 `trajectory.json`。
- [src/manim_harness/eval/reporting.py](file:///Users/pclong/projects_dev/vibe_projects/manim-harness/src/manim_harness/eval/reporting.py)
  - 新增 `render_run_markdown(summary: EvalSummary) -> str`：当 `len(summary.code_identities) > 1` 时在顶部输出显著 **`[!WARNING] Mixed-code Run`** 横幅；输出总览指标（锁定分母 `N` + 95% Wilson CI）+ 失败类别分布表 + 恢复阶段分布表 + 分阶段耗时/Token 表（明确标注 `render (incl. in-container probe)` 与宿主机 `layout_analyze_ms`，不重复计费）+ 诊断信号汇总 + 难度分桶 + 逐题归因矩阵（区分 `visual_status`）。
  - 新增 `render_run_comparison_markdown(base: EvalSummary, target: EvalSummary) -> str`：按 `task_id` 与 `task_content_hashes[tid]` **双对齐**确定交集（同 ID 但内容变更的题单列为 `Modified Tasks`，不计入 `Fixed / Regressed`，并输出警告）；显式标明 **`Comparison Basis`**（双边拥有同一 `(judge_model, judge_protocol_hash, min_score)` 的 `judge.json` 时按 `Offline Visual Pass` 对比；否则先检验环内验收配置，仅配置一致时回退到 `Pipeline Pass` 并提示离线裁判不一致或缺席，严禁混用离线分数）；若任一侧为混合代码 Run 同样标明警告；输出 `Fixed (FAIL -> PASS)`、`Regressed (PASS -> FAIL)` 题单与失败分布变化。
- 无同一离线裁判协议时，只有验收配置（`enable_precheck` / `enable_layout_probe` / `enable_vlm_review`、在线 VLM 模型、阈值、抽帧数和 endpoint 身份）一致才将 Pipeline Pass 差异标为 `Fixed / Regressed`；否则只展示逐题状态与配置差异，提示先用同一离线裁判评分。
  - 原 `render_ablation_markdown` / `render_comparison_markdown` 保留为只读兼容历史多变体目录，或标记弃用。

### 2.4 CLI、多场景与 Studio 清理 V0–V3 预设
- [src/manim_harness/cli.py](file:///Users/pclong/projects_dev/vibe_projects/manim-harness/src/manim_harness/cli.py)
  - `eval` 命令：移除 `--variant`；默认跑完整最终形态；新增 `--run-name`、`--save-io`、`--allow-code-drift`、以及底层调试开关 `--precheck/--no-precheck`、`--layout-probe/--no-layout-probe`、`--vlm/--no-vlm`、`--memory/--no-memory`（默认全 `True`）。若 `enable_vlm_review=True` 且未配置 `VLM_API_KEY`，启动期直接报错退出（要求配置 key 或显式 `--no-vlm`）；交互式 `run` / Studio 仍允许无 VLM Key 本地降级为 `skip`（`vlm_score=None`，不计为视觉通过）。像 `run` 命令一样创建共享 `ModelGateway` 并注入 `LiteLLMClient`、`VLMVisualReviewer`、`DualChannelMemoryBank`。
  - `report` 命令：支持 `report <run_dir>`（生成/刷新单 Run 报告，可配合 `--grade` / `--judge-model`）、`report --compare <run_a> <run_b>`（生成 `comparison.md`）；旧多变体目录仅在显式检测到 `v0..v3` 子目录时走兼容汇总。
- [src/manim_harness/pipeline/multi_scene.py](file:///Users/pclong/projects_dev/vibe_projects/manim-harness/src/manim_harness/pipeline/multi_scene.py)
  - `run_multi_scene()` 移除 `variant: str = "v3"` 映射，改为显式布尔参数 `enable_precheck: bool = True`、`enable_layout_probe: bool = True`、`enable_vlm_review: bool = True`、`enable_memory: bool = True`，并为每个子场景传入 `task_id=job_id`、`scene_id=f"scene_{spec.index}"`。
- [src/manim_harness/server/models.py](file:///Users/pclong/projects_dev/vibe_projects/manim-harness/src/manim_harness/server/models.py)、[app.py](file:///Users/pclong/projects_dev/vibe_projects/manim-harness/src/manim_harness/server/app.py)、[manager.py](file:///Users/pclong/projects_dev/vibe_projects/manim-harness/src/manim_harness/server/manager.py)、[repository.py](file:///Users/pclong/projects_dev/vibe_projects/manim-harness/src/manim_harness/server/repository.py)、[static/index.html](file:///Users/pclong/projects_dev/vibe_projects/manim-harness/src/manim_harness/server/static/index.html)
  - `CreateJobRequest` 移除 `variant` 字段（Pydantic 默认 `extra="ignore"`，旧请求体即使携带 `variant` 也不会报 422），默认走完整最终流程，可选暴露底层 `enable_*` 调试开关。
  - SQLite `jobs` 表保留 `variant` 列不做破坏性迁移，新提交任务写入 `"full"`，历史 `v0..v3` 记录仍可正常读取展示；`retry_job` 统一使用默认完整流程重试。
  - `index.html` 删除 `Harness 消融档位 (Dev)` 的 V0–V3 按钮组及 `mh_variant` 的 `localStorage` 读写。

---

## 3. 核心数据 Schema 与目录结构

### 3.1 Run 目录树
```text
eval_outputs/
└── 20261212_223000_deepseek-chat_a1b2c3d/   # run_id (可由 --run-name 指定)
    ├── run_meta.json                         # 不可变 Run 契约（task_ids、tasks_content_hash、git_sha、config）
    ├── summary.json                          # EvalSummary（含聚合归因分布、gateway_stats、config_snapshot）
    ├── judge.json                            # 可选：离线独立 VLM 统一评判结果
    ├── report.md                             # 单 Run 归因与诊断报告
    └── <task_id>/
        ├── scene.py                          # 最终（或最优回滚后）代码
        ├── GeneratedScene.mp4                # 最终（或最优回滚后）视频
        ├── trajectory.json                   # TaskTrajectory（步骤时间线 + 归因）
        ├── attempts/
        │   ├── attempt_1.py                  # 第 1 轮生成代码快照
        │   └── attempt_2.py                  # 第 2 轮修复代码快照
        └── io/                               # 仅 --save-io 时生成
            ├── step_02_generate.json         # 完整 messages 与 raw_text
            └── step_05_vlm_review.json       # VLM 完整输入与原始输出
```

### 3.2 核心 Schema 定义（精简）

| 模型 | 关键字段 | 说明 |
| --- | --- | --- |
| `RunMeta` | `run_id`, `created_at`, `git_sha`, `resumed_git_shas`, `worktree_diff_hash`, `memory_db_fingerprint`, `code_identities`, `model`, `benchmark_name`, `task_ids`, `task_content_hashes`, `tasks_content_hash`, `config_snapshot` | 落盘为 `run_meta.json`，校验 `--resume` 与跨 Run 题目/代码/记忆一致性 |
| `TraceStep` | `step_index`, `attempt`, `stage`, `outcome`, `error_category`, `duration_ms`, `prompt_tokens`, `completion_tokens`, `transport_retries`, `code_snapshot_path`, `io_path`, `detail` | `stage` 枚举含 `memory_retrieve` / `generate` / `precheck` / `render` / `layout_probe` / `duration_check` / `vlm_review` / `fix` / `rollback_best` / `distill_memory`；`outcome` 为 `pass` / `fail` / `warn` / `skip` / `fallback` |
| `TrajectoryAttribution` | `terminal_failure_stage`, `terminal_failure_category`, `terminal_error_subtype`, `encountered_failure_categories`, `recovered_stages`, `used_best_rollback`, `diagnostic_flags` | 全部由确定性规则生成；`recovered_stages` 仅通过题非空，允许多个阶段 |
| `TaskTrajectory` | `schema_version=1`, `task_id`, `scene_id`, `prompt`, `model`, `status`, `video_path`, `visual_status`, `code_identity`, `attempts`, `max_retries`, `config_snapshot`, `steps: list[TraceStep]`, `attribution: TrajectoryAttribution` | 预留 `scene_id` 支持单/多场景统一落盘；异常后的视频指针供离线裁判使用 |
| `EvalSummary` | `run_id`, `created_at`, `git_sha`, `worktree_diff_hash`, `memory_db_fingerprint`, `code_identities`, `model`, `benchmark_name`, `config_snapshot`, `total_tasks`, `render_pass_rate`, `visual_pass_rate`, `failure_category_counts`, `recovered_stage_counts`, `diagnostic_flag_counts`, `stage_latency_ms`, `stage_tokens`, `gateway_stats`, `results`, `variant=None` | `variant` 仅用于反序列化旧版 `summary.json` |

---

## 4. 兼容策略与测试迁移清单

### 4.1 向后兼容策略
- **历史 `summary.json` / `judge.json`**：`EvalSummary.variant` 保留为 `str | None = None`，旧字段缺失的新增归因字段均带默认空值；`report` 能继续读取旧 `v0..v3` 目录。
- **历史 Studio SQLite 与旧接口请求**：`jobs` 表不删 `variant` 列，历史作业可查可重试（重试时升级为完整流程）；旧客户端若在 `POST /api/jobs` 中传入 `variant`，Pydantic 默认忽略，不触发 422。
- **单题产物兼容**：新执行统一写 `trajectory.json`；若外部工具仍读 `trace.json`，保留精简摘要字段或由测试断言迁移到 `trajectory.json`。

### 4.2 测试迁移与新增清单
| 现有测试 | 处理方式 |
| --- | --- |
| `tests/test_graph_v0.py` | 迁移为使用 `build_graph(..., enable_precheck=False, enable_layout_probe=False, enable_vlm_review=False, enable_memory=False)` 与 `run_pipeline(...)`（移除 `run_v0_pipeline` 调用），重命名或保留覆盖纯渲染循环验证 |
| `tests/test_graph_v1.py` / `v2.py` / `v3.py` | 去掉对 `trace["variant"] == "v1/v2/v3"` 的强断言，补充对 `trajectory.json` 中 `steps`、`attempts/attempt_N.py`、`warnings` 与 `attribution` 的断言 |
| `tests/test_eval_runner.py` | 迁移为基于 `run_id` 的 `run_benchmark`、新 `render_run_markdown` / `render_run_comparison_markdown` 与 `grade_summary_with_vlm(<run_dir>)`；保留一组旧格式 `EvalSummary` 反序列化兼容用例 |
| `tests/test_multi_scene.py` | 移除 `variant="v3"` 传参，改为默认参数及显式 `enable_*` 测试，校验 `scene_id` 透传 |
| `tests/test_server_api.py` | 移除请求体中的 `"variant": "v3"`（额外加一条带旧 `"variant": "v0"` 字段仍返回 202 且走完整流程的兼容测试） |
| **新增测试** | `tests/test_eval_attribution.py`（覆盖 10 类失败归因、多阶段恢复、4 类诊断信号、`ActiveStepTracker` 异常节点自身阶段与 `trajectory.json` 落盘、`run_meta.json` 含 `worktree_diff_hash` / `memory_db_fingerprint` 校验与 `--allow-code-drift` 混合代码标记、离线 `--grade` 真实重判与五元组协议缓存、跨 Run `task_content_hashes` 交集 + `Comparison Basis` 协议对齐与 `Fixed/Regressed` 对比、`visual_status="ungraded"` 与 `nodes.py:468` `None` 守卫、`--save-io` 开关、并发 `gateway_call_context` 私有列表隔离） |

---

## 5. 分步实施计划与验收标准

### Phase 1：L1 网关上下文 + 轨迹 Schema、异常落盘与节点埋点
- **交付物**：`llm/policy.py`、`llm/gateway.py`、`agent/trajectory.py`、`agent/state.py`、`agent/nodes.py`、`agent/graph.py`、`agent/__init__.py`、`verify/vlm_reviewer.py`、`sandbox/docker_runner.py`。
- **验收标准**：
  - `run_pipeline()` 默认启用全四层能力，产出 `trajectory.json` 与 `attempts/attempt_N.py`；节点异常时通过 `ActiveStepTracker` 与 `finally` 落盘已完成步骤、失败节点自身步骤与终止错误；`save_io=False` 时不生成 `io/` 目录，`save_io=True` 时生成且与 `TraceStep.io_path` 对应。
  - `VLMReviewResult` 在 `skipped=True` 时 `score is None`（`nodes.py:468` 守卫 `score is not None` 不触发 `TypeError`）；抽帧为空或 `layout_probe.json` 缺失时记为 `infra_or_llm` 检查失败并保持 `visual_status="ungraded"`，不假通过。
  - `ModelGateway` 通过上下文私有列表在并发场景下把 `task_id / scene_id / attempt / stage` 精确写入 `CallTelemetry`，且 `TraceStep.transport_retries` 准确反映传输重试次数。
  - 验收命令：`uv run pytest tests/test_retry_architecture.py tests/test_graph_v1.py tests/test_graph_v2.py tests/test_graph_v3.py -v`

### Phase 2：确定性归因 + Run-centric 评测、契约校验与独立裁判
- **交付物**：`eval/attribution.py`、`eval/models.py`、`eval/metrics.py`、`eval/runner.py`、`eval/judge.py`、`eval/reporting.py`。
- **验收标准**：
  - `build_attribution()` 对所有失败类别、多阶段恢复、`repeated_same_error` / `fix_regressed_vlm` / `precheck_warning_then_render_fail` / `inloop_pass_offline_fail` 全部规则命中。
  - `run_benchmark()` 输出到 `<out>/<run_id>/` 并写 `run_meta.json`（含 `worktree_diff_hash`、`memory_db_fingerprint`、`task_content_hashes`），拒绝覆盖同名新 Run，`--resume` 严格校验契约（仅 `--allow-code-drift` 允许代码漂移并标记混合代码 Run）。
  - `judge.py` 对有视频题真实重判并按五元组（含 `judge_protocol_hash`）复用缓存，`inloop_pass_offline_fail` 仅在叠加视图计算，不写回 `trajectory.json`。
  - `render_run_markdown()` 与 `render_run_comparison_markdown()` 正确渲染锁定分母 `N`、95% CI、不重复计费的耗时列、Mixed-code 横幅、`task_content_hashes` 交集与 `Modified Tasks`、协议对齐的 `Comparison Basis` 与 `Fixed/Regressed` 清单。
  - 验收命令：`uv run pytest tests/test_eval_runner.py tests/test_eval_attribution.py -v`

### Phase 3：CLI、Multi-Scene 与 Studio 清理 V0–V3 预设
- **交付物**：`cli.py`、`pipeline/multi_scene.py`、`server/*`、`agent/graph.py`（删除 `build_v0_graph` / `run_v0_pipeline` / `_resolve_variant`）。
- **验收标准**：
  - `manim-harness eval` 无 `--variant`，缺 `VLM_API_KEY` 时在默认开启 VLM 下启动报错退出；支持 `--run-name`、`--save-io`、`--allow-code-drift` 与 `--no-*` 调试开关，并注入共享 `ModelGateway`。
  - `manim-harness report` 支持单 Run 目录与 `--compare <run_a> <run_b>`。
  - Studio 前端与 API 不再暴露 V0–V3 预设，历史 SQLite 数据与带旧 `variant` 字段请求可正常兼容。
  - 验收命令：`uv run pytest tests/test_multi_scene.py tests/test_server_api.py -v`

### Phase 4：全量回归与静态检查
- **验收命令**：
  - `uv run pytest -m "not docker" -q`（全部非 Docker 用例通过）
  - `uv run ruff check src/ tests/`（0 errors）

---

## 风险与取舍说明
1. **并发场景下的上下文隔离**：`gateway_call_context` 基于 `contextvars.ContextVar` 实现，在 `ThreadPoolExecutor` / `threading.Thread` 中需在子线程入口显式继承或由节点内直接包裹（各节点在工作线程内同步执行，直接在节点调用处进入 `with gateway_call_context(...)` 最稳妥，不依赖线程上下文复制）。
2. **`--resume` 与 `trajectory.json` 一致性**：断点续跑从 `summary.json` 恢复已完成的 `TaskEvalResult` 时，直接保留原 `trajectory_path` 与 `attribution`，避免重复覆盖已完成任务的轨迹文件。
3. **不保留隐式 `v0..v3` 别名**：CLI 与新 API 直接移除 `variant`，避免双轨维护带来的心智负担；仅在反序列化层保留只读兼容字段。

## 实施与自检记录（2026-12-12）

- Run 契约、恢复审计、异常轨迹、逐轮代码快照、可选原始 I/O、Gateway 上下文关联、确定性归因、离线裁判缓存和协议对齐比较已实现。
- CLI、Multi-Scene 与 Studio 的 V0–V3 用户预设已移除；历史报告和 SQLite 字段保留只读兼容。
- `pytest -q`：135 通过（其中 5 个 Docker 用例）；`ruff check src/ tests/` 与 `git diff --check` 通过。
- 为达到全仓 Ruff 门槛，自动迁移了旧式 `Optional` 注解，并对 Typer 必需的 `Option` / `Argument` 默认值增加文件级 B008 例外；其余少量旧规则提示按原有回退语义就地修正或标注。
