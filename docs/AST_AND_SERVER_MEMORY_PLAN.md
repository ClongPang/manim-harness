# AST 预检非阻断改造 & Web 服务内存硬上限改造执行计划

> **核心原则**：
> 1. **Harness 应尊重模型能力上限**：静态预检只阻断 100% 确定的硬错误，启发式方法检查退出阻断路径，不做半吊子静态类型系统。
> 2. **内存必须有真正的硬上限**：数据库存历史、内存管活跃，同时收紧“缓存任务数、单任务内存事件缓冲、排队准入上限”三个维度，并完整保留重启后与历史任务的 SSE 顺序回放。

---

## 一、模块一：AST 预检去误报与非阻断改造

### 1.1 问题根因与设计取舍
- **当前问题**：[ast_checker.py](file:///Users/pclong/projects_dev/vibe_projects/manim-harness/src/manim_harness/precheck/ast_checker.py#L202-L246) 通过递归剥离链式调用（`Axes().plot(f)` → 误判为 `Axes`）与全局扁平收集变量类型，导致对合法链式调用或局部重名变量误报 `UNKNOWN_METHOD` 并阻断渲染。
- **为什么不补作用域分析器**：Python 中构造器名可能被局部定义遮蔽，方法也可能由动态注入提供（例如运行时注入的 `narration_beat`）。静态分析永远无法保证零误报，强模型越容易写出合法的高阶动态结构，越容易被粗糙规则误杀。
- **最终取舍**：
  1. **删除链式返回类型递归**：`_infer_root_class` 仅识别直接构造器赋值（`x = ClassName(...)`），遇到链式调用直接返回 `None`；**不新增作用域分析器**。
  2. **`UNKNOWN_METHOD` 退出阻断路径**：在 `PrecheckResult` 新增 `warnings: list[PrecheckIssue]`；`UNKNOWN_METHOD` 写入 `warnings`，`res.passed` 仅由确定性硬错误（`SYNTAX_ERROR` / `MISSING_SCENE` / `FORBIDDEN_CALL` / `DEPRECATED_API` / `LATEX_SYNTAX` / `UNKNOWN_SYMBOL`）决定。

### 1.2 具体改动清单
- **[ast_checker.py](file:///Users/pclong/projects_dev/vibe_projects/manim-harness/src/manim_harness/precheck/ast_checker.py)**：
  - `PrecheckResult` 增加 `warnings: list[PrecheckIssue] = Field(default_factory=list)`。
  - 简化 `_infer_root_class`：移除 `ast.Attribute` 递归分支，仅匹配 `ast.Call(func=ast.Name)` 且在 `self.class_members` 中。
  - `_check_class_member_calls` 将发现的 `UNKNOWN_METHOD` 写入 `warnings` 而非阻断 `issues`。
  - `_finish(issues, warnings, start)`：仅当 `issues` 非空时判为 `passed=False`；`warnings` 可附带在日志/提示中（或仅在有阻断错误时附带参考，不单独触发 `precheck_failed`）。
- **[test_ast_precheck.py](file:///Users/pclong/projects_dev/vibe_projects/manim-harness/tests/test_ast_precheck.py)**：
  - 调整 `test_catches_unknown_method_on_known_class_and_latex_braces`：验证 `UNKNOWN_METHOD` 出现在 `res.warnings` 中，其余确定性错误仍在 `res.issues` 中。
  - 新增测试用例：
    1. 链式调用 `curve = Axes().plot(lambda x: x**2); curve.make_smooth()` 零误报（`warnings == []`、`passed is True`）；
    2. 仅存在 `UNKNOWN_METHOD` 时 `res.passed is True`（不阻断进入沙箱）。

---

## 二、模块二：Web 服务内存硬上限与 SQLite 按需回放

### 2.1 复杂度与内存边界的精确界定
- **启动阶段**：不再全量加载 `jobs` 与全表 `job_events` 进内存，只执行“将上次未完成的 `queued`/`running` 行标为 `interrupted` + 兼容扫描旧版 `job_meta.json` 目录”。其耗时取决于**待更新的中断行数与旧目录数量**（消除全表历史事件加载的内存与耗时开销）。
- **运行期内存硬上限（三维度同时收紧）**：
  1. **活跃表 + 有界终态 LRU**：`_active: dict[str, JobRecord]` 仅保留 `queued`/`running` 任务；终态任务迁入 `_cache: OrderedDict[str, JobRecord]`（默认 `max_cached_jobs = 64`），超限淘汰最久未访问记录。
  2. **单任务内存事件缓冲有界**：`JobRecord.events` 改为 `deque(maxlen=max_memory_events)`（默认 `200`）并记录递增 `event_id`；详情页只取最近事件，完整事件全量落盘 SQLite `job_events`。
  3. **排队准入上限**：新增 `max_queued_jobs`（默认 `32`）；由固定数量工作线程消费可移除的有界队列，超出上限时返回 HTTP `429`，取消排队任务立即释放名额。

### 2.2 具体改动清单
- **[models.py](file:///Users/pclong/projects_dev/vibe_projects/manim-harness/src/manim_harness/server/models.py)**：
  - `JobRecord.events` 改用保存 `(SQLite id, payload)` 的 `collections.deque(maxlen=200)`，增加 `evicted_through_id: int = 0`（记录最近被覆盖事件的 id）与 `last_event_id: int = 0`。
- **[repository.py](file:///Users/pclong/projects_dev/vibe_projects/manim-harness/src/manim_harness/server/repository.py)**：
  - 启动方法拆分：
    - `mark_stale_interrupted() -> int`：仅 `UPDATE jobs SET status = 'interrupted' WHERE status IN ('queued', 'running')`。
    - `import_legacy_meta() -> int`：仅导入尚未入库的 `job_*/job_meta.json`，不加载全表进内存。
  - 按需查询方法：
    - `list_recent(limit: int = 20) -> list[JobRecord]`：仅查 `jobs` 表摘要列（**不查 `job_events`**），保留生成 `final_video_url`、`subtitles_url` 所需的信息。
    - `get_job(job_id: str, recent_events_limit: int = 100) -> JobRecord | None`：按 `job_id` 查询单条任务并仅加载最近 N 条事件；构造缓冲时使用相同容量，避免 N 大于 200 时预先截断。
    - `append_event(job_id: str, payload: dict[str, Any]) -> int`：插入 `job_events` 并返回单调递增的自增 `id`。
    - `iter_events(job_id: str, after_id: int = 0, batch_size: int = 200) -> Iterator[tuple[int, dict[str, Any]]]`：按 `id > after_id ORDER BY id ASC` 分批读取 SQLite 中的完整历史事件流。
- **[manager.py](file:///Users/pclong/projects_dev/vibe_projects/manim-harness/src/manim_harness/server/manager.py)** & **[app.py](file:///Users/pclong/projects_dev/vibe_projects/manim-harness/src/manim_harness/server/app.py)**：
  - `JobManager.__init__` 新增 `max_cached_jobs: int = 64`、`max_queued_jobs: int = 32`、`max_memory_events: int = 200`；启动仅调用 `mark_stale_interrupted()` 与 `import_legacy_meta()`。
  - 状态维护：
    - `submit(...)` 先校验当前活跃/排队数，超过 `max_queued_jobs` 时抛出 `QueueFullError`（`app.py` 路由层捕获并返回 HTTP `429`）。
    - 固定工作线程从可移除队列取任务；取消排队任务时立即从队列移除并释放名额。取任务后的取消判断与切换为 `running` 在同一个 `rec.cond` 临界区完成。
    - 任务进入终态（`succeeded` / `partial` / `failed` / `error` / `cancelled`）时，从 `_active` 移入 `_cache`（LRU 淘汰超限条目）。
  - 统一查询：
    - `get(job_id)`：先查 `_active` → 再查 `_cache`（命中则 `move_to_end`）→ 未命中则调用 `_repo.get_job(job_id)`（若为终态则放入 `_cache`）。
    - `list_jobs(limit)`：从 `_repo.list_recent(limit)` 获取有序列表，并用 `_active` 中的实时内存态覆盖同 ID 条目。
  - **重启与历史任务 SSE 完整回放（关键）**：
    - 内存缓冲保存每条事件的 `(SQLite id, payload)`；同一任务的落库、加入缓冲与唤醒订阅者按 id 顺序串行执行，终态事件也须先落库再结束流。
    - `iter_events(job_id)`：
      1. 首次订阅或 `last_sent_id < rec.evicted_through_id` 时，通过 `_repo.iter_events(job_id, after_id=last_sent_id)` 从 SQLite 按 `id ASC` 流式补齐历史事件；
      2. 追平后从 `rec.cond` 内存缓冲读取增量，利用 `event_id > last_sent_id` 去重；实时热路径不重复查询 SQLite。
- **[serializers.py](file:///Users/pclong/projects_dev/vibe_projects/manim-harness/src/manim_harness/server/serializers.py)**：`deque` 不支持切片；详情序列化需从缓冲中提取最近事件，保持原有 `events` 字段格式。
- **[test_server_api.py](file:///Users/pclong/projects_dev/vibe_projects/manim-harness/tests/test_server_api.py)**：
  - 保留并验证现有重启恢复与 SSE 回放测试（`test_server_sqlite_persistence_restart_replay_and_retry`）。
  - 新增测试用例：
    1. `max_cached_jobs=2` 下提交 4 个终态任务，验证内存中仅保留 2 个 LRU，被淘汰任务通过 `GET /api/jobs/{id}` 与 `GET /api/jobs/{id}/events` 仍可按需回源并完整回放 SSE；
    2. `max_memory_events=3` 下产生 6 条事件，验证内存仅留最近 3 条而 SSE 仍从 SQLite 完整回放全部 6 条；
    3. 并发发布同一任务的事件，验证 SSE 不漏、不重复；落后于缓冲时 SQLite 补齐，追平后不再查库；`recent_events_limit > 200` 不截断。
    4. 超出 `max_queued_jobs` 返回 HTTP `429`；取消排队任务后立即允许新任务入队，已取消任务不会切换为 `running`。

---

## 三、明确不做的边界与风险防线

### Non-Goals
- 不在 AST 预检中新增作用域分析器或方法返回类型表。
- 不新增 `ModelProfile` 抽象层，继续以现有开关和 `StageRetryPolicy` 驱动消融。
- 不引入 Redis / PostgreSQL 等外部存储。

### 风险防线
- **锁顺序一致性**：`JobManager._lock`（管 `_active`/`_cache` 迁移）与 `JobRecord.cond`（管单任务状态和 SSE 唤醒）严格分层，不在持有 `rec.cond` 时反向获取 `_lock`，避免死锁。
- **SSE 切换去重**：基于 SQLite `job_events.id` 单调递增编号进行 `after_id` 去重，确保 SQLite 历史回放切到内存实时推送时零重复、零丢失。
- **HTTP 契约全兼容**：`/api/jobs`、`/api/jobs/{id}`、`/api/jobs/{id}/events`、`/api/jobs/{id}/retry` 响应字段与格式保持不变。

---

## 四、验收标准（Acceptance Criteria）

- [x] `UNKNOWN_METHOD` 退出阻断路径进入 `PrecheckResult.warnings`，链式调用 `Axes().plot(...)` 无误报。
- [x] `JobManager` 启动不再全量加载历史任务与全表 `job_events`，且同时具备 `max_cached_jobs`、`max_memory_events`、`max_queued_jobs` 三重边界。
- [x] 服务重启后、LRU 淘汰后、以及内存事件截断后的 SSE 回放均能从 SQLite 按 `id` 顺序完整输出，无丢事件、无重复。
- [ ] 全量离线单元测试（`uv run pytest -m "not docker" -q`）与 `ruff check` 全部通过。
