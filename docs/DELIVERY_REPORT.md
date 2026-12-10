# `manim-harness` 会话交付文档

> **核心结论（Render Pass != Visual Usability）**：在 5 道高难度数学与算法动画基准题上，裸调用大模型生成代码（`V0`）渲染成功率达 100%，但经统一多模态视觉裁判审查后**视觉可用率仅 40.0%**。`manim-harness` 通过 **AST 静态预检 + 静止帧几何包围盒探针 + 运动感知 VLM 审校 + 双通道情景记忆（$M^+/M^-$）+ Edge TTS 音画同步闭环**，将统一视觉通过率提升至 **80.0%–100.0%**，热启动记忆复用下 **Pass@1 达 80.0%**（命中记忆任务 **3/3 = 100%** 一次通过）。

---

## 一、项目定位与核心融合价值

项目目录：`/Users/pclong/projects_dev/vibe_projects/manim-harness`（详见 [README.md](../README.md)）

`manim-harness` 吸收融合了两个开源标杆仓库的优势，并补齐了安全隔离、低成本确定性检验、跨任务记忆进化与量化评测短板：

1. **融合 `makefinks/manim-generator`（单场景多模态自愈底座）**：
   - 继承“生成 → 渲染 → 视觉审校 → 报错修复”的多轮迭代闭环、LiteLLM 多模型解耦与 `scene.py` / `trace.json` 全链路留痕。
2. **融合 `jwj1342/Paper2Manim`（长视频分镜编排与有声成片）**：
   - 继承将复杂主题拆分为多个独立分镜（`SceneSpec`）、分别生成并拼接成片、结合旁白配音的完整产品链路。
3. **本项目的 5 项关键工程创新**：
   - **无网加固 Docker 沙箱与并发池**：`--network=none` 容器隔离（内存/CPU/PID 限额与超时强杀）+ `ThreadPoolExecutor` 多分镜并发；
   - **两阶段确定性漏斗**：10ms AST 静态预检（基于 586 个 Manim CE 0.22.1 导出符号）+ 0 Token 静止帧 AABB 越界/重叠探针，提前过滤低级错误再进入 VLM；
   - **4fps 运动感知静止抽帧**：基于灰度帧间差分，避开 `Transform` 渐变重影帧；
   - **相关性门控双通道记忆（$M^+/M^-$）**：SQLite WAL + FTS5 BM25 + Unigram/Bigram 余弦相似度阈值与日志噪声清洗，彻底消除跨领域上下文污染；
   - **Audio-First 音画同步 + 消费级 Studio**：免费 Edge TTS 先测每句语音秒数并反向约束 Manim `run_time` / `self.wait`，自动生成同步 WebVTT 字幕与渐进式披露浅色 Studio UI。

---

## 二、端到端系统架构

```mermaid
flowchart LR
    U["用户请求 / Web Studio"] --> PL["plan_scenes (1..4 分镜拆解)"]
    PL --> TTS["build_narration_plan (Edge TTS + ffprobe 测时 + subtitles.vtt)"]
    TTS --> RM["retrieve_memory (SQLite FTS5 M+/M- 门控检索)"]
    RM --> GEN["generate (注入记忆与 run_time/wait 约束)"]
    GEN --> AST["precheck (10ms AST 静态预检)"]
    AST -- "拦截" --> FIX["fix (保留旁白时长约束修复)"]
    AST -- "通过" --> DK["docker_runner + layout_probe (无网沙箱 + AABB 探针)"]
    DK -- "报错 / 越界重叠" --> FIX
    DK -- "几何通过" --> VLM["vlm_review (4fps 静止抽帧 -> qwen3.8-flash)"]
    VLM -- "视觉驳回 (<7分)" --> FIX
    FIX --> AST
    VLM -- "视觉通过" --> DM["distill_memory (写入干净 M+/M-)"]
    DM --> MUX["mux_audio_video + concat_videos (音画混流 / 分镜拼接)"]
    MUX --> OUT["final.mp4 + subtitles.vtt + SSE 实时预览"]
```

---

## 三、核心模块与代码交付清单

| 层级 | 核心文件 | 核心职责 |
| --- | --- | --- |
| **CLI 与配置** | [cli.py](../src/manim_harness/cli.py)、[config.py](../src/manim_harness/config.py) | `check` / `build-sandbox` / `run --narration` / `eval --variant all` / `report --grade-baseline` / `serve` / `memory` 命令体系 |
| **API 容错** | [llm_retry.py](../src/manim_harness/llm_retry.py) | 统一 LiteLLM 指数退避重试（防断流超时），对认证与余额不足错误快速失败，抑制刷屏日志 |
| **LangGraph 编排** | [graph.py](../src/manim_harness/agent/graph.py)、[state.py](../src/manim_harness/agent/state.py)、[prompts.py](../src/manim_harness/agent/prompts.py) | V0/V1/V2/V3 图状态机、`on_event` 节点实时流回调、旁白时长约束注入与 `trace.json` 落盘 |
| **AST 预检** | [ast_checker.py](../src/manim_harness/precheck/ast_checker.py)、[manim_symbols.json](../src/manim_harness/precheck/manim_symbols.json) | 约 10ms 检测语法错误、`Scene` 缺失、危险系统调用、ManimGL 废弃 API 及未知符号建议 |
| **Docker 沙箱** | [docker_runner.py](../src/manim_harness/sandbox/docker_runner.py)、[Dockerfile](../docker/Dockerfile) | `--network=none` 只读/限额沙箱、超时强制 `docker kill` 与探针包装注入 |
| **几何与视觉验证** | [layout_probe.py](../src/manim_harness/verify/layout_probe.py)、[vlm_reviewer.py](../src/manim_harness/verify/vlm_reviewer.py) | 静止帧 AABB 越界/重叠定量探测；4fps `64x36` 灰度差分稳态抽帧 + 阿里百炼 `qwen3.8-flash` 视觉审校 |
| **双通道情景记忆** | [episodic_memory.py](../src/manim_harness/memory/episodic_memory.py) | SQLite WAL + FTS5 BM25 + 余弦相似度门控检索（`min_relevance=0.25`）与异常摘要清洗 |
| **Edge TTS 配音** | [tts.py](../src/manim_harness/audio/tts.py) | 中/英音色自动匹配、逐句语音测时、`run_time`/`wait` 约束生成、MP3 拼接、WebVTT 字幕与 `tpad` 补帧混流 |
| **多分镜并发编排** | [multi_scene.py](../src/manim_harness/pipeline/multi_scene.py) | 1..4 分镜 LLM 规划、`ThreadPoolExecutor` 并发沙箱渲染、FFmpeg 带音轨拼接与整片字幕时间轴合并 |
| **Web Studio 服务** | [app.py](../src/manim_harness/server/app.py)、[index.html](../src/manim_harness/server/static/index.html) | FastAPI 异步任务队列、全局并发信号量、磁盘持久化、SSE 事件流、取消/源码/旁白接口与浅色渐进披露 UI |
| **分层评测体系** | [runner.py](../src/manim_harness/eval/runner.py)、[manim_bench_mini.json](../benchmarks/manim_bench_mini.json) | 15 题分层基准集（Easy/Medium/Hard 各 5）、单题异常隔离、离线基线 VLM 补评与四版本消融报表生成 |

---

## 四、实测消融数据与可视化对比

> 测试条件：5 道 Hard 题（Attention 机制、傅里叶本轮、快排分区、贝叶斯面积图、3D 马鞍面），生成模型 `deepseek/deepseek-flash`，统一视觉裁判 `openai/qwen3.8-flash`（及格线 >= 7/10）。原始汇总见 [ablation_report.md](../eval_outputs_hard/ablation_report.md) 与 [report.md](../eval_outputs_hard_warm/v3/report.md)。

### 1. 主消融实验（统一 VLM 视觉裁判口径）

| 指标 | V0（裸跑沙箱） | V1（+AST 预检） | V2（+几何+VLM） | V3 Cold（+记忆） | V3 vs V0 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Render Pass Rate（可运行率）** | 5/5 (100.0%) | 5/5 (100.0%) | 5/5 (100.0%) | 5/5 (100.0%) | 0.0pp |
| **Visual Pass Rate（统一视觉通过率）** | **2/5 (40.0%)** | **3/5 (60.0%)** | **4/5 (80.0%)** | **5/5 (100.0%)** | **+60.0pp** |
| **Avg VLM Score（均分）** | 6.00 | 6.60 | 7.60 | 7.40 | +1.40 |
| **Zero-Overlap Rate** | N/A | N/A | 80.0% | 100.0% | — |
| **Avg Attempts** | 1.00 | 1.00 | 2.20 | 1.40 | +0.40 |
| **Layout Probe Catches** | 0 | 0 | 2 | 0 | 0 |
| **VLM Rejections** | 0 | 0 | 5 | 2 | +2 |
| **Total Tokens** | 71,783 | 76,290 | 171,323 | 118,459 | +46,676 |

### 2. 情景记忆进化实验（无记忆 vs 冷启动 vs 热启动）

| 指标 | V2（无记忆） | V3 Cold（空白记忆库） | V3 Warm（复用沉淀记忆） |
| --- | ---: | ---: | ---: |
| **Pass@1 Rate（首轮通过率）** | 1/5 (20.0%) | 3/5 (60.0%) | **4/5 (80.0%)** |
| **Visual Pass Rate** | 4/5 (80.0%) | **5/5 (100.0%)** | 4/5 (80.0%) |
| **Avg VLM Score** | 7.60 | 7.40 | **7.80** |
| **Memory Hits / Saved** | 0 / 0 | 0 / 4 | **4 / 4** |

- 在 `V3 Warm` 中，3 道命中同领域记忆的任务（`h01_attention_mechanism`、`h03_quicksort_partition`、`h04_bayes_theorem_area`）**全部一次通过（3/3 = 100% Pass@1）**，平均 VLM 分达 **8.33**（`8`、`9`、`8`）；未命中的跨领域任务实现 `0` 误召回。

### 3. Before / After 真实成片关键帧对比

| 题目 | V0 基线（渲染成功但未通过统一视觉裁判） | V3 Warm（自愈 + 记忆进化） |
| --- | --- | --- |
| **`h01_attention_mechanism`** | ![V0 Attention](assets/h01_attention_v0.png)<br>**`RENDER_ONLY`（VLM 5/10，Attempt 1）**：仅画到 `Scores`，缺 `A · V -> Output` 完整数据流 | ![V3 Attention](assets/h01_attention_v3.png)<br>**`PASS`（VLM 8/10，Attempt 1，Mem Hits=1）**：端到端 Attention 计算流完整清晰 |
| **`h02_fourier_epicycles`** | ![V0 Fourier](assets/h02_fourier_v0.png)<br>**`RENDER_ONLY`（VLM 4/10，Attempt 1）**：直接画了理想方波且与坐标轴冲突，子圆重叠 | ![V3 Fourier](assets/h02_fourier_v3.png)<br>**`PASS`（VLM 9/10，Attempt 1）**：准确渲染傅里叶部分和逼近与吉布斯振铃 |

---

## 五、关键工程踩坑与解决复盘

1. **V3 跨领域记忆污染（已彻底根治）**：
   - **现象**：早期未设相似度门槛时，微积分题记忆被注入图算法 BFS，导致 Medium `Pass@1` 降至 0%、Token 暴涨；且原始异常日志里的终端进度条噪音污染 prompt。
   - **方案**：在 [episodic_memory.py](../src/manim_harness/memory/episodic_memory.py) 中增加停用词过滤、`min_relevance=0.25` 与 `snippet_min_relevance=0.45` 双重门控，以及 Manim 进度条/路径清洗器。
2. **均匀抽帧导致 VLM 重影误杀（已根治）**：
   - **现象**：固定比例时间戳容易落在 `Transform` 或淡入淡出过渡帧上，使 VLM 误判文字模糊/重影。
   - **方案**：在 [vlm_reviewer.py](../src/manim_harness/verify/vlm_reviewer.py) 中用 `ffmpeg` 按 `4fps` 采样 `64x36` 灰度小图，选取非黑屏且帧间差分最小的静止稳态帧送审。
3. **SSE 终态竞态漏发事件（测试捕获并修复）**：
   - **现象**：`JobManager._worker` 原先先更新 `rec.status = res.status` 再追加 `job_completed` 事件，导致高频 SSE 监听线程提前退出而漏收终态事件。
   - **方案**：在 [app.py](../src/manim_harness/server/app.py) 中将 `rec.events.append(completed_ev)` 与 `rec.status = res.status` 合并进同一把 `rec.cond` 原子锁区间。
4. **产品化与开发者调试兼顾**：
   - [index.html](../src/manim_harness/server/static/index.html) 采用 **Apple HIG × Google Material 3 浅色视觉规范** 与 **渐进式披露**：默认界面对普通用户隐藏一切技术术语，仅保留 3 步创作、4 步进度、带同步字幕的视频播放与分镜/旁白卡片；点击顶部「开发者视图」即可在面试演示时秒开 `V0..V3` 档位、Docker/记忆状态、源码查看和 SSE 日志。

---

## 六、测试与质量验证记录

| 检查项 | 执行命令 / 范围 | 实测结果 |
| --- | --- | --- |
| **全量非 Docker 单元测试** | `uv run pytest -m "not docker" -v`（覆盖 AST、TTS/WebVTT、记忆检索清洗、AABB 探针、VLM 解析/稳态抽帧、V0-V3 图流、并发分镜、FastAPI + SSE + `/favicon.ico` + 重启持久化） | **`54 passed, 5 deselected`** |
| **实时 Docker 沙箱集成测试** | `pytest -m docker -v`（涵盖 `--network=none` 断网隔离、只读系统拦截、超时强杀、MP4 导出与真实渲染探针，Week 3 完成验证） | **`5 passed`** |
| **Web Studio 前端 JS 校验** | `node --check` 校验 [index.html](../src/manim_harness/server/static/index.html) 内联脚本 | **退出码 `0`（26,723 字符零语法错误）** |
| **仓库卫生检查** | `git status -s` + [.gitignore](../.gitignore) | 已排除 `eval_outputs*`、`outputs/`、`*.mp4`、`*.db` 与 `.env` |

---

## 七、快速启动与演示命令手册

```bash
cd /Users/pclong/projects_dev/vibe_projects/manim-harness

# 1. 环境自检与沙箱构建
uv run manim-harness check
uv run manim-harness build-sandbox

# 2. 单条生成带免费 Edge TTS 中文旁白 + 同步字幕的成片
uv run manim-harness run --narration "用动画讲解梯度下降在 f(x) = x^2 上的收敛过程，展示切线斜率变化"

# 3. 启动面向用户的 Web Studio（右上角可切换「开发者视图」）
uv run manim-harness serve --host 127.0.0.1 --port 8000

# 4. 复现 Hard 5 题四版本消融 + 统一 VLM 离线补评
uv run manim-harness eval --variant all --difficulty hard --fresh-memory --out eval_outputs_hard
uv run manim-harness report --out eval_outputs_hard --grade-baseline
```

---

## 八、简历写法建议

> **manim-harness — 自愈合多模态教学动画生成 Agent 系统**（独立开源项目）
> - **痛点与架构**：针对大模型生成 Manim 代码“能编译通过但画面错乱、缺少可控评估”的问题，基于 **LangGraph** 设计四级自愈闭环：`10ms AST 静态预检` → `无网加固 Docker 沙箱 + 静止帧 AABB 几何探针` → `多模态 VLM 视觉审校` → `SQLite FTS5 双通道情景记忆（M+/M-）`，并集成 **Edge TTS 音画时长反向约束**、**WebVTT 字幕** 与 **FastAPI SSE 多分镜并发 Studio**。
> - **关键工程优化**：① 构建确定性漏斗，用零 Token 几何包围盒探针拦截越界/遮挡后再进 VLM；② 实现 `4fps` 灰度差分稳态抽帧消除渐变过渡期误判；③ 通过停用词过滤、相关性阈值门控与日志清洗消除跨领域记忆污染。
> - **量化收益**：建立 15 题分层评测集与统一离线视觉裁判口径，在 5 道 Hard 题上将视觉通过率从裸跑基线 `V0` 的 **40.0%（均分 6.00）** 提升至 **80.0%–100.0%（均分 7.40–7.80）**，热启动记忆复用 `Pass@1` 达 **80.0%**（命中记忆任务 **3/3 = 100%** 一次通过）。
