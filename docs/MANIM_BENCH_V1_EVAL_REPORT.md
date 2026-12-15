# ManimBench v1 无泄漏评测与双通道记忆对比报告

> **实验日期**：2026-12-15\
> **评测项目**：`manim-harness`（Git Commit `0c4a000956`）\
> **基准集**：`benchmarks/manim_bench_v1.json`（官方 ManimBench v1 测试集，共 100 题）\
> **实验协议**：40 题记忆预热（`v1_warmup_40`）+ 60 题冻结无泄漏对照实验（`v1_heldout60_no_mem` vs `v1_heldout60_with_mem`）+ 异构离线裁判统一重判（`openai/qwen4-35b-a3b`）

---

## 1. 执行摘要（Executive Summary）

本次评测旨在严格无数据泄漏的前提下，评估 `manim-harness` 自愈闭环及其**双通道情景记忆（$M^+/M^-$）+ 批量 LLM Judge 精排**机制在未见过的 60 道官方 ManimBench v1 题目上的跨题泛化收益、质量上限与真实成本账本。

### 核心发现一览

| 维度 | 对照组 (`v1_heldout60_no_mem`) | 实验组 (`v1_heldout60_with_mem`) | 变化 / 结论 |
| --- | ---: | ---: | --- |
| **Offline Visual Pass Rate**（`qwen4-35b-a3b`） | 41/60 (**68.3%**) | 42/60 (**70.0%**) | **+1.7 pp**（Fixed 10 / Regressed 9，净 **+1 题**） |
| **Offline Wilson 95% CI** | `[55.8%, 78.7%]` | `[57.5%, 80.1%]` | 置信区间重叠，呈温和正收益 |
| **Offline Avg Visual Score (N=60 分母)** | 6.97 | 6.87（有效视频 59 题均分 **6.98**） | 扣除 1 例渲染失败 0 分后质量持平 |
| **Pipeline Pass@1（一次通过率）** | 37/60 (**61.7%**) | 44/60 (**73.3%**) | **+11.6 pp**（+12 题一次过 / -5 题退回多轮） |
| **环内 Visual Pass Rate**（`qwen3.8-flash`） | 55/60 (**91.7%**) | 57/60 (**95.0%**) | **+3.3 pp**（同时暴露 14~16 题环内过松放行） |
| **VLM 驳回总次数** | 24 次 | **14 次** | **-41.7%**（首轮视觉成型度显著提升） |
| **Zero-Overlap Rate（零重叠率）** | 91.7% | **95.0%** | **+3.3 pp**（`layout_overlap` 终态清零 `1 → 0`） |
| **Avg Attempts（平均尝试轮次）** | 1.517 | **1.417** | -0.10 轮 |
| **Render Pass Rate（渲染通过率）** | 60/60 (**100.0%**) | 59/60 (98.3%) | -1 题（`mb088` API 幻觉 + 未解耦重试耗尽） |
| **总 Token 消耗（含记忆 Judge）** | 969,397 | 1,512,433 | **+56.0%**（主因：Memory Judge 复用推理主模型 + 首轮思考变长） |

### 一句话核心结论

1. **记忆迁移的效率收益成立**：冻结 40 题沉淀的 58 条经验叠加 LLM Judge 过滤掉 **62.0%** 噪音候选后，在 60 题闭卷集上将 **Pass@1 拉升 +11.6 pp（61.7% → 73.3%）**，**VLM 驳回减少 41.7%**，`updater_motion` 与 `transform_animation` 两类动态任务 Pass@1 均飙升 **+50.0 pp**。
2. **异构离线裁判定位出了真正的质量天花板**：环内 `qwen3.8-flash` 偏宽松（给出 91.7% / 95.0%），被强裁判 `qwen4-35b-a3b` 复查出 **14 / 16 道 `inloop_pass_offline_fail`**；离线退化分差最大的 4 题均源于**“实验组首轮擦边过宽松环内评审提前交卷，而对照组被打回多修一轮反而拿高分”**。
3. **成本上升可精准治理**：`fix` 与 `vlm_review` 阶段 Token 均已下降，总 Token 增加来自 `MEMORY_JUDGE_MODEL` 默认复用了推理型主模型（占 236k tokens / 24 分钟），拆分轻量非推理 Judge 模型即可立竿见影降本。

---

## 2. 实验方案与防泄漏协议（Experimental Design）

### 2.1 数据集切分与防泄漏协议

采用官方 ManimBench v1 测试集（`benchmarks/manim_bench_v1.json`，共 100 题，含 60 easy / 35 medium / 5 hard），按固定索引严格切分为互不重叠的两部分：

```mermaid
flowchart LR
    DS["ManimBench v1<br/>(100 题)"]
    W["阶段 0: Warmup 集<br/>mb001 ~ mb040 (40 题)<br/>--fresh-memory"]
    DB[("独立记忆库<br/>data/emb_v1_40.db<br/>58 条 M+/M-<br/>FP: c719d5aa2b81")]
    H["Held-out 闭卷集<br/>mb041 ~ mb100 (60 题)<br/>34 easy / 22 medium / 4 hard"]
    C["对照组 (no_mem)<br/>--no-memory<br/>完全关闭记忆"]
    E["实验组 (with_mem)<br/>--freeze-memory<br/>--memory-judge (只读)"]
    J["离线异构统一裁判<br/>openai/qwen4-35b-a3b<br/>min_score=7, 5元组缓存"]
    CMP["逐题对齐对比报告<br/>comparison.md<br/>60/60 Matched"]

    DS --> W --> DB
    DS --> H
    H --> C --> J
    H --> E --> J
    DB -. 冻结只读 .-> E
    J --> CMP
```

- **严格零泄漏保障**：
  - 预热集（`mb001`~`mb040`）与评测集（`mb041`~`mb100`）题目完全互斥；
  - 实验组开启 `--freeze-memory`，执行前由 `RunMeta` 锁定记忆库内容指纹 `c719d5aa2b81`，全过程禁止写入新经验或修改命中计数，确保第 41 题与第 100 题面对完全一致的经验池。

### 2.2 实验变量与契约配置矩阵

三次运行的不可变元数据均由 `run_meta.json` 自动记录：

| 配置项 | 阶段 0 (`v1_warmup_40`) | 阶段 1 对照组 (`v1_heldout60_no_mem`) | 阶段 2 实验组 (`v1_heldout60_with_mem`) |
| --- | --- | --- | --- |
| **题集范围** | `offset=0, limit=40`（26E / 13M / 1H） | `offset=40, limit=60`（34E / 22M / 4H） | `offset=40, limit=60`（34E / 22M / 4H） |
| **Git SHA / Diff Hash** | `0c4a000956` / `c84c4cc487` | `0c4a000956` / `9a89113d2b` | `0c4a000956` / `9a89113d2b`（严格一致） |
| **代码生成主模型** | `deepseek/deepseek-flash` | `openai/deepseek-v4.1-flash-1214`（百炼） | `openai/deepseek-v4.1-flash-1214`（百炼） |
| **环内 VLM 审查** | `openai/qwen3.8-flash` (`min_score=7`) | `openai/qwen3.8-flash` (`min_score=7`) | `openai/qwen3.8-flash` (`min_score=7`) |
| **离线异构裁判** | 未单独离线重判 | `openai/qwen4-35b-a3b` (`min_score=7`) | `openai/qwen4-35b-a3b` (`min_score=7`) |
| **AST 预检 / 几何探针** | 开启 / 开启 | 开启 / 开启 | 开启 / 开启 |
| **重试预算配置** | `max_retries=3`（单一全局上限） | `max_retries=3`（单一全局上限） | `max_retries=3`（单一全局上限） |
| **情景记忆策略** | `--fresh-memory`（在线读写） | `--no-memory`（完全关闭） | `--freeze-memory`（冻结只读 `emb_v1_40.db`） |
| **Embedding 模型** | `openai/text-embedding-v3` | N/A | `openai/text-embedding-v3` |
| **Memory Judge 精排** | 关闭 | 关闭 | **开启**（默认复用 `openai/deepseek-v4.1-flash-1214`） |
| **沙箱限制** | Docker `ql`, 60s, 2C/2G, `--network=none` | 同左 | 同左 |

> **口径透明说明**：阶段 0 预热运行于 DeepSeek 官方接口 `deepseek/deepseek-flash`，之后为了保障稳定性与吞吐，将阶段 1 与阶段 2 的生成供应商统一切换为阿里云百炼 `openai/deepseek-v4.1-flash-1214`。因此，**Held-out 60 题的 A/B 对照组与实验组在代码、模型、裁判、沙箱上 100% 同构可控**，同时还额外验证了记忆库在跨模型版本间的可迁移性。

---

## 3. 评价指标体系（Evaluation Metrics）

本报告采用四层分层指标体系，所有通过率与均分均严格采用**全量锁死分母（$N=60$）**——任何渲染失败、超时或未产出视频的任务均计 0 分/不通过，杜绝“仅统计渲染成功子集”导致的幸存者偏差：

1. **第一层：北极星视觉质量指标**
   - **Offline Visual Pass Rate & Wilson 95% CI**：由异构离线模型 `openai/qwen4-35b-a3b` 对每题最终视频的静止关键帧统一打分（$\ge 7/10$ 判为通过），并给出小样本更稳健的 Wilson 95% 置信区间。
   - **Avg Visual Score ($N$ 分母)**：60 题离线视觉得分总和除以 60（无视频计 0）。
   - **Fixed vs Regressed**：按 `task_id` 与题目内容哈希严格对齐后的净修复数。
2. **第二层：记忆迁移与收敛效率指标**
   - **Pipeline Pass@1**：首次生成即一次性通过 AST 预检、Docker 渲染、AABB 几何探针与环内 VLM 审查的比例。
   - **Avg Attempts**：单题平均生成/修复尝试轮次（上限 3）。
   - **VLM Rejections**：全集被环内视觉审查驳回的总次数。
   - **Zero-Overlap Rate**：最终渲染结果通过确定性 AABB 几何无越界/无遮挡探针的比例。
3. **第三层：自愈漏斗与诊断标志指标**
   - **Recovered Stages**：各阶段（`precheck` / `render` / `layout_probe` / `vlm_review`）失败后被闭环成功拉回的题数。
   - **Diagnostic Flags**：自动诊断标示，包括 `inloop_pass_offline_fail`（环内过但离线挂）、`repeated_same_error`（连续同类错误）、`fix_regressed_vlm`（修复后视觉分倒退）。
4. **第四层：工程成本与时延账本**
   - 分阶段 Token 消耗（`memory_retrieve` / `generate` / `fix` / `vlm_review` / `distill_memory`）与耗时（ms），以及确定性模块（`precheck` / `layout_probe`）的零 Token 拦截效率。

---

## 4. 实验结果全景统计分析（Statistical Analysis）

### 4.1 阶段 0：前 40 题预热与记忆库沉淀（`v1_warmup_40`）

- **执行表现**：
  - Render Pass：**40/40 (100.0%)**；Pipeline / 环内 Visual Pass：**39/40 (97.5%)**，Wilson 95% CI `[87.1%, 99.6%]`，均分 **8.82**；
  - Pipeline Pass@1：**27/40 (67.5%)**，Avg Attempts：**1.45**，Zero-Overlap：**97.5%**；
  - 四层自愈漏斗全面生效：`vlm_review` 拉回 7 题、`render` 拉回 4 题、`layout_probe` 拉回 3 题、`precheck` 拉回 2 题；
  - 唯一失败题为 `mb025_matrix_examples`（medium，3/3 次均被 VLM 驳回）；总消耗 Token `1,039,394`（Prompt `160,653` / Completion `878,741`），仅 1 次网络传输重试。
- **沉淀记忆库（`data/emb_v1_40.db` + `data/emb_v1_40.faiss`）统计**：

| 通道 | 沉淀条数 | Embedding 覆盖率 | 预热期累计命中 | 命中后成功 / 失败 | 平均分 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **$M^+$（正向工程模式）** | 38 | 38/38 (100%) | 77 | 75 / 2 | 8.95 |
| **$M^-$（失败避坑教训）** | 20 | 20/20 (100%) | 105 | 102 / 3 | 8.00 |
| **合计** | **58** | **58/58 (100%)** | **182** | **177 / 5** | — |

- **$M^-$ 错误类型分布**：`VLM_VISUAL` 8 条、`RENDER_ERROR` 4 条、`PRECHECK` 4 条、`LAYOUT_OOB` 4 条，覆盖全链路四类典型故障。
- **高频沉淀规则抽样**：大字号文本居中与防超框（命中 20 次，20/20 成功）、整体 `FadeOut` 与子对象倒序擦除差异（16 次，16/16 成功）、相关图形归入 `VGroup` 显式控间距（14 次，14/14 成功）、圆半径不贴近画面边缘（7 次，7/7 成功）。

---

### 4.2 阶段 1 & 2：Held-out 60 题全景指标对比

| 指标项 | 对照组 (`no_mem`) | 实验组 (`with_mem`) | 差值 ($\Delta$) |
| --- | ---: | ---: | ---: |
| **Offline Visual Pass (`qwen4-35b-a3b`)** | **41/60 (68.3%)** | **42/60 (70.0%)** | **+1.7 pp (+1 题)** |
| **Offline Wilson 95% CI** | `[55.8%, 78.7%]` | `[57.5%, 80.1%]` | 整体右移 |
| **Offline Avg Score (N=60 分母)** | **6.97** | **6.87** | -0.10（有效 59 题均分 **6.98**） |
| **In-Loop Pipeline Overall Pass** | 55/60 (91.7%) | **57/60 (95.0%)** | **+3.3 pp (+2 题)** |
| **In-Loop Avg Score (有效视频)** | 8.53 (n=60) | **8.66** (n=59) | +0.13 |
| **Pipeline Pass@1** | 37/60 (61.7%) | **44/60 (73.3%)** | **+11.6 pp (+7 题)** |
| **Render Pass Rate** | **60/60 (100.0%)** | 59/60 (98.3%) | -1.7 pp (-1 题) |
| **Zero-Overlap Rate** | 91.7% | **95.0%** | **+3.3 pp** |
| **Avg Attempts** | 1.517 | **1.417** | **-0.100** |
| **Precheck Catches** | 1 | 1 | 0 |
| **Layout Probe Catches** | 4 | 5 | +1（4 题成功拉回） |
| **VLM Rejections（总驳回次数）** | 24 | **14** | **-10 次 (-41.7%)** |
| **Diagnostic: `inloop_pass_offline_fail`** | 14 | 16 | +2（见第 5 节根因） |
| **Diagnostic: `repeated_same_error`** | 7 | **5** | **-2** |
| **Diagnostic: `fix_regressed_vlm`** | 3 | **2** | **-1** |
| **Transport Retries（网关网络重试）** | 0 | 4 | +4（百炼偶发波动自动恢复） |

**环内终态失败归因变化**（来自 `comparison.md`）：
- `layout_overlap`：`1 → 0`（清零）
- `vlm_reject`：`4 → 2`（减半）
- `manim_runtime`：`0 → 1`（`mb088_arrow_tips_showcase`）

---

### 4.3 难度分层与 9 大任务类别细粒度分析

#### 按难度分层（Offline `qwen4-35b-a3b` 口径）

| 难度 | 题数 | `no_mem` 环内通过 | `with_mem` 环内通过 | `no_mem` 离线通过（均分） | `with_mem` 离线通过（均分） | 离线通过率变化 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **easy** | 34 | 33 (97.1%) | 33 (97.1%) | 25/34 (73.5%, 7.06) | **27/34 (79.4%, 7.12)** | **+5.9 pp** |
| **medium** | 22 | 19 (86.4%) | **20 (90.9%)** | **13/22 (59.1%, 6.82)** | 12/22 (54.5%, 6.41*) | -4.5 pp |
| **hard** | 4 | 3 (75.0%) | **4 (100.0%)** | 3/4 (75.0%, 7.00) | 3/4 (75.0%, **7.25**) | 持平（均分 +0.25） |

> \* 注：`medium` 组实验组离线均分 `6.41` 受 `mb088` 渲染失败计 0 分拖累；剔除 `mb088` 后其余 21 题均分为 `6.71`。

#### 按任务类别分层（9 大类）

| 任务类别 (`category`) | 题数 | `no_mem` Pass@1 | `with_mem` Pass@1 | `no_mem` 离线通过 | `with_mem` 离线通过 | 核心观察 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `updater_motion` | 6 | 1 (16.7%) | **4 (66.7%)** | **4 (66.7%)** | 3 (50.0%) | Pass@1 **+50.0 pp**；但 `mb056` 早停导致离线失分 |
| `transform_animation` | 4 | 2 (50.0%) | **4 (100.0%)** | 3 (75.0%) | 3 (75.0%) | Pass@1 **+50.0 pp**，4/4 全部一次过 |
| `geometry` | 13 | 9 (69.2%) | **11 (84.6%)** | 11 (84.6%) | 11 (84.6%) | Pass@1 **+15.4 pp**，离线稳定 84.6% |
| `animation` | 2 | 1 (50.0%) | 1 (50.0%) | 1 (50.0%) | **2 (100.0%)** | 离线全过（`mb064` 6→9 修复） |
| `text_tex` | 15 | 11 (73.3%) | 11 (73.3%) | 11 (73.3%) | **12 (80.0%)** | 离线 **+6.7 pp**（`mb043` 4→7） |
| `plotting_axes` | 10 | 6 (60.0%) | 6 (60.0%) | 7 (70.0%) | 7 (70.0%) | 持平（`mb070` Fixed vs `mb041`/`mb074` Regressed） |
| `tables_matrices` | 2 | **2 (100%)** | 1 (50.0%) | 1 (50.0%) | 1 (50.0%) | `mb097` 6→9 修复，但 `mb095` 7→6 略降 |
| `graph_network` | 6 | 5 (83.3%) | 5 (83.3%) | 3 (50.0%) | 3 (50.0%) | **系统性短板**：环内 6/6，离线仅 3/6 |
| `camera_zoom` | 2 | 0 (0.0%) | 1 (50.0%) | **0 (0.0%)** | **0 (0.0%)** | **绝对盲区**：两组 0/2 全败 |

---

### 4.4 尝试次数分布与离线评分分布

#### 尝试轮次分布（`attempts`）

| 尝试轮次 | 对照组 (`no_mem`) | 实验组 (`with_mem`) | 变化 |
| --- | ---: | ---: | --- |
| **1 轮（Pass@1）** | 37 题 (61.7%) | **44 题 (73.3%)** | **+7 题** |
| **2 轮** | 15 题 (25.0%) | **7 题 (11.7%)** | **-8 题** |
| **3 轮（触及上限）** | 8 题 (13.3%) | 9 题 (15.0%) | +1 题 |

可见记忆注入主要将大量原本需要 **2 轮** 才能修通的题目直接压缩为 **1 轮通过**（2 轮题量腰斩 `15 → 7`）。

#### 离线异构裁判评分分布（`qwen4-35b-a3b`，满分 10 分，及格线 7 分）

| 分数段 | 0 分 (无视频) | 4 分 | 5 分 | 6 分 | **7 分 (及格)** | **8 分** | **9 分** | **10 分** | 合计及格 ($\ge 7$) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `no_mem` | 0 | 3 | 10 | 6 | 17 | 15 | 9 | 0 | **41 (68.3%)** |
| `with_mem` | 1 | 3 | 9 | 5 | **19** | **16** | 6 | **1** | **42 (70.0%)** |

- 实验组首次产出 **10/10 满分视频**，且 7~8 分主流通过区间从 32 题增至 **35 题**；
- 但 9 分高分题从 9 题降至 6 题（部分原本在对照组经第 2 轮精修冲到 9 分的题，在实验组第 1 轮擦边过审提前交卷）。

---

### 4.5 记忆检索与批量 LLM Judge 精排统计

实验组（`v1_heldout60_with_mem`）在冻结 58 条记忆库上的检索与精排运行数据如下：

- **Judge 执行健康度**：60 题中 **58 题 `applied`（96.7%）**，仅 **2 题 `fallback`（3.3%）**（如 `mb078` 超时/解析降级回确定性阈值，零崩溃）。
- **600 条粗排候选（每题 Top-5 $M^+$ + Top-5 $M^-$）的精排漏斗**：
  - **`drop`（丢弃）**：**372 条（62.0%）**——有效截断仅学科名词相似、实现机制无关的噪音记忆；
  - **`use_rule_only`（仅注入抽象规则）**：**221 条（36.8%）**——为主力注入形式；
  - **`use_with_code`（附带参考代码片段）**：**7 条（1.2%）**——极严格把关，防止低相关性代码照抄污染。
- **命中覆盖率**：59/60 题命中至少 1 条精排记忆（累计有效注入 193 次，平均每题注入 **3.22 条**）。

---

### 4.6 分阶段耗时与 Token 成本账本

| 阶段 (`stage`) | `no_mem` 耗时 (s) | `with_mem` 耗时 (s) | 耗时变化 | `no_mem` Tokens | `with_mem` Tokens | Token 变化 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `memory_retrieve` | 0.0 | **1,437.4** | +1,437.4 s | 0 | **235,908** | +235,908 |
| `generate` | 2,993.4 | **5,435.8** | +2,442.4 s | 400,193 | **772,929** | +372,736 |
| `precheck`（AST） | 0.48 | 0.62 | +0.14 s | **0** | **0** | 0 |
| `render`（含容器探针） | 165.2 | 174.3 | +9.0 s | **0** | **0** | 0 |
| `layout_probe`（主机解析） | 0.04 | 0.07 | +0.03 s | **0** | **0** | 0 |
| `vlm_review` | 1,405.5 | **1,292.1** | **-113.3 s (-8.1%)** | 252,101 | **230,080** | **-22,021 (-8.7%)** |
| `fix` | 2,258.7 | **1,328.5** | **-930.3 s (-41.2%)** | 317,103 | **273,516** | **-43,587 (-13.7%)** |
| `distill_memory` | 0.0 | 0.0 | 0 | 0 | 0 | 0 |
| **合计** | **6,823.4 s** | **9,668.8 s** | **+41.7%** | **969,397** | **1,512,433** | **+56.0%** |

**成本账本关键结论**：
1. **确定性前置漏斗近乎零成本**：60 题累计 `precheck` 仅 `0.62 秒`、`layout_probe` 主机分析仅 `0.07 秒`，**0 Token**。
2. **记忆确实砍掉了 41.2% 的修复时间**：`fix` 耗时从 `2,258.7s` 暴降到 `1,328.5s`，`vlm_review` 耗时和 Token 也同步下降。
3. **成本膨胀的两个精确病灶**：
   - `memory_retrieve` 花了 `1,437.4s`（约 24 分钟）和 `235,908 tokens`——因为未单独配置 `MEMORY_JUDGE_MODEL`，系统默认复用了带较长思维链输出的主模型 `deepseek-v4.1-flash-1214` 来做简单 JSON 二分类；
   - `generate` 阶段从 `400k` 涨至 `773k` tokens——注入多条记忆规则后，推理型主模型在首轮生成时显著拉长了内部思考过程（Prompt 从 185k 增至 326k，Completion 从 784k 增至 1,186k）。

---

## 5. 深度结论分析（Deep-Dive Conclusions）

1. **双通道记忆对“首次成型效率”的跨题泛化价值已实证成立**\
   在完全未见过的新题上，冻结记忆将 Pass@1 提升 **+11.6 pp**、2 轮返工题数减半、VLM 驳回减少 **41.7%**、`fix` 总耗时降低 **41.2%**，且动态类题目（`updater_motion` / `transform_animation`）收益尤为突出。
2. **“环内轻裁判 vs 离线强裁判”的解耦设计证明极具含金量**\
   若只看环内 `qwen3.8-flash` 报告，会误判系统已达 95% 接近满分；经异构强裁判 `qwen4-35b-a3b` 复核，才暴露出 **14~16 题环内过松放行**的真实差距（真实视觉可用率 ~70%）。这一现象直接解释了为何实验组 Pass@1 大涨 +11.6 pp，而离线最终通过率仅温和上升 +1.7 pp（早停红利被偏松环内裁判抵消）。
3. **质量-成本权衡（Quality-Cost Trade-off）完全可优化，并非架构硬伤**\
   记忆检索本身并不昂贵（向量 + BM25 仅毫秒级），本次多出的 24 分钟和 236k tokens 纯属“用重型推理模型干轻量精排的活”。同时将每题注入规则上限从 5 条收紧到 2~3 条精炼规则，既可抑制 `generate` 阶段思考膨胀，又能减少过度装饰副作用。
4. **工程容错与安全兜底机制在真实长跑中经受了考验**\
   - **最佳视频回滚（`rollback_best`）立功**：`mb055_moving_square_with_updaters` 在实验组中虽耗尽 3/3 次环内重试，但回滚保住了历史较优成片，离线强裁判仍给到 **7/10 passed**；
   - **AST 安全防线立功**：`mb088` Attempt 2 中模型尝试使用 `__import__(...)` 动态规避导入错误，被 AST `[FORBIDDEN_CALL]` 在 10ms 内精准拦截，未进入容器执行；
   - **Judge 降级立功**：2 例 Judge 超时/异常均平滑 `fallback` 至确定性门控，无中断。

---

## 6. Bad Case 深度解剖与典范案例

### 6.1 六大系统性 Bad Case 分类

#### Bad Case 1：环内宽松裁判引发的“早停退化”（Early-Pass Regression）
- **典型案例**：
  - `mb041_plot_example`（medium / `plotting_axes`）：`no_mem` 2 轮 → 离线 **9/10**；`with_mem` 1 轮（环内给 8 分直接放行）→ 离线 **5/10**（锯齿折线不够明显、刻度 `4` 渲染成斑点、轴标签与箭头碰撞）。
  - `mb056_toy_example`（easy / `updater_motion`）：`no_mem` 2 轮 → 离线 **8/10**；`with_mem` 1 轮（环内 8 分放行）→ 离线 **4/10**（未展示初始橙色正方形、红点紧贴圆边无间距）。
  - `mb085_example_boxes`（easy / `geometry`）：`no_mem` 2 轮 → 离线 **9/10**；`with_mem` 1 轮（环内 7 分擦边放行）→ 离线 **5/10**（首帧只画 5 个方块且底中方块歪斜 30°、多出无关黄点）。
- **根因**：9 道离线退化题中，分差最大的 4 题全部属于“实验组 Attempt 1 刚好擦边过 `qwen3.8-flash`（7~8 分）提前结束，错过第 2 轮精修”。
- **对策**：将环内 VLM 门槛提升至 `VLM_MIN_SCORE=8`，或将环内 VLM 升级为更严格的视觉模型。

#### Bad Case 2：正向记忆规则诱导“画蛇添足 / 过度装饰”（Over-Decoration）
- **典型案例**：
  - `mb059_square_example`（easy / `geometry`）：`no_mem` 离线 **8/10** → `with_mem` 离线 **5/10**。追溯注入记忆发现，系统注入了 **Memory #1**（`"Place related shapes into a single VGroup with explicit horizontal spacing, optionally enclosing..."`），导致模型给简单的“三方块竖直堆叠”强行套上了一个低对比度圆角矩形外框，且小方块带 8° 倾斜，被离线裁判扣分。
  - `mb058_hello_world`（easy / `text_tex`）：`no_mem` 离线 **7/10** → `with_mem` 离线 **5/10**。模型在极简的居中 `'Hello world'` 旁额外加了未要求的金色横线和矩形外框。
- **根因**：$M^+$ 蒸馏模板鼓励总结视觉润色技巧，但未约束“严格忠于 Prompt 最小需求，禁止添加未请求的装饰容器/边框”。
- **对策**：在 `WRITER_SYSTEM_PROMPT` 与 `distill.py` 中明确加入**反过度装饰约束**（Minimalism / Prompt Fidelity）。

#### Bad Case 3：静止关键帧采样撞上未收敛/过渡帧（Premature Build-State Sampling）
- **典型案例**：`mb056_toy_example`（首帧跳过橙色方块、末帧未采到淡出）、`mb048_spectral_layout`（首帧近乎空白、次帧只有边无节点）、`mb078_graph_auto_position`（首帧空白且标题重影，次帧仅完成 5/8 个子图）、`mb085_example_boxes`（首帧仅 5/6 方块）。
- **根因**：`vlm_reviewer.py` 的 4fps 低运动采样在缓慢 `FadeIn`/`Write` 区间或短暂停顿时，容易把“半完成构建帧”当成静止帧送审；同时生成代码在关键状态切换前后缺少显式 `self.wait(0.8)` 驻留。
- **对策**：在代码生成 Prompt 中要求**关键阶段结束必须显式 `self.wait(0.8)`**，并优化采样器跳过纯黑/首 10% 未成型帧，强制覆盖首稳态与终态帧。

#### Bad Case 4：`camera_zoom` 相机缩放与放大镜类系统性盲区（0/2 双败）
- **典型案例**：
  - `mb062_changing_zoom_scale`（medium）：两组均 3 轮失败，离线均为 **4/10**。模型未调用真实的 `MovingCameraScene` 缩放，而是只缩放网格未放大绿点，导致视觉上不像 4× 放大镜，且相机未真正跟随绿点移动。
  - `mb066_moving_zoomed_scene_around`（medium）：两组离线均为 **5/10**。`no_mem` 紫色框与红色放大框直接碰撞重叠；`with_mem` 虽避免了碰撞，但放大框与原框缺少视觉连线、折回时框内绿点被裁切且偏置在左上角 1/3 区域。
- **根因**：Manim 的 `MovingCameraScene` 与 `ZoomedScene` 属于特殊场景基类，前 40 题 Warmup 中几乎没有对应范式沉淀，且 2D AABB 探针对相机坐标变换后的缩放视图约束力弱。
- **对策**：为 `MovingCameraScene` / `ZoomedScene` 补充高质量种子 $M^+$ 范式，并在 Prompt 中明确放大镜连线、画面居中与真实 `camera.frame` 联动写法。

#### Bad Case 5：图网络布局退化与 480p 细微几何区分度不足
- **典型案例**：
  - `mb048_spectral_layout`（`graph_network`，5 vs 4）：未真正按拉普拉斯特征向量（Fiedler 向量）计算节点坐标，节点排成不规则团块且整体偏左。
  - `mb078_graph_auto_position`（`graph_network`，5 vs 5）：8 种图布局同屏展示时，`spectral` 节点重合退化、`random` 边严重交叉、480p 下标签与边互相遮挡。
  - `mb099_graph_manual_position`（`graph_network`，7 vs 5）：手动坐标导致节点 4-1-2 共线，四边形退化成三角形。
  - `mb096_line_joint_variants`（`text_tex`，4 vs 6）：展示 `miter / bevel / round` 三种线接头样式时，线宽过细、夹角过钝（~60°），480p 下三种顶点肉眼完全无法区分。
- **根因**：对于“算法几何计算”（如谱布局归一化、防共线校验）与“低分辨率视觉放大夸张”（如接头样式需 24~30px 粗线 + 锐角 + 局部放大），模型默认参数偏小、偏保守。

#### Bad Case 6：Manim CE 0.22.1 API 幻觉 + 未解耦重试预算耗尽
- **典型案例**：`mb088_arrow_tips_showcase`（medium / `text_tex`，实验组唯一渲染失败，离线 **0/10**）：
  - **Attempt 1**：生成了不存在的类名 `ArrowStealthTip` → 容器运行 `NameError: name 'ArrowStealthTip' is not defined`；
  - **Attempt 2**：模型试图用 `__import__(...)` 动态探查 → 被 AST 预检 `[FORBIDDEN_CALL]` 在 10ms 内拦截，但因未开启 L2 解耦阶段预算，**直接吃掉了 `1/3` 次全局尝试名额**；
  - **Attempt 3**：改写后向 `Mobject` 传入无效关键字参数 `tip_width` → `TypeError: Mobject.__init__() got an unexpected keyword argument 'tip_width'`，触达 `3/3` 上限直接失败。
- **根因**：双重问题叠加——① AST 预检未对 `from manim import *` 作用域下的未知 `CamelCase` 类名对照 `manim_symbols.json`（586 个符号）给出静态拦截/提醒；② 评测沿用了旧的单一 `max_retries=3`，让廉价的 10ms AST 拦截抢占了昂贵的渲染修复名额。

---

### 6.2 正向修复与兜底典范（Win Cases）

| 案例 ID | 难度 / 类别 | `no_mem` 离线分 | `with_mem` 离线分 | 改善机理 |
| --- | --- | ---: | ---: | --- |
| `mb043_disable_ligature` | easy / `text_tex` | 4/10（3轮失败） | **7/10（2轮过）** | 注入字体与布局规则，解决了连字/分字无视觉区分与残影问题 |
| `mb064_points_as_corners_example` | easy / `animation` | 6/10 | **9/10** | 修复了正方形被拉成细长矩形及缩放后中心偏移问题 |
| `mb070_get_x_axis_label_example` | easy / `plotting_axes` | 5/10 | **8/10（1轮过）** | 补全了缺失的 `x=8`、`y=5` 刻度标签，消除了未写完的残缺字符 |
| `mb097_mobject_matrix_example` | easy / `tables_matrices` | 6/10 | **9/10** | 修正了 `large π` 反而比小圆/小方块更小的视觉层级倒置 |
| `mb055_moving_square_with_updaters` | easy / `updater_motion` | 7/10 | **7/10（兜底过）** | 虽耗尽 3/3 环内重试，但 `rollback_best` 成功保住历史最优成片并通过强裁判 |

---

## 7. 可落地优化路线图（Actionable Roadmap）

基于本次 100 题实验暴露的精确瓶颈，建议按以下优先级推进下一轮迭代：

### P0（收益最高、改动最小，立即落地）
1. **拆分轻量非推理 `MEMORY_JUDGE_MODEL`**：在 `.env` 中为记忆精排单独指定快速非推理小模型（如 `openai/qwen-turbo` / `openai/qwen3.8-flash`），预计可直接砍掉 `memory_retrieve` 阶段 **80%+ 的延迟（24 分钟 → <3 分钟）与 Token（236k → <40k）**，让实验组总 Token 反超对照组变得更省钱。
2. **拧紧环内 VLM 审查门槛**：将 `VLM_MIN_SCORE` 从 `7` 调整为 `8`（或在环内引入更严格的评审模型/Checklist），堵住 14~16 例 `inloop_pass_offline_fail` 早停漏洞，预计可将离线 Visual Pass Rate 从 **70.0% 推向 80%+**。
3. **默认启用 L2 阶段解耦重试预算**：在 `.env` 开启 `MAX_RETRIES=6`、`PRECHECK_MAX_RETRIES=2`、`RENDER_MAX_RETRIES=3`、`LAYOUT_MAX_RETRIES=2`、`VLM_MAX_RETRIES=2`，杜绝类似 `mb088` 中 10ms AST 拦截吃掉渲染修复名额的问题。

### P1（中短期质量跃升）
4. **抑制 $M^+$ 过度装饰 & 控制注入密度**：在 `distill.py` 与 `prompts.py` 加入“严禁添加 Prompt 未要求的装饰边框/容器/额外点线”原则，并将精排后单题注入规则上限收敛至 2~3 条高价值规则（同步降低 `generate` 阶段思考膨胀）。
5. **增强 AST 预检的 CE 符号表校验**：利用已有的 `src/manim_harness/precheck/manim_symbols.json`（586 个 Manim CE 0.22.1 符号），对类似 `ArrowStealthTip` 的未定义 Manim 类名在 10ms 预检阶段即给出精准修正提示，避免进容器报错。
6. **改进关键帧采样与状态驻留**：在生成 Prompt 中要求起始态与终态显式 `self.wait(0.8)`；在 `vlm_reviewer.py` 中过滤纯黑/极早期构建帧，避免“半画完帧”引发误判。

### P2（长尾难题攻关）
7. **补齐薄弱类别种子范式**：针对 `camera_zoom`（0/2）和 `graph_network`（3/6）补充少量经过验证的 Manim CE 0.22.1 标杆范式（`MovingCameraScene` / `ZoomedScene` 放大镜连线、谱布局坐标归一化与 480p 线宽/字号下限）。

---

## 8. 附录：可复现命令与产物索引

### 8.1 完整复现命令

```bash
# 阶段 0：前 40 题预热独立记忆库
uv run manim-harness eval \
  --benchmark benchmarks/manim_bench_v1.json \
  --offset 0 --limit 40 \
  --fresh-memory \
  --memory-db data/emb_v1_40.db \
  --run-name v1_warmup_40

# 阶段 1（对照组）：后 60 题关闭记忆
uv run manim-harness eval \
  --benchmark benchmarks/manim_bench_v1.json \
  --offset 40 --limit 60 \
  --no-memory \
  --run-name v1_heldout60_no_mem

# 阶段 2（实验组）：后 60 题加载冻结记忆 + 批量 LLM Judge 精排
uv run manim-harness eval \
  --benchmark benchmarks/manim_bench_v1.json \
  --offset 40 --limit 60 \
  --memory-db data/emb_v1_40.db \
  --freeze-memory \
  --memory-judge \
  --run-name v1_heldout60_with_mem

# 阶段 3：异构离线裁判统一重判 + 逐题对齐对比
uv run manim-harness report eval_outputs/v1_heldout60_no_mem --grade --judge-model openai/qwen4-35b-a3b
uv run manim-harness report eval_outputs/v1_heldout60_with_mem --grade --judge-model openai/qwen4-35b-a3b
uv run manim-harness report --compare eval_outputs/v1_heldout60_no_mem eval_outputs/v1_heldout60_with_mem
```

### 8.2 核心产物索引

- 阶段 0 预热报告：`eval_outputs/v1_warmup_40/report.md`、`eval_outputs/v1_warmup_40/summary.json`、`eval_outputs/v1_warmup_40/run_meta.json`
- 独立记忆库产物：`data/emb_v1_40.db`、`data/emb_v1_40.faiss`（58 条 $M^+/M^-$，指纹 `c719d5aa2b81`）
- 对照组完整产物：`eval_outputs/v1_heldout60_no_mem/report.md`、`summary.json`、`judge.json`、`run_meta.json`
- 实验组完整产物：`eval_outputs/v1_heldout60_with_mem/report.md`、`summary.json`、`judge.json`、`run_meta.json`
- 离线异构对齐对比：`eval_outputs/v1_heldout60_with_mem/comparison.md`
