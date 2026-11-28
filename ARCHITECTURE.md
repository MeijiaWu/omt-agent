# omt 架构说明

本文说明 `omt` 的整体流程、各模块职责、运行时设施、评测体系及代码结构。命令行用法见 [README.md](README.md)。

---

## 1. 整体流程

```mermaid
flowchart TB
    subgraph S1["① 全局阶段（单次执行）"]
        direction LR
        A1["输入语料 JSONL<br/>id / scene / speaker"] --> A2["去重 & 按场景分块<br/>≤ 40 行/块"] --> A3["TermAgent<br/>全局新词预解析"] --> A4["冻结术语表<br/>glossary_run.yaml"]
    end

    subgraph S2["② 场景并行阶段（场景间 asyncio 并行 / 场景内按块顺序）"]
        direction LR
        B1["ContextAgent<br/>场景摘要传递"] --> B2["EN TranslatorAgent"]
        B1 --> B3["JA TranslatorAgent<br/>中文直译"]
        B2 --> B4["确定性规则 QA<br/>+ Reviewer (MQM)"]
        B3 --> B4
        B4 --> B5["EditorAgent (≤2 轮)<br/>规则+Reviewer 复核"]
        B5 -->|满足采纳条件| B6["残留中文<br/>逐行重译兜底"]
        B5 -.->|不满足则回滚| B4
    end

    subgraph S3["③ 输出与评测"]
        direction LR
        C1["还原占位符 & 发布门禁<br/>translations.jsonl / release.json"] --> C2["omt eval<br/>规则 QA + 离线独立 Judge"] --> C3["omt compare<br/>按场景配对 bootstrap"]
    end

    S1 --> S2 --> S3

    classDef io fill:#eef4ff,stroke:#4a7bd0,color:#1a2b4c
    classDef agent fill:#f3f8f2,stroke:#4f8a5b,color:#1b3a24
    classDef qa fill:#fff7e6,stroke:#c78a20,color:#4a3208
    class A1,A4,C1 io
    class A3,B1,B2,B3,B5 agent
    class B4,B6,C2,C3 qa
```

控制流由 `src/omt/pipeline.py` 中的确定性编排逻辑驱动。所有 LLM 角色继承 `src/omt/agents/base.py` 的 `Agent` 基类，统一通过 `ask()` 调用模型并交换结构化 JSON。

| 角色 / 模块 | 位置 | 执行时机 | 输入 | 输出 |
|---|---|---|---|---|
| **TermAgent** | `agents/terms.py` | 全局一次（翻译前） | 候选新词及上下文、现有术语示例、设定摘要 | EN/JA 译名、`type` / `strict` / `skip` |
| **ContextAgent** | `agents/context.py` | 每块一次 | 本块原文、上一块摘要 | 场景摘要（≤120 词）、称呼信息 |
| **TranslatorAgent** | `agents/translator.py` | 每块每语言一次 | 保护态原文、本块命中术语、角色卡、L0 规则、摘要、前 3 行译文 | 逐行译文 |
| **规则 QA** | `qa/checks.py` | 翻译后及每轮修订后 | 原文、译文、KB | 确定性 MQM 错误列表 |
| **ReviewerAgent** | `agents/review.py` | 每块每语言一次（可抽样） | 原文、译文、术语表、角色卡 | MQM 错误列表（类别、严重度、片段、说明） |
| **EditorAgent** | `agents/review.py` | 单行罚分 ≥ 阈值时 | 待修原文与译文、错误列表、L0 规则、术语、角色卡、前 3 行译文 | 候选修订译文 |
| **Judge** | `evaluate.py` | `omt eval --judge` | 最终译文、原文、术语表、角色卡 | 评测用 MQM 标注 |

---

## 2. 核心模块

### 2.1 全局术语预解析（`agents/terms.py`）
- **候选收集**：提取 `<color>` 标记内容、引号短语、未登记说话人名及 KB 中缺译名的条目；配置 `terms.llm_extract: true` 时额外执行一次 LLM 批量抽取。
- **过滤与词频**：按去重前的全量语料统计词频，排除已完整收录条目、`ordinary` 普通词列表及残片；出现次数小于 `longtail_min_freq`（默认 2）的词跳过全局解析。
- **冻结输出**：候选按确定性顺序分批解析，结果以 `provisional` 状态写入知识库并导出为 `glossary_run.yaml`，供后续所有并发场景共享。

### 2.2 分层知识库与匹配（`kb/store.py`、`kb/matcher.py`）
- **分层结构**：
  - `L0_style/{en,ja}.yaml`：语言级规则（音译、标点、敬语、一人称、长度）；
  - `L1_universe/*.yaml`：通用术语、`ordinary`（普通词）、`not_terms`（含术语字样的非术语词）；
  - `L2_region/*.yaml`：地区术语与设定摘要，支持通过 `kb.exclude` 按文件名排除；
  - `L3_characters/*.yaml`：角色卡（三语名、EN 口吻、JA 一人称、禁词模式 `ja_bad_patterns`、音变映射 `ja_kana_map`）；
  - L4（运行时）：场景摘要与去重翻译记忆。
- **合并与渲染**：
  - 冲突优先级：`curated > mined > seed > provisional`，同级 `L2 > L1`；
  - 匹配器采用最长匹配，`not_terms` 参与匹配以阻断子串误命中；
  - 支持 `en_alt` / `ja_alt` 备选译法；`note` 字段进入提示词，`evidence` 字段不进入提示词。

### 2.3 占位符保护与发布门禁（`markup.py`、`qa/release.py`）
- **保护与还原**：`{NICKNAME}`、`<color>`、`{M#}{F#}`、`{RUBY_B#}`、`#1[i]%`、`\n` 在送入模型前替换为内部标记 `⟦…⟧`，模型输出后先做结构校验再还原；非允许场景下模型自行生成的原始性别标签会被标记为错误。
- **发布门禁**：每次运行输出 `release.json`（可由 `omt check` 独立复查），按语言统计「重复 ID、空译文、残留 `⟦…⟧`、标记不匹配、失败块」，任一项非 0 则 `release_ready = false`。

### 2.4 确定性规则 QA 与口癖后处理（`qa/checks.py`、`voice.py`）
- **术语检查**：核对 `strict: true` 条目及其 `alt` 译法（说话人自称跳过）。
- **中文残留检查**：EN 检查汉字残留；JA 结合简体专用字、非 cp932 汉字、纯中文高频词表、全角逗号、照抄叠词及无假名长汉字串判定，满足整句/大半句占比阈值时记为 `critical`。
- **角色口吻与前缀**：对 `status: curated` 角色卡检查日语一人称、复数自称（`我々/我ら`）及 `ja_bad_patterns`；检查原文不含、译文开头新增的 `角色名:` 前缀。
- **口癖后处理**：`voice.py` 在输出阶段对非标记文本确定性应用角色卡定义的 `ja_kana_map` 与 `ja_kana_keep`。

### 2.5 修订与复核闭环（`pipeline.py`、`agents/review.py`、`fix.py`）
- 合并规则 QA 与 Reviewer 错误，单行罚分 ≥ `edit_threshold`（默认 5）触发 Editor，最多执行 `max_edit_rounds`（默认 2）轮。
- 候选修订先经规则 QA 与 Reviewer（仅看修改行）复核，执行分层采纳：
  1. 规则硬错误减少且未引入新规则错误；
  2. 总罚分严格下降且未增加 `critical` 数量；
  3. 独立打分打平时，通过交换 A/B 顺序的两次成对比较决定，仅在两次均选候选时采纳；否则回滚旧稿。
- 修订结束后，仍存在 `accuracy/untranslated` 的行触发逐行重译兜底（使用相同采纳规则）。
- `omt fix`（`fix.py`）基于已有运行结果和 `eval_errors` 执行离线定点修订，并同步去重组副本。

---

## 3. 运行时与评测体系

### 3.1 运行时设施（`llm/base.py`、`llm/backends.py`、`pipeline.py`）
- **后端与路由**：支持 `openai_compat`、`anthropic`、`mock` 三种后端；通过配置 `roles:` 将各角色映射到指定后端，每个后端维护独立并发信号量与重试逻辑。
- **分块与容错**：场景间 `asyncio` 并发，同场景内顺序传递摘要和前 3 行译文；输出 JSON 解析失败或截断时，翻译块自动对半拆分递归重试；单块失败记录至 `run_log.json` 的 `failed_chunks`，不中断全局运行。
- **磁盘缓存**：缓存键为 `sha256(name, model, system, user, temperature[, cache_tag])`，空响应和非法 JSON 不写入缓存。缓存条目保留首次调用的 token 与耗时，日志同时输出实际消耗与等价消耗（`equiv_tokens`、`equiv_llm_seconds`）。

### 3.2 评测与比较（`evaluate.py`、`compare.py`、`qa/mqm.py`）
- **MQM 计分**：维度包含通用 MQM 类别以及 `markup`、`character_voice`，权重为 `critical=25 / major=5 / minor=1 / punctuation=0.1`；报告输出每百源字符罚分、0–100 分、术语准确率、日语一人称一致性、Judge 覆盖率及规则/Judge 分项罚分。
- **错误去重与指纹**：规则 QA 与 Judge 对同一行同类别的报错在计总分时去重（原始记录仍保留在 `eval_errors.jsonl`）。评测报告记录 `_eval_fingerprint`（KB 哈希、计分代码哈希、Judge 模型信息），`omt compare` 默认要求两边指纹一致。
- **配对检验**：`omt compare` 按整场景执行配对 bootstrap，输出差值、95% 置信区间、`P(B 更差)` 及运行间噪声标注；两份不同 Judge 评同一份译文时，额外计算行级 Cohen's κ。

---

## 4. 评测记录

### 4.1 全量基线运行规模
- 语料：5511 行（约 11.6 万中文字符）；翻译模型：本地 Qwen3.8-27B Q4_K_M（单张 RTX 4090，4 并发槽）；离线独立 Judge：Gemma 4 31B QAT（另保留同源 Qwen 对照）。
- 翻译耗时：76–100 分钟（~0.9 行/秒，并发槽利用率 ~92%），约 2.9M token（输入 2.36M / 输出 0.57M）；含双 Judge 与 `omt fix` 的完整流程约 5M token。

### 4.2 消融实验（17 场景、501 行，同源 Judge）

| 组 | 启用模块 | EN MQM | JA MQM | JA 术语 | JA 误译 | JA 口吻 | 等价 Token |
|---|---|---:|---:|---:|---:|---:|---:|
| A_single | 单次翻译 | 86.28 | -14.58 | 15.5% | 1 | 62 | 116k |
| B_reflect | A + 无 KB 评审修订 | 97.80 | 61.72 | 70.2% | 4 | 94 | 303k |
| C_kb | A + 分层知识库与 TermAgent | 98.43 | 83.01 | 95.1% | 5 | 78 | 129k |
| D_context | C + 场景摘要 | 99.48 | 94.11 | 98.0% | 30 | 53 | 137k |
| E_rules | D + 规则 QA 驱动修订 | 99.87 | 95.81 | 100% | 28 | 34 | 145k |
| F_v3 | E + LLM 评审修订（无复核） | 99.87 | 97.09 | 100% | 12 | 40 | 232k |
| G_v4 | F + 修订复核与回滚 | 99.95 | 98.33 | 100% | 11 | 29 | 252k |

---

## 5. 已知问题

1. 原始态、保护态、口癖音变态之间未做显式类型区分，各环节对文本形态的假设存在偏差。
2. 去重在分块之前执行，约 9.4% 的重复短句从所属对话块上下文中被抽离。
3. 全本地模式下，单卡显存限制导致流水线内实时调用的 Reviewer 与译者共用同一模型（离线 `omt eval` 阶段的 Judge 可切换独立模型，如 Gemma 4 31B）。
4. `ContextAgent` 输出的 `addressing` 字段未被下游使用；块间摘要传递使同一场景内保持串行依赖。
5. `src/omt/fix.py` 与 `src/omt/pipeline.py` 的修订流程目前为两套独立实现。

---

## 6. 代码结构

```
src/omt/
├── cli.py              # CLI 入口（mine / prepare / translate / eval / fix / compare / check）
├── pipeline.py         # 主编排器（去重、分块、术语阶段、场景并行、修订闭环）
├── fix.py              # 离线定点修订（omt fix）
├── data.py             # Segment 模型、差分加载、按场景分块与抽样
├── markup.py           # 占位符与标签保护、校验、还原
├── voice.py            # 角色口癖确定性后处理
├── evaluate.py         # Judge 调用、MQM 汇总、术语准确率、chrF、口径指纹
├── compare.py          # 按场景配对 bootstrap、行级一致性与运行间噪声检查
├── agents/             # base / terms / context / translator / review（Reviewer + Editor）
├── kb/                 # store（分层加载与合并）/ matcher（最长匹配）/ miner / relations
├── llm/                # base（缓存、限流、重试、等价成本）/ backends（openai_compat / anthropic / mock）
└── qa/                 # checks（确定性规则 QA）/ mqm（计分）/ release（发布门禁）
```
