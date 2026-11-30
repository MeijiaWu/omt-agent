# OMT 最简工程原则

> 在满足**数据安全、数据完整性与系统正确性**等硬不变量的前提下，只做能验证收益的最小必要改动。允许模型具有不确定性，但不允许系统对不确定性的处理也是不确定的；不得以质量优化、提速或降复杂度为由破坏核心不变量。

---

## 1. 数据合规与零泄露（Local-Only & Zero-Leakage）

- **受控出口**：所有模型调用统一经 `build_ctx` 创建的受控后端；`data_policy` 默认 `local_only`，拦截非本机/内网与云端后端（`mock` 除外），确需外发必须在配置中显式声明 `data_policy: allow_external`。
- **敏感文件零入库**：游戏原文、官方语料、LLM 缓存、运行译文与密钥（`data/`、`.cache/`、`logs/`、`runs/*`、`.env*`）不仅由 `.gitignore` 排除，还由 L1 契约测试检查 `git ls-files` 防止误提交。
- **评测零泄露**：官方参考 `refs`、第四章测试集与第 0–3 章留出校准集绝不进入生成/修订提示词；不拿第四章数据调规则或做校准（反复用于决策的数据不再视为独立测试集）。

## 2. 双轨解耦（Track A 确定性规则 + Track B 语义 LLM）

- **轨道 A（确定性规则）**：用 `RULES` 区分硬不变量（`critical`：空译文、标签/占位符损坏、整句残留）、显式约束（`major`：`strict` 术语、curated 一人称、禁用口癖）与启发式/审计信号（`minor` / `mode="audit"`：非 `strict` 术语、长度比）。
- **轨道 B（LLM 语义审校）**：`review` 与 `judge` 共用错误类别定义（`JUDGE_CATS` 8 类）与极简视图（原文 + 最终态译文 + 裸译名表 + 纯语域标签），不读中间修订过程与参考译文；`review` 与 `judge` 运行状态和缓存严格隔离，终审模型尽量与译者异构。
- **越界不等于零错**：不在 `JUDGE_CATS` 内的越界输出在 `normalize()` 前直接丢弃并计入 `judge_dropped_categories`；若越界率异常偏高，视为评测异常而非零错误。

## 3. 单一真相源与统一文本形态（Single Source of Truth）

- **两态契约**：保护态（含 `⟦…⟧`）仅限 `Translator`、`Editor` 与 `validate()`；`finalize_text()` 为还原标签与确定性口癖的唯一出口，产出最终态 `FinalText` 供规则 QA、`Reviewer`、`Judge` 与落盘统一消费，最终态不得残留 `⟦…⟧`。
- **引擎与口径只写一处**：流水线内修订（`pipeline.py`）与离线精修（`fix.py`）共用 `revise.py`（`decide_accept` + 重翻兜底）；规则集中注册在 `RULES`；MQM 罚分权重只维护一份（`mqm.py:error_penalty`）。

## 4. 同口径、可复现与三级验证（Reproducible Evaluation）

- **可比性与可追溯分离**：`_eval_fingerprint` 锁死评测口径（KB、计分代码、judge 后端），`omt compare` 默认拒绝跨口径比较；`run_log.json` 记录 `git_commit` 与后端模型路径，确保每次实验可追溯；已冻结基线不可原地覆盖。
- **先看噪声再判高低**：结合场景级配对 bootstrap 与全量运行间随机噪声 `RUN_NOISE`（3×全量均值与范围），差值未超噪声不宣称版本提升。
- **三级验证**：**L1 离线确定性门禁**（`gate_l1.sh`：单测 + 架构契约 + mock 冒烟 + 留出规则 0-FP + KB 干跑，秒级/0 GPU）→ **L2 留出集真机验证**（`gate_l2.sh` 疑难行回归 + 第 0–3 章留出校准集，分钟级/绝不碰第四章）→ **L3 全量交付验收**（第四章全量 5,511 行双评委对比、必要时 3×重复与人工定性签发）。不再在第四章上做 500 行抽样决策；门禁异常默认视为未通过，不得修改门禁本身凑通过。

## 5. 最小复杂度与可机检约束（KISS, YAGNI & Enforceable Architecture）

- **核心包只留运行时代码**：`src/omt/` 只放翻译、修订、评测与门禁运行时代码；离线统计与迁移脚本一律放 `scripts/`，停用功能及时删除不留死代码。
- **不可信边界强校验、内部可信态零开销**：外部输入边界（`config/*.yaml`、`kb/**/*.yaml`、`Segment` JSONL）用 Pydantic（`extra="forbid"`）在启动期 Fail Fast，LLM 输出在解析层做结构校验；已验证的内部运行态对象（`Ctx`、`Protected`、`MQMError`、`ReviseResult`、`Stats`）用标准库 `@dataclass`。
- **约束可机检**：双轨互斥、边界校验、禁外部域名、敏感文件零跟踪、无死模块等不变量固化在 `tests/test_arch_contracts.py`，纳入 L1 自动执行。

## 6. 变更归因与缓存管理（Change & Cache Discipline）

- **按数据依赖决定重跑范围**：凡修改进入初译或修订闭环的模块（`Translator`、`Context`、`Editor`、`Reviewer`、`checks.py`、`revise.py`、参与 `decide_accept` 的计分逻辑），均可能影响译文；仅改离线报表或只读评测脚本不需重翻。多条翻译链路改动尽量小规模归因后合并跑一次全量。
- **缓存是加速而非正确性依赖**：缓存原子写入（先写 `.tmp` 再 `os.replace`）、空输出不落盘、坏 JSON 自动 `evict`；读到损坏缓存文件时自动删除重建；关闭缓存后系统仍须维持完全一致的行为契约。

## 7. 数据完整性与失败安全（Integrity & Fail-Safe）

- **不丢不重不错位**：输入与输出 Segment ID 一一对应，发布门禁（`release.py`）对重复 ID、空译文、残留 `⟦…⟧`、标记损坏、失败块一票否决。
- **失败显式化**：超时、坏 JSON、模型空回复、评测失败（`judge_failed_segments` / `judge_coverage`）必须显式记录并剔除出有效分母，绝不将失败解释为零错误或成功。
- **有界执行与候选隔离**：所有网络重试、JSON 修复、块折半、修订轮次与重翻兜底均有明确次数上限；修订先生成候选、复核通过才提交，复核失败整轮回滚，绝不污染已接受译文。
