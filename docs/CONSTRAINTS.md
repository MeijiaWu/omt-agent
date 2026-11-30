# OMT 全量约束与规则清单（Constraints & Rules Registry）

> 本文档按执行阶段系统梳理 `omt` 当前全部约束、规则、门禁与契约，并在文末列出审计发现的**重复定义与口径不一致项**。

---

## 1. 轨道 A：确定性质量规则（`src/omt/qa/checks.py`）

全部 17 条规则集中注册在 `RULES`：

| `rule_id` | MQM 类别 | 严重度 | 语言 | 默认模式 | 判定逻辑与阈值 |
|---|---|---|---|---|---|
| `omission.empty` | `accuracy/omission` | `critical` | EN, JA | `enforce` | 译文去空白后为空 |
| `markup.mismatch` | `markup` | `critical` | EN, JA | `enforce` | 占位符/成对标签/性别分支/（最终态检查含 JA 注音）与原文不一致，或保护态残留原始游戏标签 |
| `term.strict_missing` | `terminology/wrong_term` | `major` | EN, JA | `enforce` | `strict=True` 术语未按表翻译（`en_alt`/`ja_alt` 均算合法；说话人自称名例外，但 JA 原样留中文名仍判错） |
| `term.soft_missing` | `terminology/wrong_term` | `minor` | EN, JA | **`audit`** | `strict=False` 概念术语偏离建议译法（只记警告，不扣分不触发修订） |
| `addition.speaker_prefix` | `accuracy/addition` | `major` | EN, JA | `enforce` | 原文无说话人前缀，译文开头多出 KB 已知角色名 + 冒号 |
| `en.han_leftover` | `accuracy/untranslated` | `major` | EN | `enforce` | 英文译文残留任意汉字（`[\u4e00-\u9fff]`） |
| `en.fullwidth_punct` | `fluency/punctuation` | `minor` | EN | `enforce` | 英文译文出现全角中文标点（`，。！？：；「」『』【】（）`） |
| `en.length_ratio` | `style/length` | `minor` | EN | **`audit`** | 原文 `>6` 字且英文长度/中文长度 `> 4.5`（启发式只提醒不计分） |
| `ja.verbatim_copy` | `accuracy/untranslated` | `critical` | JA | `enforce` | 日文与中文完全相同，且含简体专用字或汉字数 `>= 6` |
| `ja.zh_leftover_crit` | `accuracy/untranslated` | `critical` | JA | `enforce` | 命中简体字/非 cp932 汉字/`_ZH_WORDS`/全角逗号/三连叠字，且残留汉字 `>= 4` 且占正文 `>= 50%` |
| `ja.zh_leftover` | `accuracy/untranslated` | `major` | JA | `enforce` | 命中上述中文残留条件但未达 `critical` 占比阈值 |
| `ja.no_kana_crit` | `accuracy/untranslated` | `critical` | JA | `enforce` | 无假名且最长连续汉字 `>= 8` 且含 `>= 4` 种不同汉字 |
| `ja.first_person` | `character_voice` | `major` | JA | `enforce` | `status="curated"` 角色卡限定了日语一人称，译文出现表外一人称（且原文未出现） |
| `ja.plural_first_person` | `character_voice` | `major` | JA | `enforce` | 非 `私/わたくし/ワタシ` 角色误用 `我々` / `我ら` |
| `ja.bad_pattern` | `character_voice` | `major` | JA | `enforce` | 命中角色卡 `ja_bad_patterns` 禁用口癖正则 |
| `ja.punct` | `locale_convention` | `minor` | JA | `enforce` | 日文出现英文省略号 `...` 或弯引号 `“` |
| `ja.length_ratio` | `style/length` | `minor` | JA | **`audit`** | 原文 `>6` 字且日文长度/中文长度 `> 1.9`（启发式只提醒不计分） |

---

## 2. 发布门禁硬不变量（`src/omt/qa/release.py`）

每种语言独立判定，任一项非 0 则 `release_ready = False`（一票否决，仅代表工程完整性）：

1. **`duplicate_ids`**：输入/输出存在重复 Segment ID；
2. **`empty`**：存在空译文；
3. **`leftover_tokens`**：最终态译文残留内部保护标记 `⟦…⟧`；
4. **`markup_mismatch`**：原子占位符、成对标签、性别分支（非放行场景）、注音（JA）与原文签名不一致；
5. **`failed_chunks`**：`run_log.json` 记录了翻译失败块。

---

## 3. 文本两态与口癖保护契约（`src/omt/markup.py`、`src/omt/voice.py`）

1. **保护态（`ProtectedText`）隔离**：仅 `TranslatorAgent`、`EditorAgent` 和 `validate()` 接触 `⟦P…⟧` / `⟦T…⟧` / `⟦M:…⟧⟦F:…⟧` / `⟦R:…⟧`。
2. **唯一还原出口**：`finalize_text()` 依次执行 `restore()` + 可选 `apply_voice()`，产出 `FinalText` 供规则 QA、`Reviewer`、`Judge` 与落盘统一消费。
3. **性别分支放行条件（`gender_allowed`）**：仅当说话人为 `开拓者`、文本类型为 `option`、或原文含 `他/她` 斜杠时允许译文新增 `{M#…}{F#…}`；两支内容完全相同时自动合并（`merge_identical_gender`）。
4. **注音处理**：JA 保留 `{RUBY_B#…}…{RUBY_E#}`；EN 允许丢弃注音标签只留正文。
5. **口癖音变保护（`apply_voice`）**：`ja_kana_map` 平假名替换自动跳过所有标记（`{…}`/`<…>`/`⟦…⟧`）、角色卡 `ja_kana_keep` 白名单，以及所有含待替换字符的 `strict` 术语日文译名。

---

## 4. 轨道 B：LLM 语义评审与 MQM 计分（`src/omt/agents/review.py`、`src/omt/qa/mqm.py`、`src/omt/evaluate.py`）

1. **允许类别白名单（`JUDGE_CATS`，8 类）**：
   - 准确度：`accuracy/mistranslation`、`accuracy/omission`、`accuracy/addition`、`accuracy/untranslated`
   - 流畅度：`fluency/grammar`、`fluency/spelling`、`fluency/punctuation`
   - 语域：`style/register`
   - 禁止报告术语、标记、日语一人称、口癖、本地化标点、长度；越界类别在 `normalize()` 前直接丢弃并计入 `dropped_cats`。
2. **极简输入视图**：`review` 与 `judge` 仅接收原文、最终态译文、裸译名表（`render_glossary_bare`，无 `note`/`status`）和纯语域标签（`render_register_tags`，无一人称/口癖）。
3. **严重度定义与罚分权重（`error_penalty`）**：
   - `critical` = **25.0**（语义反转/不可用、整句未译）
   - `major` = **5.0**（语义明显改变、严重不自然或语域冲突）
   - `minor` = **1.0**（轻微别扭或语域微偏）；特例：`fluency/punctuation:minor` = **0.1**
4. **双轨去重（`dedup_errors`）**：同行同类同时出现规则错与 LLM 错时，对 `_RULE_PRIORITY_CATS`（`terminology/wrong_term`、`markup`、`accuracy/untranslated`）保留规则错、LLM 错标 `deduped=True`；同源重复取最重一条。
5. **立场反转复核（`_confirm_major_mistrans`）**：仅作用于 `role="review"` 的 `major accuracy/mistranslation`（`critical` 直通、`role="judge"` 不触发），复核失败时保守保留原错。
6. **同口径指纹（`eval_fingerprint`）**：锁定 KB 文件哈希、`_SCORING_CODE`（6 个核心模块）与 judge 后端指纹；`omt compare` 跨口径默认拒绝比较，并按语言剔除任一边 `judge_failed_segments`。

---

## 5. 修订闭环与有界执行约束（`src/omt/revise.py`、`src/omt/agents/translator.py`）

1. **触发与轮次上限**：仅 `mode="enforce"` 错误计入行罚分；单行罚分 `>= edit_threshold`（默认 `5.0`）才触发改稿；最多 `max_edit_rounds`（默认 `2`）轮。
2. **分层采纳（`decide_accept`）**：
   - **硬不变量**：候选绝不能新增任何 `major`/`critical` 规则错误（按 `(category, span)` 校验）或增加规则 `critical` 总数，否则 `rule_regression` 回滚；
   - **规则目标直通**：修掉 `_RULE_TARGET_CATS` 中至少一个规则错且未引入新规则错即采纳（仅当新增 LLM `critical` 误译/漏译时转双向成对比较）；
   - **语义目标**：先比 `critical` 数再比总罚分，严格变好采纳；打平时双向成对比较（`compare_pair` 交换 A/B 各判一次，双赢才采纳）。
3. **中文残留单行重翻兜底（`retranslate_untranslated`）**：最多 2 次升温（`0.5 → 0.7`）+ 显式禁用上次残留词的负面约束，仅比旧稿严格变好才替换。
4. **上下文与截断保护**：
   - 切块双上限：`chunk_lines=40` 且 `chunk_chars=1800`；
   - 动态 `max_tokens` 钳制：`min(8000, max(512, n_ctx_per_slot - est_prompt - 256))`；
   - JSON 截断/损坏时递归对半拆块重试至单行。

---

## 6. 生成与风格提示词约束（`kb/L0_style/*.yaml` + 各 Agent Prompt）

- **翻译硬约束（`TranslatorAgent`）**：保留全部 `⟦…⟧` 与性别分支、按语言处理注音、强制遵守术语表、逐 ID 一一对应不合并拆分不加注释、遵循角色卡。
- **EN 风格规范（`kb/L0_style/en.yaml`）**：希腊/拉丁风格译名不用拼音、不出现全角标点、省略号 `...`/破折号 `—`、避免伪莎士比亚体、控制气泡长度（建议 `<= 3.5×`）。
- **JA 风格规范（`kb/L0_style/ja.yaml`）**：中文直译不经英文中转、专名片假名/概念汉字、不留简体字、引号 `「」`/`『』` 与 `……`/`――`、感叹问号后接全角空格、复数自称跟随单数禁用 `我々`/`我ら`、控制气泡长度（建议 `1.0–1.4×`）。
- **术语预解析（`TermAgent`）**：频次 `< longtail_min_freq`（默认 2）跳过；引号短词（`<=2` 字且 75%+ 不带引号）判普通词跳过；仅 `NAME_TYPES` 默认 `strict=True`。

---

## 7. 安全、边界 Schema 与缓存契约（`config.py`、`store.py`、`data.py`、`pipeline.py`、`llm/base.py`、`test_arch_contracts.py`）

1. **网络出口合规**：`data_policy` 默认 `local_only`，按 `urlparse().hostname` + `ipaddress` 拦截所有非本机/内网后端（`mock` 除外）；外部调用须显式 `allow_external`。
2. **外部边界强校验**：`AppConfig` 及子配置、`Term`（含 `StrictBool`）、`Character`、`Segment` 全部启用 Pydantic v2 `extra="forbid"`，启动期 Fail Fast；`roles.*` 必须指向已定义后端。
3. **缓存完整性**：原子写入（`.tmp` → `os.replace`）、空输出不缓存、坏 JSON 自动 `evict`、损坏缓存文件自动删除重建。
4. **敏感文件零入库**：契约测试检查 `git ls-files`，禁止 `.env*`、`data/`、`.cache/`、`logs/`、`translations.jsonl` 进入 Git 跟踪。

---

## 8. 审计发现：重复定义与口径不一致清单

以下是本次梳理中定位到的 **7 处重复定义或口径偏差**（按风险从高到低）：

| # | 问题类型 | 涉及位置 | 具体表现 | 建议动作 |
|---|---|---|---|---|
| **1** | **实现重复 + 行为不一致（高）** | [`markup.py:93`](../src/omt/markup.py#L93) `validate()`<br>vs<br>[`release.py:36`](../src/omt/qa/release.py#L36) `markup_problems()` | 两处各自实现标记校验，但 `validate()` **不检查 `⟦R:…⟧` 注音数量**，而 `release.markup_problems()` 检查 JA 的 `ruby` 数量。导致流水线内 `check_protected_and_final` 漏检注音丢失，直到发布门禁才报错。 | 在 `markup.validate()` 中补齐 JA `⟦R:` / `⟦/R⟧` 数量校验（或由 `check_protected_and_final` 统一校验），消除口径差。 |
| **2** | **阈值口径不一致（中）** | [`kb/L0_style/en.yaml:18`](../kb/L0_style/en.yaml#L18)（`≤3.5`）vs [`checks.py:175`](../src/omt/qa/checks.py#L175)（`>4.5`）；<br>[`kb/L0_style/ja.yaml:19`](../kb/L0_style/ja.yaml#L19)（`1.0–1.4×`）vs [`checks.py:224`](../src/omt/qa/checks.py#L224)（`>1.9`） | 风格提示给译者的长度目安与代码规则阈值不同，且 `ja.yaml` 的 `1.0–1.4×` 远严于官方日文真实分布（官方经常达 `1.9–2.2×`）。 | `length_ratio` 已降为 `audit`，后续可同步放宽 `ja.yaml` 里的 `1.0–1.4×` 措辞避免误导译者过度压缩。 |
| **3** | **Prompt 规则双份重复（中）** | [`translator.py:24-28`](../src/omt/agents/translator.py#L24-L28) & [`review.py:37`](../src/omt/agents/review.py#L37)<br>vs<br>[`kb/L0_style/en.yaml`](../kb/L0_style/en.yaml) / [`ja.yaml`](../kb/L0_style/ja.yaml) | **性别分支规则、术语表强制遵守、角色卡遵循、不加译者注** 4 条约束同时写在 Agent 系统模板和 `{style}` YAML 里，每次请求都被重复拼进 Prompt 两次，白占 token 且易改漏一处。 | 明确分工：格式/标记/结构硬约束只留在 Agent 模板，语言风格约束只留在 `kb/L0_style/*.yaml`（改前注意会刷新翻译缓存）。 |
| **4** | **项目命名风格双份维护（低）** | [`config.py:92`](../src/omt/config.py#L92) `ProjectConfig.naming_style`<br>vs<br>[`kb/L0_style/en.yaml:3`](../kb/L0_style/en.yaml#L3) / [`ja.yaml:4`](../kb/L0_style/ja.yaml#L4) | 翁法罗斯命名风格既写在 `ProjectConfig`（供 `TermAgent`），又硬编码在 `L0_style` YAML（供 `Translator`/`Editor`）。 | 换新项目时本就要替换 `kb/` 目录，暂可接受；若做成通用模板可统一归口到 `kb/L0_style/`。 |
| **5** | **简体字检测双表重叠（低）** | [`checks.py:56`](../src/omt/qa/checks.py#L56) `_SIMP_ONLY`<br>vs<br>[`checks.py:70`](../src/omt/qa/checks.py#L70) `_non_ja_han()` | `_SIMP_ONLY`（34 个手写简体字，其中 33 个编不进 `cp932`，仅 `从` 在 `cp932` 内）与 `_non_ja_han()` 高度重叠。 | 可精简重复字，仅保留 `cp932` 内特例字（`从`）。 |
| **6** | **修订守卫轻微冗余（低）** | [`revise.py:71-75`](../src/omt/revise.py#L71-L75) | `decide_accept` 第 71 行已拦截任何新增 `(category, span)` 的 `major`/`critical` 规则错，第 73–75 行再单独比较规则 `critical` 总数，仅对同 span 计数增加有效，略显冗余。 | 保持现状即可（无害防御）。 |
| **7** | **有意设计的跨层重叠（合理）** | `accuracy/untranslated`（轨道 A + B）<br>`omission.empty`（`checks.py` + `release.py`） | 前者用轨道 B 补规则漏报并靠 `dedup_errors` 去重；后者分别是 MQM 计分与发布门禁独立复查。 | **有意设计，不应合并**。 |
