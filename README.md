# omt (Omphalos Machine Translation)

面向游戏剧情的多 Agent 中→英/日（CN→EN/JA）本地化翻译与评测流水线，以《崩坏：星穹铁道》第四章「翁法罗斯」（3.0）为实验场景，聚焦**术语全局一致、占位符零损坏、角色口吻可控、单卡本地可跑完全量**。

完整架构设计与实验分析见 [ARCHITECTURE.md](ARCHITECTURE.md)，工程原则与全量规则清单见 [docs/PRINCIPLES.md](docs/PRINCIPLES.md) 与 [docs/CONSTRAINTS.md](docs/CONSTRAINTS.md)。

## 核心效果

在 5511 行剧情语料（约 11.6 万字）上，使用单张 RTX 4090（本地 Qwen3.8-27B Q4_K_M，4 并发槽）独立运行 3 次的基线能力（详见 [`runs/baseline/README.md`](runs/baseline/README.md)）：

| 版本 / 口径 | 发布门禁 | EN MQM（Gemma 独立 Judge） | JA MQM（Gemma 独立 Judge） | 严格术语准确率 |
|---|---|---|---|---|
| 上一代基线（`gemma_kb12`，3 次均值） | 3 / 3 | **99.83**（99.82–99.84） | **99.30**（99.29–99.32） | EN 99.97%–100% / JA 99.97% |
| **v3（`gemma_kb12`，3 次均值）** | **3 / 3** | **99.82**（99.79–99.84） | **99.33**（99.26–99.38） | EN 99.86%–99.97% / JA 99.93%–99.97% |

> 同口径 3×3 对照详见 [`runs/baseline/SUMMARY_kb12.md`](runs/baseline/SUMMARY_kb12.md)。在同底座本地模型下，v3 与上一代翻译质量均值基本持平（差值在运行间随机噪声内），JA 确定性规则罚分下降（`35–40 → 15–30`）；v3 的核心升级在于双轨架构收敛、规则去噪、本地合规与边界强校验、长块防截断与坏缓存自愈等**工程完备性**。

## 快速开始

环境要求：Python ≥ 3.10（依赖 `httpx`、`pyyaml`、`pydantic>=2`）。

```bash
pip install -e .
pytest -q

# 使用内置 mock 后端和示例数据/示例知识库跑通端到端流程
omt translate -i examples/sample_scene.jsonl -o runs/demo --kb tests/fixtures/kb --backend mock
omt eval -r runs/demo --kb tests/fixtures/kb --judge --backend mock
omt check -r runs/demo

# 启动本地单句实时翻译网页版（http://127.0.0.1:8766，支持 local / mock 切换）
python3 examples/web_demo.py --backend mock
```

> 公开版测试结果应为 `94 passed, 5 skipped`（5 个跳过用例依赖未公开的内部脚本或数据抓取工具）。

## 数据与知识库格式

公开版不包含任何游戏剧情原文或真实知识库，需自行准备本地数据与 `kb/` 目录（可参考 `examples/sample_scene.jsonl` 与 `tests/fixtures/kb/`）。

### 1. 输入数据（JSONL）
每行一条待译文本，包含 `id`、`text`，建议提供 `scene_id`、`order`、`speaker`、`kind`（缺少说话人和场景顺序会导致口吻与上下文退化）：
```json
{"id": "s1-01", "text": "欢迎来到奥赫玛，{NICKNAME}。", "scene_id": "s1", "order": 1, "speaker": "阿格莱雅", "kind": "dialogue"}
```

### 2. 分层知识库 `kb/`

| 层级 | 路径 | 内容 |
|---|---|---|
| L0 风格规范 | `L0_style/{en,ja}.yaml` | 音译策略、标点、敬语、一人称、长度规范 |
| L1 通用术语 | `L1_universe/*.yaml` | 跨版本稳定术语、`ordinary` 普通词、`not_terms` 防误匹配词 |
| L2 地区术语 | `L2_region/*.yaml` | 章节专属术语与设定摘要（支持配置 `kb.exclude` 做对照实验） |
| L3 角色卡 | `L3_characters/*.yaml` | 三语名、EN 口吻、JA 一人称/语尾/禁词、`register` 语域标签与口癖音变规则 |
| L4 运行时 | 自动生成 | 场景摘要（ContextAgent）+ 去重翻译记忆 + 冻结新词表 `glossary_run.yaml` |

冲突裁决优先级：`curated > mined > seed > provisional`，同级 `L2 > L1`。

## 常用命令

| 命令 | 作用 |
|---|---|
| `omt translate -i <in.jsonl> -o <run>` | 端到端翻译（支持 `--config`、`--kb`、`--glossary`、`--sample-lines N`、`--set k=v`） |
| `omt eval -r <run> --judge` | 规则 QA + 独立 Judge MQM 评测，生成 `report.md`、`report.json`、`eval_errors.jsonl`（可用 `--tag` 区分不同 Judge） |
| `omt fix -r <run> -o <out>` | 定点修订：只针对规则 QA（≥major）或 Judge（≥critical）报错行局部改稿并验证回滚 |
| `omt compare <run_a> <run_b>` | 按场景配对 bootstrap 显著性检验，自动校验评测口径指纹与运行间噪声 |
| `omt check -r <run>` | 零模型成本运行发布门禁，输出 `release.json` |

## 配置与本地模型排障

- `config/default.yaml`：默认全本地配置（`data_policy: local_only`，全部角色走本地 `llama.cpp` / OpenAI 兼容接口）。
- `config/local.yaml`：全本地配置，额外内置 `gemma_judge` 等独立离线评测后端。
- 支持 `openai_compat`、`anthropic`（需显式配置 `data_policy: allow_external` 与 `ANTHROPIC_API_KEY`）和 `mock` 三种后端；所有外部配置与 KB 在启动期经 Pydantic v2（`extra="forbid"`）强校验。
- 项目与篇章名称通过配置 `project:` 参数化，无需修改提示词源码即可迁移至其他作品。

**本地模型常见问题**：
- 模型返回空内容会抛出 `EmptyResponse` 并将原始请求/响应转储至 `.cache/debug/empty_*.json`：
  - **思考模式未关闭**：server 启动加 `--reasoning-budget 0`，或在配置中设置 `chat_template_kwargs: {enable_thinking: false}` / `user_suffix: " /no_think"`。
  - **单槽上下文不足**：增大 `-c`、减小 `--parallel`，或调小 `pipeline.chunk_lines` / `terms.batch_size`。
  - **直接输出结束符**：尝试在后端配置中设 `json_grammar: false`。
- 空结果与非法 JSON 不写入缓存；单块失败记录于 `run_log.json` 的 `failed_chunks`，重跑时自动复用缓存仅补失败块。

## 公开版说明与许可协议

本仓库为 `omt` 的公开副本，包含流水线核心代码、配置、自编示例数据/知识库、单元测试以及脱敏后的基线冻结指标（`runs/baseline/`）。不包含游戏剧情原文、真实知识库、运行产物缓存及内部工具脚本。

本项目代码基于 [MIT License](LICENSE) 开源；游戏相关名称与内容的版权归原权利人所有，本项目仅用于个人技术研究，不分发任何游戏剧情语料。
