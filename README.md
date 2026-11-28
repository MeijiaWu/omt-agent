# omt (Omphalos Machine Translation)

面向游戏剧情的多 Agent 中→英/日（CN→EN/JA）本地化翻译与评测流水线，以《崩坏：星穹铁道》第四章「翁法罗斯」（3.0）为实验场景，聚焦**术语全局一致、占位符零损坏、角色口吻可控、单卡本地可跑完全量**。

完整架构设计与实验分析见 [ARCHITECTURE.md](ARCHITECTURE.md)。

## 核心效果

在 5511 行剧情语料（约 11.6 万字）上，使用单张 RTX 4090（本地 Qwen3.8-27B Q4_K_M，4 并发槽）独立运行 3 次的基线能力（详见 [`runs/baseline/README.md`](runs/baseline/README.md)）：

| 指标 | EN（3 次均值） | JA（3 次均值） | 说明 |
|---|---|---|---|
| 发布门禁通过率 | 3 / 3 | 3 / 3 | ID 对齐、非空、占位符零损坏 |
| MQM（独立 Judge: Gemma 4 31B） | **99.44**（99.37–99.48） | **98.32**（98.32–98.32） | 覆盖率 100% |
| MQM（同源 Judge: Qwen） | **99.85**（99.83–99.88） | **98.92**（98.83–98.97） | 覆盖率 100% |
| 严格术语准确率 | 99.97%–100% | 99.97% | 按冻结术语表检查 |
| 全量耗时 / Token | 76–100 分钟 / ~2.9M token | 含 EN+JA 双路 | 单卡 4 槽并发 |

## 快速开始

环境要求：Python ≥ 3.10（依赖 `httpx`、`pyyaml`、`pydantic>=2`）。

```bash
pip install -e .
pytest -q

# 使用内置 mock 后端和示例数据/示例知识库跑通端到端流程
omt translate -i examples/sample_scene.jsonl -o runs/demo --kb tests/fixtures/kb --backend mock
omt eval -r runs/demo --kb tests/fixtures/kb --judge --backend mock
omt check -r runs/demo
```

> 公开版测试结果应为 `67 passed, 5 skipped`（5 个跳过用例依赖未公开的内部脚本或数据准备工具）。

## 数据与知识库格式

公开版不包含任何游戏剧情原文或真实知识库，需自行准备本地数据与 `kb/` 目录（可参考 `examples/sample_scene.jsonl` 与 `tests/fixtures/kb/`）。

### 1. 输入数据（JSONL）
每行一条待译文本，包含 `id`、`text`，建议提供 `scene_id`、`order`、`speaker`、`kind`（缺少说话人和场景顺序会导致口吻与上下文退化）：
```json
{"id": "s1-01", "text": "欢迎来到奥赫玛，{NICKNAME}。", "scene_id": "s1", "order": 1, "speaker": "阿格莱雅", "kind": "dialogue"}
```
若持有前后版本的平行文本表（TextMap JSON），可用内置命令自动挖掘术语和生成差分语料：
```bash
omt mine    --chs old/CHS.json --en old/EN.json --ja old/JA.json -o kb/mined/l1.yaml
omt prepare --new-chs new/CHS.json --old-chs old/CHS.json \
            --ref-en new/EN.json --ref-ja new/JA.json --scene-map scene_map.csv -o data/v30.jsonl
```

### 2. 分层知识库 `kb/`

| 层级 | 路径 | 内容 |
|---|---|---|
| L0 风格规范 | `L0_style/{en,ja}.yaml` | 音译策略、标点、敬语、一人称、长度规范 |
| L1 通用术语 | `L1_universe/*.yaml` | 跨版本稳定术语、`ordinary` 普通词、`not_terms` 防误匹配词 |
| L2 地区术语 | `L2_region/*.yaml` | 章节专属术语与设定摘要（支持配置 `kb.exclude` 做对照实验） |
| L3 角色卡 | `L3_characters/*.yaml` | 三语名、EN 口吻、JA 一人称/语尾/禁词与口癖音变规则 |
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

- `config/default.yaml`：混合路由配置（摘要走本地模型，翻译/评审/Judge 走云端 Anthropic API）。
- `config/local.yaml`：全本地配置（适配 `llama.cpp` / vLLM 等 OpenAI 兼容接口，内置 `gemma_judge` 等独立评测后端）。
- 支持 `openai_compat`、`anthropic`（通过 `ANTHROPIC_API_KEY` 鉴权）和 `mock` 三种后端。

**本地模型常见问题**：
- 模型返回空内容会抛出 `EmptyResponse` 并将原始请求/响应转储至 `.cache/debug/empty_*.json`：
  - **思考模式未关闭**：server 启动加 `--reasoning-budget 0`，或在配置中设置 `chat_template_kwargs: {enable_thinking: false}` / `user_suffix: " /no_think"`。
  - **单槽上下文不足**：增大 `-c`、减小 `--parallel`，或调小 `pipeline.chunk_lines` / `terms.batch_size`。
  - **直接输出结束符**：尝试在后端配置中设 `json_grammar: false`。
- 空结果与非法 JSON 不写入缓存；单块失败记录于 `run_log.json` 的 `failed_chunks`，重跑时自动复用缓存仅补失败块。

## 公开版说明与许可协议

本仓库为 `omt` 的公开副本，包含流水线核心代码、配置、自编示例数据/知识库、单元测试以及脱敏后的基线冻结指标（`runs/baseline/`）。不包含游戏剧情原文、真实知识库、运行产物缓存及内部工具脚本。

本项目代码基于 [MIT License](LICENSE) 开源；游戏相关名称与内容的版权归原权利人所有，本项目仅用于个人技术研究，不分发任何游戏剧情语料。
