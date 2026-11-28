# 示例知识库（公开版测试用，自编）

真实的分层知识库不随公开版提供。这里是一份最小的自编示例，只包含 `examples/sample_scene.jsonl` 和测试用到的少量专名，
用来展示格式、让测试能跑通。结构和真实 KB 相同：

| 目录 | 内容 |
|---|---|
| `L0_style/<lang>.yaml` | 每种目标语言的译法规则：`language` + 若干规则列表 |
| `L1_universe/*.yaml` | 跨版本稳定的通用术语：`terms`、`ordinary`（不是术语的普通词）、`not_terms`（含术语字样的普通词） |
| `L2_region/*.yaml` | 地区专属术语，可带 `lore`；按文件名可排除（对照实验用） |
| `L3_characters/*.yaml` | 角色卡：名字、口吻、日语一人称、口癖规则 |

术语字段：`zh`、`en`、`ja`、`type`、`status`（curated > mined > seed > provisional）、`strict`、`en_alt` / `ja_alt`、
`note`（进提示词的用法说明）、`evidence`（只给人看的出处，永远不进提示词）。
