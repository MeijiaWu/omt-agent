from __future__ import annotations

import json
from dataclasses import dataclass

from ..kb.store import KnowledgeBase
from ..llm.base import LLMClient, LLMRequest, Stats, parse_json

LANG_NAME = {"en": "English", "ja": "Japanese"}


def jl(rows) -> str:
    """每行一个紧凑 JSON 对象：比 indent 省 token，也便于模型逐行对齐。"""
    return "\n".join(json.dumps(r, ensure_ascii=False) for r in rows)


@dataclass
class Ctx:
    kb: KnowledgeBase
    clients: dict[str, LLMClient]  # role -> client
    stats: Stats
    cfg: dict


def _shape(d, expect: str | None):
    """只校验字段级结构（顶层是 dict、该字段存在且是 list），不校验元素。
    元素由调用方过滤：Reviewer 丢掉不是 dict 的元素、以及 id 不在本块里的错误（{"errors": [1, 2]} 会变成「无错」）。"""
    if expect and not (isinstance(d, dict) and isinstance(d.get(expect), list)):
        raise ValueError(f"reply has no list field {expect!r}")
    return d


class Agent:
    role = "base"

    def __init__(self, ctx: Ctx):
        self.ctx = ctx
        self.kb = ctx.kb

    def project_vars(self) -> dict[str, str]:
        """从 cfg['project'] 读取项目/篇章变量，避免提示词硬编码（默认值保持原渲染文本一致）。"""
        cfg = getattr(getattr(self, "ctx", None), "cfg", None) or {}
        p = cfg.get("project") if isinstance(cfg, dict) else None
        p = p if isinstance(p, dict) else {}
        name = str(p.get("name", "Honkai: Star Rail")).strip() or "Honkai: Star Rail"
        arc = str(p.get("arc", "Amphoreus arc")).strip()
        setting_summary = str(
            p.get("setting_summary", "Greco-Roman flavored world with Titans, Chrysos Heirs, Coreflames")
        ).strip()
        naming_style = str(
            p.get(
                "naming_style",
                "Amphoreus names are Greek/Latin-flavored in English, "
                "katakana in Japanese for names; kanji for concepts where natural",
            )
        ).strip()
        return {
            "project_name": name,
            "project_arc": arc,
            "project_title": f"{name} ({arc})" if arc else name,
            "project_comma": f"{name}, {arc}" if arc else name,
            "project_poss": f"{name}'s {arc}" if arc else name,
            "setting_summary": setting_summary,
            "naming_style": naming_style,
        }

    async def ask(self, system: str, user: str, meta: dict | None = None, temperature: float = 0.2,
                  max_tokens: int = 4096, expect: str | None = None) -> dict:
        """expect：回复里必须有的 list 字段（如 "errors"）。缺了或类型不对按坏 JSON 处理，不当成空结果。"""
        client = self.ctx.clients[self.role]
        req = LLMRequest(system=system, user=user, role=self.role, temperature=temperature,
                         max_tokens=max_tokens, meta=meta or {})
        r = await client.complete(req, self.ctx.stats)
        try:
            return _shape(parse_json(r.text), expect)
        except ValueError:
            client.evict(req)  # 坏 JSON 不留在缓存里
            # 一次修复重试：要求只输出 JSON（温度 0、提示不同 → 不会命中同一缓存键）
            req2 = LLMRequest(system=system, user=user + "\n\nYour previous reply was not valid JSON "
                              "(possibly cut off). Reply with a single, short, valid JSON object only.",
                              role=self.role, temperature=0.0, max_tokens=max_tokens, meta=meta or {})
            try:
                return _shape(parse_json((await client.complete(req2, self.ctx.stats)).text), expect)
            except ValueError:
                client.evict(req2)
                raise
