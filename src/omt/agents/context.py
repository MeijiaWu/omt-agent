"""ContextAgent —— L4 场景层：为每个块生成一段英文场景摘要，EN/JA 两个译者共享。

只产出“理解”信息（谁在对谁说话、关系、情绪、指代），不产出译文，
所以可以交给便宜的小模型 / 本地模型。
"""
from __future__ import annotations

import json

from ..data import Segment
from .base import Agent

SYSTEM = """You are a narrative analyst for a game localization team working on Honkai: Star Rail (Amphoreus arc).
Given a chunk of Chinese dialogue, write a short scene brief that helps translators:
who is speaking to whom, their relationship and attitude, emotional tone, what pronouns/ellipses refer to,
and any wordplay or double meanings that need care. Do NOT translate the lines.
Output JSON: {"summary": "<= 120 words, English", "addressing": [{"from": "...", "to": "...", "how": "..."}]}
"addressing": at most 6 entries, only the non-obvious ones. Keep the whole reply short."""


class ContextAgent(Agent):
    role = "context"

    async def run(self, chunk: list[Segment], prev_summary: str = "") -> dict:
        lines = [{"id": s.id, "speaker": s.speaker or "?", "zh": s.text} for s in chunk]
        user = (f"Previous scene brief: {prev_summary or '(start of scene)'}\n\n"
                f"Lore notes:\n{self.kb.render_lore()}\n\nLines:\n{json.dumps(lines, ensure_ascii=False)}")
        return await self.ask(SYSTEM, user, meta={"lines": lines, "speakers": [s.speaker for s in chunk]},
                              max_tokens=1000)
