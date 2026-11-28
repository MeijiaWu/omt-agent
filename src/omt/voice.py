"""角色口癖的确定性后处理。

用于处理机械音变类口癖（如某角色卡定义的「し→ち」），避免模型生成不稳定或误加。

角色卡字段：
  ja_kana_map:  {し: ち}   平假名替换（片假名、汉字不动）
  ja_kana_keep: [よし]     不替换的例外词
{…}（占位符 / 注音 / 性别分支的标记部分）和 <…>（颜色标签）里面不动。
"""
from __future__ import annotations

import re

from .kb.store import KnowledgeBase

_MARKUP = re.compile(r"(\{[^{}]*\}|<[^<>]*>|⟦[^⟧]*⟧)")


def apply_voice(text: str, speaker: str | None, lang: str, kb: KnowledgeBase) -> str:
    if lang != "ja" or not text:
        return text
    c = kb.persona(speaker)
    kmap = getattr(c, "ja_kana_map", None) if c else None
    if not kmap:
        return text
    keep = sorted(getattr(c, "ja_kana_keep", None) or [], key=len, reverse=True)

    def conv(part: str) -> str:
        held = {}
        for i, w in enumerate(keep):
            tok = f"\x00{i}\x00"
            if w in part:
                held[tok] = w
                part = part.replace(w, tok)
        for a, b in kmap.items():
            part = part.replace(a, b)
        for tok, w in held.items():
            part = part.replace(tok, w)
        return part

    return "".join(p if _MARKUP.fullmatch(p) else conv(p) for p in _MARKUP.split(text))
