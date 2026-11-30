"""角色口癖的确定性后处理（2026-11-26 加）。

有些口癖是机械的音变，模型做不稳定、judge 也查不准，但可以确定地套用。
例：缇宝的「し→ち」。官方 551 句里 79% 的「し」都说成「ち」（ちて / でちょ / もちかちて）；
v4.7 的译文只有 19%。Editor 自己去套这条规则时，还会把「ち」加到不该加的地方（v4.5 的「思うのち」）。

角色卡字段：
  ja_kana_map:  {し: ち}   平假名替换（片假名、汉字不动）
  ja_kana_keep: [よし]     不替换的词（官方保留的写法）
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
    # B2：除了角色卡 ja_kana_keep，还保护所有含待替换字符的 KB 日文译名（避免平假名专名被音变改坏）
    term_keep = [
        ja_t for t in kb.terms.values()
        if t.strict for ja_t in t.targets("ja")
        if ja_t and len(ja_t) >= 2 and any(k in ja_t for k in kmap)
    ]
    keep = sorted(set((getattr(c, "ja_kana_keep", None) or []) + term_keep), key=len, reverse=True)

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
