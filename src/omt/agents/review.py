"""ReviewerAgent（MQM 标注）+ EditorAgent（定点修订）。

Reviewer 在流水线内用于“发现问题→触发修订”；最终评测（omt eval）用独立的 judge
配置（建议与译者不同模型），避免自评偏高。
Editor 只改被标注的行、只修被指出的错误，防止“越改越偏”。
"""
from __future__ import annotations

import json


def _jl(rows):  # 每行一个紧凑 JSON 对象：比 indent 省 token，也便于模型逐行对齐
    return "\n".join(json.dumps(r, ensure_ascii=False) for r in rows)

from ..data import Segment
from ..qa.mqm import CATEGORIES, MQMError, normalize
from .base import LANG_NAME, Agent

REVIEW_SYSTEM = """You are an MQM annotator for game localization (Honkai: Star Rail, Amphoreus arc), Chinese -> {lang_name}.
Mark real errors only; a correct but different wording is NOT an error. Do not reward or penalize length per se.
Categories: {cats}
Severity: critical (meaning reversed/unusable, broken markup), major (meaning changed, wrong term, wrong character voice that players will notice), minor (awkward, small style/punctuation issues).
Check especially: glossary adherence, character voice vs. card, Japanese first-person/endings consistency, omissions, over-translation, locale punctuation.
Output JSON: {{"errors": [{{"id": "...", "category": "...", "severity": "...", "span": "<target text>", "note": "<=20 words"}}]}}  (empty list if none)"""

EDIT_SYSTEM = """You are a localization editor (Chinese -> {lang_name}, Honkai: Star Rail, Amphoreus arc).

{style}

Fix ONLY the listed errors in each line with minimal edits. Keep all ⟦…⟧ markup tokens exactly. Use glossary renderings exactly and match each speaker's character card.
Output JSON: {{"translations": [{{"id": "...", "text": "..."}}]}}"""

PAIR_SYSTEM = """You are an MQM localization judge (Chinese -> {lang_name}, Honkai: Star Rail, Amphoreus arc).
Compare translation A and translation B for the same Chinese line, given the reported issue(s) to fix.
Choose which version is strictly better overall (accurate, faithful to glossary and character voice, no new errors).
Output JSON only: {{"winner": "A" | "B" | "tie", "reason": "<=15 words"}}"""


class ReviewerAgent(Agent):
    role = "review"

    def __init__(self, ctx, lang: str, role: str = "review"):
        super().__init__(ctx)
        self.role = role  # "review"（流水线内）或 "judge"（独立评测）
        self.lang = lang
        self.system = REVIEW_SYSTEM.format(lang_name=LANG_NAME[lang], cats=", ".join(sorted(CATEGORIES)))

    async def run(self, chunk: list[Segment], outs: dict[str, str]) -> list[MQMError]:
        terms = self.kb.lookup("\n".join(s.text for s in chunk))
        rows = [{"id": s.id, "speaker": s.speaker or "?", "zh": s.text, "tgt": outs.get(s.id, "")} for s in chunk]
        user = (f"# Glossary\n{self.kb.render_glossary(terms, self.lang)}\n\n"
                f"# Character cards\n{self.kb.render_personas([s.speaker for s in chunk], self.lang)}\n\n"
                f"# Segments\n{_jl(rows)}")
        out = await self.ask(self.system, user, meta={"rows": rows}, temperature=0.0, max_tokens=3000, expect="errors")
        ids = {s.id for s in chunk}
        errs = []
        for e in out.get("errors", []):
            if isinstance(e, dict) and str(e.get("id")) in ids:
                n = normalize(e, str(e["id"]), self.lang)
                if n:
                    errs.append(n)
        return errs

    async def compare_pair(self, seg: Segment, old_text: str, new_text: str,
                           errors: list[MQMError]) -> tuple[bool, dict]:
        """双向成对比较：交换 A/B 顺序各判一次，两次都选候选才返回 True。
        返回 (candidate_wins, detail_dict)。"""
        terms = self.kb.lookup(seg.text)
        err_lines = [f"- {e.severity} {e.category}: {e.span} {e.note}".strip() for e in errors] or ["(none)"]
        header = (f"# Glossary\n{self.kb.render_glossary(terms, self.lang)}\n\n"
                  f"# Character cards\n{self.kb.render_personas([seg.speaker], self.lang)}\n\n"
                  f"# Source ({seg.speaker or '?'})\n{seg.text}\n\n"
                  f"# Reported issues\n" + "\n".join(err_lines) + "\n\n")
        sys_p = PAIR_SYSTEM.format(lang_name=LANG_NAME[self.lang])

        async def _once(a_txt: str, b_txt: str, cand_slot: str) -> str:
            user = f"{header}# Version A\n{a_txt}\n\n# Version B\n{b_txt}"
            out = await self.ask(sys_p, user, meta={"pair": True, "id": seg.id, "cand_slot": cand_slot},
                                 temperature=0.0, max_tokens=200)
            w = str(out.get("winner", "tie")).strip().upper() if isinstance(out, dict) else "TIE"
            return w if w in ("A", "B") else "TIE"

        w1 = await _once(old_text, new_text, "B")  # 候选在 B
        w2 = await _once(new_text, old_text, "A")  # 候选在 A
        wins = (w1 == "B") and (w2 == "A")
        return wins, {"old_first": w1, "new_first": w2, "wins": wins}


class EditorAgent(Agent):
    role = "edit"

    def __init__(self, ctx, lang: str):
        super().__init__(ctx)
        self.lang = lang
        self.system = EDIT_SYSTEM.format(lang_name=LANG_NAME[lang], style=self.kb.render_style(lang))

    async def run(self, segs: list[Segment], prot_text: dict[str, str], outs: dict[str, str],
                  errors: dict[str, list[MQMError]], glossary: dict[str, str], attempt: int = 0,
                  prev: list[tuple[Segment, str]] | None = None) -> dict[str, str]:
        rows = [{"id": s.id, "speaker": s.speaker or "?", "zh": prot_text[s.id], "current": outs.get(s.id, ""),
                 "errors": [f"{e.severity} {e.category}: {e.span} {e.note}".strip() for e in errors[s.id]]}
                for s in segs]
        retry = ("\n\nNOTE: a previous fix attempt left these errors unresolved. The current text is NOT acceptable "
                 "as is: rewrite the line from the Chinese if needed. Every line you return must differ from 'current'."
                 if attempt else "")
        terms = self.kb.lookup("\n".join(s.text for s in segs))
        gloss_str = self.kb.render_glossary(terms, self.lang) if terms else (
            "\n".join(f"{k} => {v}" for k, v in glossary.items()) or "(none)")
        cards = self.kb.render_personas([s.speaker for s in segs], self.lang)
        prev_block = ("\n".join(f"{s.speaker or '?'}: {s.text} => {t}" for s, t in (prev or [])) or "(none)")
        user = (f"# Character cards\n{cards}\n\n"
                f"# Glossary\n{gloss_str}\n\n"
                f"# Preceding lines (current translations, for context)\n{prev_block}\n\n"
                f"# Lines to fix\n{_jl(rows)}{retry}")
        meta = {"lines": [{"id": r["id"], "src": r["zh"]} for r in rows], "glossary": glossary, "lang": self.lang}
        out = await self.ask(self.system, user, meta=meta, temperature=0.3 if attempt else 0.0,
                             max_tokens=300 + 150 * len(segs), expect="translations")
        return {str(x["id"]): x.get("text", "") for x in out.get("translations", []) if isinstance(x, dict) and "id" in x}
