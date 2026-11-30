"""ReviewerAgent（MQM 标注）+ EditorAgent（定点修订）。

Reviewer 在流水线内用于“发现问题→触发修订”；最终评测（omt eval）用独立的 judge
配置（建议与译者不同模型），避免自评偏高。
Editor 只改被标注的行、只修被指出的错误，防止“越改越偏”。
"""
from __future__ import annotations

from collections import Counter

from ..data import Segment
from ..qa.mqm import MQMError, normalize
from .base import LANG_NAME, Agent, jl as _jl

# 双轨审计轨道 B（review 与 judge 统一口径）允许的错误类别：
# 不含 terminology/*、markup、character_voice、locale_convention、style/length；
# 保留 accuracy/untranslated 补规则漏报（与规则重复时由 A4 dedup_errors 以规则为准去重）。
JUDGE_CATS = frozenset({
    "accuracy/mistranslation", "accuracy/omission", "accuracy/addition", "accuracy/untranslated",
    "fluency/grammar", "fluency/spelling", "fluency/punctuation",
    "style/register",
})

JUDGE_SYSTEM = """You are a semantic & fluency MQM judge for game localization (Chinese -> {lang_name}).
Check ONLY meaning fidelity (mistranslation, omission, addition, untranslated Chinese), target-language fluency/grammar, and general speech register.
Do NOT report terminology, game markup/tags, Japanese first-person pronouns, mechanical speech quirks (e.g. kana substitutions), locale punctuation, or length — those are audited separately by deterministic rules.
The bare name/term list below is provided ONLY as reference so you do not mistake official proper nouns for mistranslations.
Allowed categories ONLY: {cats}
Severity: critical (meaning reversed/unusable, whole sentence untranslated), major (meaning clearly changed, serious unnaturalness or register clash), minor (small awkwardness or slight register slip).
Mark real errors only; a natural localization/paraphrase that preserves meaning is NOT an error.
Output JSON: {{"errors": [{{"id": "...", "category": "...", "severity": "...", "span": "<target text>", "note": "<=20 words"}}]}}  (empty list if none)"""

EDIT_SYSTEM = """You are a localization editor (Chinese -> {lang_name}, {project_comma}).

{style}

Fix ONLY the listed errors in each line with minimal edits. Keep all ⟦…⟧ markup tokens (including ⟦M:…⟧⟦F:…⟧ gender branches) exactly. Use glossary renderings exactly and match each speaker's character card.
Output JSON: {{"translations": [{{"id": "...", "text": "..."}}]}}"""

PAIR_SYSTEM = """You are an MQM localization judge (Chinese -> {lang_name}, {project_comma}).
Compare translation A and translation B for the same Chinese line, given the reported issue(s) to fix.
Choose which version is strictly better overall (accurate, faithful to glossary and character voice, no new errors).
Output JSON only: {{"winner": "A" | "B" | "tie", "reason": "<=15 words"}}"""

CONFIRM_MISTRANS_SYSTEM = """You are a senior game localization editor reviewing a flagged Chinese -> {lang_name} line.
Assume the target line is an official localization. Natural adaptation, paraphrase, or implied subjects/objects are ACCEPTABLE.
Keep the error (keep_error=true) ONLY if the core meaning is clearly distorted, reversed, or key factual meaning is lost.
Output JSON only: {{"keep_error": true | false, "reason": "<=15 words"}}"""


class ReviewerAgent(Agent):
    role = "review"

    def __init__(self, ctx, lang: str, role: str = "review"):
        super().__init__(ctx)
        self.role = role  # "review"（流水线内）或 "judge"（独立评测），统一走双轨审计轨道 B
        self.lang = lang
        self.dropped_cats: Counter = Counter()  # 监控越界输出并被丢弃的类别
        self.system = JUDGE_SYSTEM.format(lang_name=LANG_NAME[lang], cats=", ".join(sorted(JUDGE_CATS)))

    async def run(self, chunk: list[Segment], outs: dict[str, str]) -> list[MQMError]:
        terms = self.kb.lookup("\n".join(s.text for s in chunk))
        rows = [{"id": s.id, "speaker": s.speaker or "?", "zh": s.text, "tgt": outs.get(s.id, "")} for s in chunk]
        # 双轨审计轨道 B（review 与 judge 同口径）：仅裸译名表（无 note/status）+ 极简语域标签（无一人称/口癖）
        user = (f"# Reference names/terms (for context only; do NOT audit terminology)\n"
                f"{self.kb.render_glossary_bare(terms, self.lang)}\n\n"
                f"# Speaker register\n{self.kb.render_register_tags([s.speaker for s in chunk], self.lang)}\n\n"
                f"# Segments\n{_jl(rows)}")
        out = await self.ask(self.system, user, meta={"rows": rows}, temperature=0.0, max_tokens=3000, expect="errors")
        ids = {s.id for s in chunk}
        errs = []
        for e in out.get("errors", []):
            if not (isinstance(e, dict) and str(e.get("id")) in ids):
                continue
            # 在 normalize() 之前严格按 JUDGE_CATS 过滤：不在允许范围内的类别直接丢弃，绝不归类为误译
            raw_cat = str(e.get("category", "")).strip().lower().replace(" ", "_")
            if raw_cat not in JUDGE_CATS:
                self.dropped_cats[raw_cat or "<empty>"] += 1
                continue
            n = normalize(e, str(e["id"]), self.lang)
            if n:
                errs.append(n)
        if self.role == "review" and self.ctx.cfg.get("pipeline", {}).get("review_confirm_mistrans", True):
            errs = await self._confirm_major_mistrans(chunk, outs, errs)
        return errs

    async def _confirm_major_mistrans(self, chunk: list[Segment], outs: dict[str, str],
                                      errs: list[MQMError]) -> list[MQMError]:
        """立场反转复核（仅作用于 role='review' 的 major accuracy/mistranslation；critical 直通，不动 judge）。"""
        flagged: dict[str, list[MQMError]] = {}
        for e in errs:
            if e.category == "accuracy/mistranslation" and e.severity == "major":
                flagged.setdefault(e.seg_id, []).append(e)
        if not flagged:
            return errs
        by_id = {s.id: s for s in chunk}
        sys_p = CONFIRM_MISTRANS_SYSTEM.format(lang_name=LANG_NAME[self.lang])
        keep: dict[str, bool] = {}
        for sid, es in flagged.items():
            s = by_id[sid]
            notes = "; ".join(e.note for e in es if e.note) or "(none)"
            user = (f"Speaker: {s.speaker or '?'}\nChinese: {s.text}\n"
                    f"{LANG_NAME[self.lang]}: {outs.get(sid, '')}\nFlagged note: {notes}")
            try:
                res = await self.ask(sys_p, user, meta={"confirm_mistrans": True, "id": sid},
                                     temperature=0.0, max_tokens=160)
                keep[sid] = bool(res.get("keep_error", True)) if isinstance(res, dict) else True
            except Exception:  # noqa: BLE001 —— 复核失败时保守保留原错
                keep[sid] = True
        return [e for e in errs if not (
            e.category == "accuracy/mistranslation" and e.severity == "major" and not keep.get(e.seg_id, True)
        )]

    async def compare_pair(self, seg: Segment, old_text: str, new_text: str,
                           errors: list[MQMError]) -> tuple[bool, dict]:
        """双向成对比较（A1）：交换 A/B 顺序各判一次，两次都选候选才返回 True。
        返回 (candidate_wins, detail_dict)。"""
        terms = self.kb.lookup(seg.text)
        err_lines = [f"- {e.severity} {e.category}: {e.span} {e.note}".strip() for e in errors] or ["(none)"]
        header = (f"# Glossary\n{self.kb.render_glossary(terms, self.lang)}\n\n"
                  f"# Character cards\n{self.kb.render_personas([seg.speaker], self.lang)}\n\n"
                  f"# Source ({seg.speaker or '?'})\n{seg.text}\n\n"
                  f"# Reported issues\n" + "\n".join(err_lines) + "\n\n")
        sys_p = PAIR_SYSTEM.format(lang_name=LANG_NAME[self.lang], **self.project_vars())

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
        self.system = EDIT_SYSTEM.format(
            lang_name=LANG_NAME[lang],
            style=self.kb.render_style(lang),
            **self.project_vars(),
        )

    async def run(self, segs: list[Segment], prot_text: dict[str, str], outs: dict[str, str],
                  errors: dict[str, list[MQMError]], glossary: dict[str, str], attempt: int = 0,
                  prev: list[tuple[Segment, str]] | None = None, brief: str = "") -> dict[str, str]:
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
        brief_block = f"# Scene brief\n{brief}\n\n" if brief else ""
        user = (f"{brief_block}"
                f"# Character cards\n{cards}\n\n"
                f"# Glossary\n{gloss_str}\n\n"
                f"# Preceding lines (current translations, for context)\n{prev_block}\n\n"
                f"# Lines to fix\n{_jl(rows)}{retry}")
        meta = {"lines": [{"id": r["id"], "src": r["zh"]} for r in rows], "glossary": glossary, "lang": self.lang}
        out = await self.ask(self.system, user, meta=meta, temperature=0.3 if attempt else 0.0,
                             max_tokens=300 + 150 * len(segs), expect="translations")
        return {str(x["id"]): x.get("text", "") for x in out.get("translations", []) if isinstance(x, dict) and "id" in x}
