"""TranslatorAgent —— 每种目标语言一个实例，按块（≤40 行）整体翻译。

块级翻译而非逐句：同一场景的指代、语气、称呼在一次调用里统一，调用次数也降一个数量级。
system = 稳定前缀（语言规则 + 设定）→ 可被 prompt cache 复用；
user   = 场景摘要 + 角色卡 + 本块命中的术语 + 上一块末尾 3 行（含已定译文）+ 待译行。
"""
from __future__ import annotations

import json

from ..data import Segment
from ..markup import Protected, plain
from .base import LANG_NAME, Agent, jl as _jl

SYSTEM_TMPL = """You are a senior game localizer translating {project_title} from Simplified Chinese into {lang_name}.

{style}

# Setting notes
{lore}

# Hard constraints
1. Tokens like ⟦P1⟧ and paired ⟦T1⟧…⟦/T1⟧ are game markup. Copy every token exactly once; keep paired tokens around the words they wrap in the source.
2. ⟦M:…⟧⟦F:…⟧ are Trailblazer gender branches: translate both branches, keep both markers adjacent.
3. ⟦R:reading⟧text⟦/R⟧ is ruby: {ruby_rule}
4. Glossary renderings are mandatory, including those marked (tentative) — consistency beats personal preference.
5. Exactly one output per input id. Do not merge, split, reorder, or add notes.
6. Match each speaker's character card (register, first-person pronoun, sentence endings).

Output JSON only: {{"translations": [{{"id": "...", "text": "..."}}]}}"""

RUBY = {"ja": "keep the markers; adapt the reading to Japanese if needed.",
        "en": "you may drop the ⟦R:…⟧ and ⟦/R⟧ markers and keep only the translated text."}


class TranslatorAgent(Agent):
    role = "translate"

    def __init__(self, ctx, lang: str):
        super().__init__(ctx)
        self.lang = lang
        self.system = SYSTEM_TMPL.format(
            lang_name=LANG_NAME[lang],
            style=self.kb.render_style(lang),
            lore=self.kb.render_lore(),
            ruby_rule=RUBY[lang],
            **self.project_vars(),
        )

    @property
    def _opt(self) -> dict:  # 消融开关（默认全开；关掉时提示词里去掉对应部分）
        return self.ctx.cfg.get("pipeline", {})

    def chunk_glossary(self, chunk: list[Segment]) -> dict[str, str]:
        if not self._opt.get("prompt_glossary", True):
            return {}
        text = "\n".join(plain(s.text) for s in chunk)
        return {t.zh: t.target(self.lang) for t in self.kb.lookup(text) if t.target(self.lang)}

    async def run(self, chunk: list[Segment], prot: dict[str, Protected], brief: str,
                  prev: list[tuple[Segment, str]], temperature: float = 0.2,
                  extra_note: str = "") -> dict[str, str]:
        """块级翻译；输出截断/坏 JSON 时对半拆分重试（递归到单行），不让一处截断丢掉整块。"""
        try:
            return await self._run_block(chunk, prot, brief, prev, temperature=temperature, extra_note=extra_note)
        except ValueError:
            if len(chunk) == 1:
                raise
            self.ctx.stats.event("translate_split")
            mid = len(chunk) // 2
            first = await self.run(chunk[:mid], prot, brief, prev, temperature=temperature, extra_note=extra_note)
            tail = [(s, first.get(s.id, "")) for s in chunk[max(0, mid - 3):mid]]
            return {**first, **await self.run(chunk[mid:], prot, brief, tail, temperature=temperature, extra_note=extra_note)}

    def _max_tokens(self, chunk: list[Segment], user: str) -> int:
        """C6：按实际后端单槽上下文扣除估算 prompt 长度动态钳制 max_tokens，避免撞槽位上限。"""
        client = self.ctx.clients.get(self.role)
        slot_ctx = (getattr(client, "extra", None) or {}).get("n_ctx_per_slot", 8192)
        est_prompt = len(self.system + user) // 2
        want = 300 + 120 * len(chunk) + 2 * sum(len(s.text) for s in chunk)
        return max(512, min(8000, want, slot_ctx - est_prompt - 256))

    async def _run_block(self, chunk: list[Segment], prot: dict[str, Protected], brief: str,
                         prev: list[tuple[Segment, str]], temperature: float = 0.2,
                         extra_note: str = "") -> dict[str, str]:
        terms = self.kb.lookup("\n".join(plain(s.text) for s in chunk))
        lines = [{"id": s.id, "speaker": s.speaker or "?", "src": prot[s.id].text} for s in chunk]
        prev_block = "\n".join(f"{s.speaker or '?'}: {s.text} => {t}" for s, t in prev) or "(none)"
        cards = (f"# Character cards\n{self.kb.render_personas([s.speaker for s in chunk], self.lang)}\n\n"
                 if self._opt.get("prompt_personas", True) else "")
        gloss = (f"# Glossary for this chunk\n{self.kb.render_glossary(terms, self.lang)}\n\n"
                 if self._opt.get("prompt_glossary", True) else "")
        note_block = f"# Retry constraint\n{extra_note}\n\n" if extra_note else ""
        user = (
            f"# Scene brief\n{brief or '(none)'}\n\n"
            f"{cards}{gloss}"
            f"# Preceding lines (already translated, for continuity)\n{prev_block}\n\n"
            f"{note_block}# Lines to translate\n{_jl(lines)}"
        )
        meta = {"lines": lines, "glossary": self.chunk_glossary(chunk), "lang": self.lang}
        out = await self.ask(self.system, user, meta=meta, temperature=temperature,
                             max_tokens=self._max_tokens(chunk, user), expect="translations")
        got = {str(x.get("id")): x.get("text", "") for x in out.get("translations", []) if isinstance(x, dict)}

        # 漏行兜底：缺失的 id 逐行补译（块级输出偶尔会漏行）
        missing = [s for s in chunk if s.id not in got]
        if missing:
            self.ctx.stats.event("translate_missing_line", len(missing))
        for s in missing:
            one = [{"id": s.id, "speaker": s.speaker or "?", "src": prot[s.id].text}]
            o = await self.ask(self.system, user.rsplit("# Lines to translate", 1)[0]
                               + f"# Lines to translate\n{json.dumps(one, ensure_ascii=False)}",
                               meta={**meta, "lines": one}, max_tokens=600, expect="translations")
            for x in o.get("translations", []):
                got[str(x.get("id"))] = x.get("text", "")
        return got
