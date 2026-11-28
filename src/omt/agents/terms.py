"""TermAgent —— 翻译前的全局术语预解析（术语一致性的核心）。

为什么放在翻译之前、并且全局只做一次：
  并行翻译时，如果每个块各自为新词起名，同一个词会出现 N 种译法；
  先扫全量语料 → 汇总候选 → 每个词带多处上下文只决策一次 → 写入 KB（provisional）并冻结，
  之后所有译者看到的是同一张表。这一步也是最省 token 的：每个词只花一次推理。

候选来源：
  1. 确定性：<color> 上色片段、「」『』中的短语、KB 中缺某语言译名的条目、未登记的说话人名
  2. 可选 LLM 抽取：小模型批量扫专名（cfg.terms.llm_extract）
长尾策略（与需求一致：长尾词精度可放宽）：
  出现次数 < longtail_min_freq 的候选不进入决策，交给译者在上下文中自由处理；
  设置 resolve_longtail: true 可改为也决策（更贵、更一致）。
"""
from __future__ import annotations

import json
import re
from collections import Counter

from ..data import Segment
from ..kb.store import Term
from ..markup import color_spans, plain
from .base import Agent

EXTRACT_SYSTEM = """You extract proper nouns and setting-specific terms from Chinese game text
(Honkai: Star Rail, Amphoreus arc: Greco-Roman flavored world with Titans, Chrysos Heirs, Coreflames).
Return only names/terms a translator must keep consistent (people, places, Titans, factions, items, titles, coined concepts).
Skip ordinary words. Output JSON: {"terms": ["...", "..."]}"""

RESOLVE_SYSTEM = """You are the terminology lead for the English and Japanese localization of Honkai: Star Rail's Amphoreus arc.
For each Chinese term, decide ONE English and ONE Japanese rendering that will be used everywhere.
Principles:
- Follow the naming style of the existing glossary shown (Amphoreus names are Greek/Latin-flavored in English, katakana in Japanese for names; kanji for concepts where natural).
- Japanese is translated from Chinese directly, not via English.
- Names of Titans/places/people: transliterate in the established style; concepts/titles: translate meaningfully.
- Keep it short and natural for UI and dialogue boxes.
If a term already has one language filled, only provide the missing one and keep the existing one unchanged.
Candidates come from quotes/highlights, so some are NOT terms: interjections (喂喂), ordinary words used for emphasis,
or whole phrases/sentences. Return those with "skip": true so translators handle them freely in context.
If a candidate is a real term but is also an everyday word in other contexts (e.g. 记忆 = Remembrance vs. memory), set "strict": false.
Names inside a candidate that already appear in the glossary (e.g. 阿格莱雅 in 阿格莱雅的贵客) must use the glossary rendering.
Output JSON: {"terms": [{"zh": "...", "en": "...", "ja": "...", "type": "person|place|titan|concept|item|title|other", "strict": true, "skip": false, "rationale": "<=15 words"}]}"""


# 名字类术语必须全局一致（strict）；概念/普通词类只作提示，避免把「担忧」之类强制成同一个译法
NAME_TYPES = {"person", "character", "place", "org", "item", "title", "titan", "group"}
_EDGE_PUNCT = "「」『』“”\"'‘’。，、！？!?…—～~：:；;（）() 　"


def _clean(span: str) -> str | None:
    """去掉首尾标点；中间夹着引号（跨引号残片，如「圣城」奥赫玛）或句末标点（整句）的丢弃。"""
    t = span.strip(_EDGE_PUNCT)
    return None if any(c in t for c in "「」『』。！？!?") else t  # 跨引号残片 / 整句


# 常见音译用字（人名 / 地名音译）。和「从已知名字推出的字」取并集：新名字里的字（「庞」「漠」）不一定出现在已知名字里
TRANSLIT_CHARS = set("阿埃艾爱安昂奥巴拜班邦鲍贝本比彼毕庇波伯博布查达戴丹黛德迪狄蒂丁杜多厄俄恩尔法凡菲斐费芬弗伏福盖甘戈"
                     "哥格贡古圭哈海汉赫亨胡华霍基吉加嘉贾杰捷金卡开凯坎康柯科克肯库夸奎昆拉莱赖兰朗劳勒雷蕾里理丽莉利列林琳"
                     "伦罗洛吕律露卢鲁路玛马迈麦曼梅美蒙米密缪莫墨默姆穆纳娜乃奈南内妮尼涅宁纽诺欧帕潘庞佩彭皮珀普奇齐恰乔切"
                     "琴丘萨塞赛桑瑟森沙莎施什史斯索苏塔泰坦汤唐特提图托瓦万旺威韦维温沃乌伍西希锡夏谢辛休修雅亚扬耶伊依因英"
                     "尤约泽扎詹兹忒缇漠刻芙")


def translit_candidates(texts: list[str], names: list[str], min_share: float = 0.6) -> Counter:
    """不带引号 / 颜色的专名候选（2026-11-26 加：「王欧利庞」出现 12 次却从没进过候选）。
    音译用字 = 常见音译字表 ∪ 已知名字里的字中、语料里 ≥ min_share 的出现都落在已知名字内的那些。
    ① 音译字连写 ≥ 3 字；② 昵称：「小 / 阿 / 老」+ 1 个音译字，前后不接汉字。
    扫描前先把已知名字挖掉（避免「翁法罗斯本」这种残片）。噪音（「哈哈哈」）交给 resolve 阶段的 LLM 标 skip。"""
    han = re.compile(r"[\u4e00-\u9fff]")
    tot: Counter = Counter()
    inname: Counter = Counter()
    nm = sorted({n for n in names if len(n) >= 2}, key=len, reverse=True)
    for s in texts:
        tot.update(s)
        for n in nm:
            if n in s:
                inname.update(n * s.count(n))
                s = s.replace(n, "")
    chars = {c for n in nm for c in n if han.match(c) and inname[c] / max(tot[c], 1) >= min_share} | TRANSLIT_CHARS
    cc = "".join(sorted(chars))
    runs = re.compile(f"[{cc}]{{3,}}")
    nick = re.compile(rf"(?<![\u4e00-\u9fff])[小阿老][{cc}](?![\u4e00-\u9fff])")
    out: Counter = Counter()
    for s in texts:
        for n in nm:
            if n in s:
                s = s.replace(n, "\u3000")
        for m in runs.finditer(s):
            out[m.group()] += 1
        for m in nick.finditer(s):
            out[m.group()] += 1
    return out


class TermAgent(Agent):
    role = "terms"

    def candidates(self, segs: list[Segment]) -> Counter:
        corpus = "\n".join(plain(s.text) for s in segs)
        cands: set[str] = set()
        quoted: Counter = Counter()  # 只来自「」引用的候选 → 引用次数
        strong: set[str] = set()  # 上色片段 / 说话人：可信度高的候选
        for s in segs:
            for span in color_spans(s.text):
                span = _clean(plain(span))
                if span and 2 <= len(span) <= 12:
                    cands.add(span)
                    strong.add(span)
            for q in re.findall(r"[「『]([^」』]{2,10})[」』]", s.text):
                q = _clean(q)
                if q and len(q) >= 2:
                    cands.add(q)
                    quoted[q] += 1
            if s.speaker and not self.kb.persona(s.speaker) and s.speaker not in self.kb.terms:
                cands.add(s.speaker)
                strong.add(s.speaker)
        cfg = getattr(getattr(self, "ctx", None), "cfg", None) or {}
        if cfg.get("terms", {}).get("translit_candidates", True):
            names = [z for z, t in self.kb.terms.items() if t.type in NAME_TYPES]
            for w in sorted(translit_candidates([plain(s.text) for s in segs], names)):
                cands.add(w)
                strong.add(w)
        known_full = {z for z, t in self.kb.terms.items() if t.en and t.ja}
        # 按词排序再建表：set 的迭代顺序随 PYTHONHASHSEED 变化，会让分批/提示词每次不同 → 缓存全部失效
        freq = Counter({c: corpus.count(c) or 1 for c in sorted(cands)
                        if c not in known_full and c not in self.kb.ordinary})
        # 引号里的短词（≤2 字）如果 3/4 以上的出现都不带引号，多半是加引号强调的普通词（「出发」「未知」），不作为术语
        self.quoted_common = [c for c in freq if c not in strong and len(c) <= 2 and quoted[c] * 4 < freq[c]]
        for c in self.quoted_common:
            del freq[c]
        # KB 中已出现在语料里、但缺某语言译名的条目也要补全
        for z, t in self.kb.terms.items():
            if (not t.en or not t.ja) and z in corpus:
                freq[z] = corpus.count(z)
        return freq

    async def llm_extract(self, chunks: list[list[Segment]], batch_lines: int = 120) -> set[str]:
        lines = [plain(s.text) for ch in chunks for s in ch]
        found: set[str] = set()
        for i in range(0, len(lines), batch_lines):
            out = await self.ask(EXTRACT_SYSTEM, "\n".join(lines[i : i + batch_lines]), meta={}, max_tokens=800)
            found |= {t for t in out.get("terms", []) if isinstance(t, str) and 2 <= len(t) <= 12}
        return found

    def _contexts(self, term: str, segs: list[Segment], k: int = 3) -> list[str]:
        out = []
        for s in segs:
            p = plain(s.text)
            if term in p:
                out.append(f"{s.speaker or '?'}: {p[:80]}")
                if len(out) >= k:
                    break
        return out

    async def resolve(self, segs: list[Segment], chunks: list[list[Segment]]) -> list[Term]:
        cfg = self.ctx.cfg.get("terms", {})
        freq = self.candidates(segs)
        if cfg.get("llm_extract", False):
            corpus = "\n".join(plain(s.text) for s in segs)
            for t in sorted(await self.llm_extract(chunks)):
                if t not in self.kb.terms:
                    freq[t] = max(freq[t], corpus.count(t))
        min_f = 1 if cfg.get("resolve_longtail", False) else cfg.get("longtail_min_freq", 2)
        todo = [z for z, n in sorted(freq.items(), key=lambda x: (-x[1], x[0])) if n >= min_f]  # 确定性顺序
        skipped = [z for z, n in freq.items() if n < min_f] + getattr(self, "quoted_common", [])

        # 风格示例：已有的同层高可信条目，让新词风格对齐
        examples = [t for t in self.kb.terms.values() if t.layer == "L2" and t.en and t.ja][:25]
        ex_block = "\n".join(f"{t.zh} => EN: {t.en} | JA: {t.ja} ({t.type})" for t in examples)

        added: list[Term] = []
        batch = cfg.get("batch_size", 25)
        for i in range(0, len(todo), batch):
            part = todo[i : i + batch]
            items = []
            for z in part:
                t = self.kb.terms.get(z)
                items.append({"zh": z, "en": t.en if t else None, "ja": t.ja if t else None,
                              "freq": freq[z], "contexts": self._contexts(z, segs)})
            user = (f"Existing glossary (style reference):\n{ex_block}\n\n"
                    f"Lore:\n{self.kb.render_lore()}\n\nTerms to decide:\n{chr(10).join(json.dumps(x, ensure_ascii=False) for x in items)}")
            try:
                out = await self.ask(RESOLVE_SYSTEM, user, meta={"candidates": part}, max_tokens=3000)
            except Exception as e:  # noqa: BLE001 —— 术语批失败则这批交给译者自由处理
                print(f"[terms] batch {i // batch} failed, skipped: {e}")
                continue
            for r in out.get("terms", []):
                z = r.get("zh")
                if z not in part:
                    continue
                if r.get("skip") and z not in self.kb.terms:  # 普通词/感叹词/整句：不进表，交给译者
                    skipped.append(z)
                    continue
                existing = self.kb.terms.get(z)
                if existing:  # 只补缺的语言，不改已有译名
                    for lang in ("en", "ja"):
                        if not existing.target(lang) and r.get(lang):
                            setattr(existing, lang, r[lang])
                    existing.freq = freq[z]
                    added.append(existing)
                else:
                    t = Term(zh=z, en=r.get("en"), ja=r.get("ja"), type=r.get("type", "other"),
                             note=r.get("rationale", ""), status="provisional", layer="run", freq=freq[z],
                             strict=r.get("strict", True) is not False and r.get("type", "other") in NAME_TYPES)
                    self.kb.add_term(t)
                    added.append(t)
        self.kb._matcher = None
        self.longtail_skipped = skipped
        return added
