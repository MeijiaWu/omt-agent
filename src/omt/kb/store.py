"""分层知识库。

L0 style      每种目标语言的译法规则（标点、敬语、音译策略、禁用表达…）
L1 universe   跨版本稳定术语：命途、星神、列车组、势力 —— 可从旧版本官方平行语料挖掘
L2 region     翁法罗斯专属：地名、泰坦、黄金裔、组织、概念 + 简短设定说明
L3 characters 角色卡：中英日名、口吻、日语一人称/句尾、称呼他人的方式
L4 scene      运行时生成：场景摘要 + 翻译记忆（TM），见 agents/context.py

冲突裁决：同一个中文键出现多次时，按 (status, layer) 取最高。
  status: curated(人工确认) > mined(官方语料挖掘) > seed(模型记忆，未核验) > provisional(agent 新造)
  layer : L2 > L1（越具体越优先）
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict
from pathlib import Path

import yaml
from pydantic import ConfigDict, Field, StrictBool
from pydantic.dataclasses import dataclass as pydantic_dataclass

from .matcher import TermMatcher

STATUS_RANK = {"curated": 4, "mined": 3, "seed": 2, "provisional": 1}
LAYER_RANK = {"L1": 1, "L2": 2, "run": 0}


@pydantic_dataclass(config=ConfigDict(extra="forbid"))
class Term:
    zh: str
    en: str | None = None
    ja: str | None = None
    type: str = "term"
    note: str = ""  # 进提示词：给译者的用法说明（含义、大小写、不要写成什么）
    evidence: str = ""  # 只给人看：出处、官方台词次数、核对日期、历史错误。永远不进提示词
    status: str = "seed"
    layer: str = "L1"
    aliases_zh: list[str] = Field(default_factory=list)
    freq: int = 0  # 在待译语料中的出现次数（预扫描时填充）
    strict: StrictBool = True  # False = 同形普通词（如“记忆”），QA 不做硬性术语检查
    # 官方也用的其他译法（简称、称呼等，如 悬锋城 → Kremnos）：规则 QA 遇到也算对；翻译仍优先用主译法
    en_alt: list[str] = Field(default_factory=list)
    ja_alt: list[str] = Field(default_factory=list)

    def rank(self) -> tuple[int, int]:
        return STATUS_RANK.get(self.status, 0), LAYER_RANK.get(self.layer, 0)

    def target(self, lang: str) -> str | None:
        return getattr(self, lang, None)

    def targets(self, lang: str) -> list[str]:
        """主译法 + 可接受的其他译法（规则 QA 用）。"""
        main = self.target(lang)
        return ([main] if main else []) + [a for a in getattr(self, f"{lang}_alt", []) or [] if a and a != main]


@pydantic_dataclass(config=ConfigDict(extra="forbid"))
class Character:
    zh: str
    en: str | None = None
    ja: str | None = None
    aliases_zh: list[str] = Field(default_factory=list)
    voice: dict[str, str] = Field(default_factory=dict)  # lang -> 口吻说明
    register: dict[str, str] = Field(default_factory=dict)  # lang -> 纯语域短标签（双轨审计轨道 B 专用，不含一人称/口癖/原句）
    note: str = ""
    status: str = "seed"  # curated = 已按官方核对
    ja_first_person: str | None = None  # 已核实的日语一人称；规则 QA 据此检查（"要確認"/None = 不检查）
    ja_addresses_trailblazer: str | None = None
    # 这个角色的日语里一定是错的写法（正则；先在官方台词上验证 0 误报再加）。规则 QA 命中 = character_voice major
    ja_bad_patterns: list[str] = Field(default_factory=list)
    # 机械的口癖音变，输出时确定性套用（omt/voice.py）：{し: ち}；ja_kana_keep = 不替换的词
    ja_kana_map: dict[str, str] = Field(default_factory=dict)
    ja_kana_keep: list[str] = Field(default_factory=list)
    en_alt: list[str] = Field(default_factory=list)
    ja_alt: list[str] = Field(default_factory=list)
    source: str = ""

    def first_person(self) -> list[str]:
        """可用于 QA 的一人称列表（"僕/俺" 这种写法 = 场合不同会切换，都算对）。"""
        fp = self.ja_first_person or ""
        if not fp or "確認" in fp:
            return []
        return [x.strip() for x in fp.replace("、", "/").split("/") if x.strip()]


class KnowledgeBase:
    def __init__(self) -> None:
        self.style: dict[str, dict] = {}
        self.terms: dict[str, Term] = {}
        self.characters: dict[str, Character] = {}
        self.lore: list[str] = []
        self.ordinary: set[str] = set()  # 复核过、确认不是术语的普通词：TermAgent 直接跳过
        # 含术语字样的普通词（如「迷迷糊糊」含「迷迷」）：放进匹配器参与最长匹配，但本身不是术语 → 挡住误匹配
        self.not_terms: set[str] = set()
        self._matcher: TermMatcher | None = None
        self._alias: dict[str, str] = {}
        self.sources: dict[str, str] = {}  # 实际加载的文件 → sha256（评测口径指纹用）

    def _read(self, f: Path, label: str) -> str:
        text = f.read_text(encoding="utf-8")
        self.sources[label] = hashlib.sha256(text.encode()).hexdigest()[:16]
        return text

    def fingerprint(self) -> dict:
        """KB + 角色卡的指纹。每次运行自己的 glossary_run.yaml 单独列出：两次运行本来就不同，不算口径差异。"""
        base = {k: v for k, v in self.sources.items() if not k.endswith("glossary_run.yaml")}
        h = hashlib.sha256("\n".join(f"{k}={v}" for k, v in sorted(base.items())).encode()).hexdigest()[:16]
        return {"kb": h, "run_glossary": {k: v for k, v in self.sources.items() if k not in base} or None}

    # ---------- 加载 ----------
    @classmethod
    def load(cls, kb_dir: str | Path, extra_glossaries: list[str | Path] = (),
             exclude: list[str] = ()) -> "KnowledgeBase":
        """exclude: 跳过的 KB 文件名（如 amphoreus_official.yaml），用于不带官方 3.x 译名的对照实验。"""
        kb, root = cls(), Path(kb_dir)
        skip = set(exclude)
        for f in sorted((root / "L0_style").glob("*.yaml")):
            kb.style[f.stem] = yaml.safe_load(kb._read(f, f"L0_style/{f.name}")) or {}
        for layer in ("L1", "L2"):
            d = next(root.glob(f"{layer}_*"), None)
            for f in sorted(d.glob("*.yaml")) if d else []:
                if f.name in skip:
                    continue
                doc = yaml.safe_load(kb._read(f, f"{d.name}/{f.name}")) or {}
                kb.lore += doc.get("lore", [])
                kb.ordinary |= set(doc.get("ordinary", []))
                kb.not_terms |= set(doc.get("not_terms", []))
                kb._matcher = None
                for t in doc.get("terms", []):
                    kb.add_term(Term(layer=layer, **t))
        for f in sorted((root / "L3_characters").glob("*.yaml")):
            for c in yaml.safe_load(kb._read(f, f"L3_characters/{f.name}")) or []:
                ch = Character(**c)
                kb.characters[ch.zh] = ch
                # 角色名也是术语（B6：一并透传 en_alt / ja_alt）
                kb.add_term(Term(zh=ch.zh, en=ch.en, ja=ch.ja, type="character", layer="L2",
                                 status=c.get("status", "seed"), aliases_zh=ch.aliases_zh,
                                 en_alt=list(ch.en_alt), ja_alt=list(ch.ja_alt)))
        for g in extra_glossaries:
            kb.load_glossary_file(g)
        return kb

    def load_glossary_file(self, path: str | Path, layer: str = "L1") -> None:
        p = Path(path)
        if not p.exists():
            return
        doc = yaml.safe_load(self._read(p, f"glossary/{p.name}")) or {}
        for t in doc.get("terms", []):
            t.setdefault("layer", layer)
            self.add_term(Term(**t))

    # ---------- 写入 ----------
    def add_term(self, t: Term) -> bool:
        """按优先级合并；高优先级条目的空字段可由低优先级补全。返回是否改变了生效译名。"""
        old = self.terms.get(t.zh)
        changed = True
        if old is not None:  # 其他译法取并集：只影响「算不算对」，不影响主译法的优先级
            for lang in ("en", "ja"):
                k = f"{lang}_alt"
                setattr(t, k, list(dict.fromkeys((getattr(t, k) or []) + (getattr(old, k) or []))))
                setattr(old, k, list(getattr(t, k)))
        if old is None:
            self.terms[t.zh] = t
        elif t.rank() > old.rank():
            for lang in ("en", "ja"):
                if not t.target(lang) and old.target(lang):
                    setattr(t, lang, old.target(lang))
            t.freq = max(t.freq, old.freq)
            self.terms[t.zh] = t
        else:
            changed = False
            for lang in ("en", "ja"):
                if not old.target(lang) and t.target(lang):
                    setattr(old, lang, t.target(lang))
                    changed = True
        for a in t.aliases_zh:
            self._alias[a] = t.zh
        self._matcher = None
        return changed

    # ---------- 查询 ----------
    @property
    def matcher(self) -> TermMatcher:
        if self._matcher is None:
            self._matcher = TermMatcher(list(self.terms) + list(self._alias) + sorted(self.not_terms))
        return self._matcher

    def lookup(self, text: str) -> list[Term]:
        seen, out = set(), []
        for _, _, k in self.matcher.find(text):
            key = self._alias.get(k, k)
            if key not in seen and key in self.terms:
                seen.add(key)
                out.append(self.terms[key])
        return out

    def persona(self, speaker: str | None) -> Character | None:
        if not speaker:
            return None
        if speaker in self.characters:
            return self.characters[speaker]
        for c in self.characters.values():
            if speaker in c.aliases_zh:
                return c
        return None

    # ---------- 渲染进 prompt ----------
    def render_style(self, lang: str) -> str:
        s = self.style.get(lang, {})
        lines = [f"# Translation rules for {s.get('language', lang)}"]
        for sec, items in s.items():
            if isinstance(items, list):
                lines.append(f"## {sec}")
                lines += [f"- {x}" for x in items]
        return "\n".join(lines)

    def render_lore(self) -> str:
        return "\n".join(f"- {x}" for x in self.lore)

    @staticmethod
    def render_glossary(terms: list[Term], lang: str) -> str:
        rows = []
        for t in terms:
            tgt = t.target(lang)
            if tgt:
                flag = "" if t.status in ("curated", "mined") else " (tentative)"
                alts = t.targets(lang)[1:]
                also = f"  (also acceptable: {' / '.join(alts)})" if alts else ""
                rows.append(f"{t.zh} => {tgt}{flag}{also}" + (f"  # {t.note}" if t.note else ""))
        return "\n".join(rows) if rows else "(none)"

    @staticmethod
    def render_glossary_bare(terms: list[Term], lang: str) -> str:
        """双轨审计轨道 B（judge）专用：仅输出裸译名映射（zh => tgt / alt），不含 note 和 status。"""
        rows = []
        for t in terms:
            tgt = t.target(lang)
            if tgt:
                alts = t.targets(lang)[1:]
                also = f" / {' / '.join(alts)}" if alts else ""
                rows.append(f"{t.zh} => {tgt}{also}")
        return "\n".join(rows) if rows else "(none)"

    def render_register_tags(self, speakers: list[str], lang: str) -> str:
        """双轨审计轨道 B（judge）专用：仅输出极简语域标签，不含一人称、口癖规则和引用原句。"""
        import re
        rows = []
        for sp in dict.fromkeys(s for s in speakers if s):
            c = self.persona(sp)
            if not c:
                continue
            tag = (c.register or {}).get(lang, "").strip()
            if not tag:
                # 兜底：清洗 voice，去掉「…」/（…）及含一人称/口癖/要確認的分句
                raw = (c.voice or {}).get(lang, "")
                raw = re.sub(r"[「『][^」』]*[」』]|（[^）]*）|\([^)]*\)", "", raw)
                parts = [p.strip() for p in re.split(r"[。；;]", raw) if p.strip()]
                clean = [p for p in parts if not any(w in p for w in ("一人称", "二人称", "口癖", "舌足らず", "要確認", "語尾", "→"))]
                tag = clean[0][:40] if clean else ""
            if tag:
                rows.append(f"- {sp} ({getattr(c, lang) or sp}): {tag}")
        return "\n".join(rows) if rows else "(no register info)"

    def render_personas(self, speakers: list[str], lang: str) -> str:
        rows = []
        for sp in dict.fromkeys(s for s in speakers if s):
            c = self.persona(sp)
            if c:
                extra = ""
                if lang == "ja" and c.first_person():
                    extra = f" 一人称「{'/'.join(c.first_person())}」"
                    if c.ja_addresses_trailblazer and "確認" not in c.ja_addresses_trailblazer:
                        extra += f"、開拓者の呼び方「{c.ja_addresses_trailblazer}」"
                rows.append(f"- {sp} ({getattr(c, lang) or sp}): {c.voice.get(lang, '')}{extra}")
        return "\n".join(rows) if rows else "(no persona info)"

    def dump_terms(self, path: str | Path, terms: list[Term] | None = None,
                   statuses: tuple[str, ...] = ("provisional",)) -> int:
        """写出本次运行决策/补全的术语，供人工复核后升级为 curated。"""
        pool = terms if terms is not None else [t for t in self.terms.values() if t.status in statuses]
        # 注意不能写成 v not in (None, "", [], 0)：False == 0，会把 strict: false 丢掉，读回来就变成 strict
        rows = [{k: v for k, v in asdict(t).items()
                 if v is not None and v != "" and v != [] and not (k == "freq" and v == 0)} for t in pool]
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(yaml.safe_dump({"terms": rows}, allow_unicode=True, sort_keys=False), encoding="utf-8")
        return len(rows)
