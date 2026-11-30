"""游戏富文本/占位符保护。

崩铁文本中常见：
  <color=#ffb7a2>…</color>  <i>…</i>  <u>…</u>  <unbreak>…</unbreak>   成对标签，内部要翻译
  {NICKNAME}  {TEXTJOIN#54}  #1[i]  #2[f1]%  \\n                         原子占位符，原样保留
  {M#他}{F#她}                                                           性别分支，两支都要翻
  {RUBY_B#注音}正文{RUBY_E#}                                             注音，英文可丢弃

做法：送进 LLM 前替换为不会被分词打碎、模型也很少自行改写的 ⟦…⟧ 标记；
回来后校验标记集合一致，再还原。校验失败 = MQM 的 critical（会导致游戏内渲染错误）。
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

_ATOMIC = re.compile(r"\{NICKNAME\}|\{TEXTJOIN#\d+\}|#\d+\[[a-z]\d*\]%?|\\n|\{LAYOUT_[A-Z]+#[^}]*\}")
_PAIR_OPEN = re.compile(r"<(color=#[0-9a-fA-F]{6,8}|i|b|u|unbreak|size=\d+)>")
_PAIR_CLOSE = re.compile(r"</(color|i|b|u|unbreak|size)>")
_GENDER = re.compile(r"\{M#([^}]*)\}\{F#([^}]*)\}")
_RUBY = re.compile(r"\{RUBY_B#([^}]*)\}(.*?)\{RUBY_E#\}")

# 性别分支的放行规则（2026-11-25 用户决定：按官方语音的做法，开拓者台词可以按男女分两种说法）：
#   ① 说话人是开拓者，或者是对话选项（选项就是玩家=开拓者说的话；官方 JA 语音本来就有 _m/_f 两版）
#   ② 原文有「他/她」：wiki 把游戏里的 {M#他}{F#她} 压平成了斜杠，指的是开拓者（「暖男/暖女」多为选项，由 ① 覆盖）
# 其他情况下原文没有的分支仍是 critical（游戏里会多出一个分支）。内容完全相同的两支一律合并成一句。
TRAILBLAZER = frozenset({"开拓者"})
_SLASH_GENDER = re.compile(r"[他她][/／][他她]")


def gender_allowed(src: str, speaker: str | None = None, kind: str | None = None) -> bool:
    """译文里可以出现原文没有的 {M#}{F#} 分支吗。"""
    return (speaker or "") in TRAILBLAZER or kind == "option" or bool(_SLASH_GENDER.search(src or ""))


def merge_identical_gender(text: str) -> str:
    """{M#x}{F#x} → x（两支一样就没有分支的必要）。"""
    return _GENDER.sub(lambda m: m.group(1) if m.group(1) == m.group(2) else m.group(0), text)


@dataclass
class Protected:
    text: str
    atoms: dict[str, str] = field(default_factory=dict)  # ⟦P1⟧ -> 原文
    tags: dict[str, tuple[str, str]] = field(default_factory=dict)  # T1 -> (open, close)
    droppable: set[str] = field(default_factory=set)

    def required_tokens(self) -> Counter:
        toks = re.findall(r"⟦/?[PT]\d+⟧", self.text)
        return Counter(t for t in toks if t not in self.droppable)


def protect(src: str) -> Protected:
    p = Protected(text=src)
    t = src

    def atom(m):
        k = f"⟦P{len(p.atoms) + 1}⟧"
        p.atoms[k] = m.group(0)
        return k

    t = _ATOMIC.sub(atom, t)
    t = _GENDER.sub(lambda m: f"⟦M:{m.group(1)}⟧⟦F:{m.group(2)}⟧", t)
    t = _RUBY.sub(lambda m: f"⟦R:{m.group(1)}⟧{m.group(2)}⟦/R⟧", t)

    # 成对标签：用栈配对
    out, stack, i = [], [], 0
    pattern = re.compile(_PAIR_OPEN.pattern + "|" + _PAIR_CLOSE.pattern)
    for m in pattern.finditer(t):
        out.append(t[i : m.start()])
        if m.group(0).startswith("</"):
            if stack:
                k, open_tag = stack.pop()
                p.tags[k] = (open_tag, m.group(0))
                out.append(f"⟦/{k}⟧")
            else:  # 孤立闭合标签，当原子处理
                k = f"⟦P{len(p.atoms) + 1}⟧"
                p.atoms[k] = m.group(0)
                out.append(k)
        else:
            k = f"T{len(p.tags) + len(stack) + 1}"
            stack.append((k, m.group(0)))
            out.append(f"⟦{k}⟧")
        i = m.end()
    out.append(t[i:])
    for k, open_tag in stack:  # 未闭合
        p.tags[k] = (open_tag, "")
    p.text = "".join(out)
    return p


def validate(p: Protected, translated: str, allow_gender: bool = False) -> list[str]:
    """返回问题列表；空列表表示占位符结构完好。allow_gender = gender_allowed(...)：可以多出性别分支。"""
    problems = []
    got = Counter(t for t in re.findall(r"⟦/?[PT]\d+⟧", translated))
    need = p.required_tokens()
    for tok, n in need.items():
        if got[tok] != n:
            problems.append(f"placeholder {tok}: expected {n}, got {got[tok]}")
    for tok in got:
        if tok not in need:
            problems.append(f"unexpected placeholder {tok}")
    nm, nf, need_m = translated.count("⟦M:"), translated.count("⟦F:"), p.text.count("⟦M:")
    if nm != nf or (nm < need_m if allow_gender else nm != need_m):
        problems.append("gender branch {M#}{F#} count mismatch")
    # 模型自己写出原始游戏标签（如原文「暖男/暖女」被改写成 {M#…}{F#…}）：原文没有的结构，游戏里会变成多余分支
    # 两支相同的会在 restore 里合并，不算问题；放行时完整的 {M#…}{F#…} 也不算
    t = merge_identical_gender(translated)
    if allow_gender:
        t = _GENDER.sub("", t)
    raw = _RAW_MARKUP.findall(t)
    if raw:
        problems.append(f"raw game markup not in source: {''.join(raw)[:40]}")
    return problems


# 保护后的文本里不应再出现任何原始游戏标签（原文里的都已换成 ⟦…⟧）
_RAW_MARKUP = re.compile(r"\{[MF]#|\{RUBY_[BE]#|\{NICKNAME\}|\{TEXTJOIN#|</?(?:color|i|b|u|unbreak|size)\b")


def restore(p: Protected, translated: str, lang: str) -> str:
    t = translated
    for k, v in p.atoms.items():
        t = t.replace(k, v)
    for k, (o, c) in p.tags.items():
        t = t.replace(f"⟦{k}⟧", o).replace(f"⟦/{k}⟧", c)
    t = re.sub(r"⟦M:([^⟧]*)⟧\s*⟦F:([^⟧]*)⟧", r"{M#\1}{F#\2}", t)
    if lang == "ja":
        t = re.sub(r"⟦R:([^⟧]*)⟧(.*?)⟦/R⟧", r"{RUBY_B#\1}\2{RUBY_E#}", t)
    else:  # 英文不用注音，保留正文
        t = re.sub(r"⟦R:[^⟧]*⟧(.*?)⟦/R⟧", r"\1", t)
    if "⟦M:" not in p.text:  # 原文没有分支时，译文里两支相同的分支合并成一句（原文有分支则保持数量）
        t = merge_identical_gender(t)
    return t


_PROT_GENDER = re.compile(r"⟦M:([^⟧]*)⟧\s*⟦F:([^⟧]*)⟧")
_PROT_RUBY = re.compile(r"⟦R:[^⟧]*⟧(.*?)⟦/R⟧")
_PROT_ATOM = re.compile(r"⟦P\d+⟧")
_PROT_TAG = re.compile(r"⟦/?T\d+⟧")


class ProtectedText(str):
    """显式形态标记：已替换为 ⟦…⟧ 占位符的保护态文本（仅 Translator / Editor / validate 使用）。"""


class FinalText(str):
    """显式形态标记：已还原游戏标记并套用口癖音变的最终态文本（规则 QA / Reviewer / Judge / 落盘统一使用）。"""


def plain(text: str) -> str:
    """去掉所有标记（同时兼容原始游戏标记与 ⟦…⟧ 保护态标记），供术语匹配 / 计数 / chrF 使用。"""
    t = _PROT_GENDER.sub(r"\1", text)
    t = _PROT_RUBY.sub(r"\1", t)
    t = _PROT_ATOM.sub(" ", t)
    t = _PROT_TAG.sub("", t)
    t = _GENDER.sub(r"\1", t)
    t = _RUBY.sub(r"\2", t)
    t = _ATOMIC.sub(" ", t)
    t = _PAIR_OPEN.sub("", t)
    t = _PAIR_CLOSE.sub("", t)
    return t


def finalize_text(p: Protected, protected_out: str, speaker: str | None, lang: str, kb,
                  apply_voice_flag: bool = True) -> FinalText:
    """统一出口（B1 + B2）：保护态 → 还原原始标记 →（可选）确定性口癖音变 → FinalText。"""
    from .voice import apply_voice
    txt = restore(p, protected_out, lang)
    if apply_voice_flag:
        txt = apply_voice(txt, speaker, lang, kb)
    return FinalText(txt)


def color_spans(text: str) -> list[str]:
    """<color> 内的文本 —— 游戏会给关键术语上色，是很强的术语候选信号。"""
    return re.findall(r"<color=#[0-9a-fA-F]{6,8}>(.*?)</color>", text)


def reprotect(p: Protected, text: str) -> str:
    """把已还原的译文重新换成 p（原文）的 ⟦…⟧ 编号，供修订环节使用（omt fix）。
    按值配对：译文里的每个占位符 / 成对标签对应原文里同值的那个（按出现顺序）；对不上的保留原样（校验会报出来）。"""
    q = protect(text)
    free_atoms: dict[str, list[str]] = {}
    for k, v in p.atoms.items():
        free_atoms.setdefault(v, []).append(k)
    free_tags: dict[tuple, list[str]] = {}
    for k, oc in p.tags.items():
        free_tags.setdefault(oc, []).append(k)
    ren: dict[str, str] = {}
    for k, v in q.atoms.items():
        ren[k] = free_atoms[v].pop(0) if free_atoms.get(v) else v
    for k, oc in q.tags.items():
        if free_tags.get(oc):
            sk = free_tags[oc].pop(0)
            ren[f"⟦{k}⟧"], ren[f"⟦/{k}⟧"] = f"⟦{sk}⟧", f"⟦/{sk}⟧"
        else:
            ren[f"⟦{k}⟧"], ren[f"⟦/{k}⟧"] = oc[0], oc[1]
    return re.sub(r"⟦/?[PT]\d+⟧", lambda m: ren.get(m.group(0), m.group(0)), q.text)
