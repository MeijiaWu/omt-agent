"""确定性 QA：零 token 成本，在 LLM 评审之前先跑，抓住可机械判定的错误。"""
from __future__ import annotations

import re
from collections import Counter, defaultdict

from ..kb.store import KnowledgeBase
from ..markup import Protected, gender_allowed, plain, validate
from .mqm import MQMError
from .release import markup_problems

_HAN = re.compile(r"[一-鿿]")
_HAN_RUN = re.compile(r"[一-鿿]+")
_KANA = re.compile(r"[ぁ-ゟ゠-ヿ]")
# 简体专用字：日文里不会出现，出现即说明中文残留
_SIMP_ONLY = set("们这说么吗为过还对让给问东车门时间书见现发经实样边头该吧呢啊别从哪谁")
# 日文里不会出现的中文词（用官方 JA 台词 69k 行核对过：一次都没出现）。只含日文也用的字（是/以/后…），上面的简体字集抓不到
_ZH_WORDS = re.compile("意思是|就是|但是|可是|不是|只是|还是|以后|之后|然后|后来|最后|背后|的话|什么|怎么|这个|那个|一个|"
                       "我的|你的|他的|她的|我们|他们|没有|知道|现在|已经|因为|如果|虽然|不过|而且|也是|都是|的时候|于是|按理")
# 官方 JA 里出现过、但不在 cp932 里的汉字（异体字），不算中文残留
_JA_NON_CP932_OK = set("吞繫僾雩噓嚙俱浥粼瘦珧")


def _non_ja_han(txt: str) -> list[str]:
    """cp932（JIS 汉字 + 扩展）编不了的汉字 = 基本是简体字（你/码/时/举/飨…）。官方 JA 69k 行里只有 37 行误报，已加白名单。"""
    out = []
    for c in _HAN.findall(txt):
        if c in _JA_NON_CP932_OK:
            continue
        try:
            c.encode("cp932")
        except UnicodeEncodeError:
            out.append(c)
    return out


def _speaker_prefix_added(src: str, out: str, kb: KnowledgeBase) -> str | None:
    """译文开头多了「说话人：」（Phainon: …），原文没有 → 返回多出的名字。只认知识库里的角色名，避免把「注意：」当成名字。"""
    if re.match(r"^\s*[^\s：:，。！？]{1,16}\s*[：:]", src or ""):
        return None
    m = re.match(r"^\s*([^:：\n]{1,24}?)\s*[:：]\s*\S", out or "")
    if not m:
        return None
    name = m.group(1).strip()
    for c in kb.characters.values():
        if name in {c.zh, c.en, c.ja, *c.aliases_zh} - {None, ""}:
            return name
    return None


_FW_PUNCT = re.compile(r"[，。！？：；「」『』【】（）]")
# 不含「我」：日语里多是「我慢」「我々」这类词，按一人称计数会误报
JA_FIRST_PERSON = ["わたくし", "あたし", "わたし", "アタシ", "ワタシ", "あたち", "ウチ", "ボク", "僕", "俺", "オレ", "私", "妾"]


def _term_present(target: str, out: str, lang: str) -> bool:
    if lang == "en":
        # 词首要在单词边界（"De" 不能算在 "Mydei" 里）；词尾宽松（复数、Kremnos→Kremnoan）；≤3 个字母的短词要整词
        tail = r"(?:s|es|'s)?(?![A-Za-z])" if len(target) <= 3 else ""
        return any(re.search(r"(?<![A-Za-z])" + re.escape(t) + tail, out, re.I)
                   for t in {target, target.rstrip("s")} if t)
    return target in out


def _first_persons(txt: str) -> list[str]:
    found = []
    for fp in JA_FIRST_PERSON:  # 长的在前，避免「わたくし」里再数出「わたし」
        # 片假名的一人称后面紧跟片假名 = 专名的一部分（「オレイポン」里的オレ），不算
        pat = re.escape(fp) + ("(?![゠-ヿ])" if re.fullmatch(r"[゠-ヿ]+", fp) else "")
        if re.search(pat, txt):
            found.append(fp)
            txt = re.sub(pat, "", txt)
    return found


def check_segment(seg_id: str, src: str, out: str, lang: str, kb: KnowledgeBase,
                  prot: Protected | None = None, speaker: str | None = None,
                  kind: str | None = None) -> list[MQMError]:
    errs: list[MQMError] = []
    E = lambda c, s, span="", note="": errs.append(MQMError(seg_id, lang, c, s, span, note))  # noqa: E731
    if not out.strip():
        E("accuracy/omission", "critical", note="empty output")
        return errs
    if prot is not None:
        for p in validate(prot, out, gender_allowed(src, speaker, kind)):
            E("markup", "critical", note=p)
    else:
        for p in markup_problems(src, out, lang, speaker, kind):
            E("markup", "critical", note=p)

    po, ps = plain(out), plain(src)
    me = kb.persona(speaker) if speaker else None
    own = {me.zh, *getattr(me, "aliases_zh", [])} if me else set()
    for t in kb.lookup(ps):
        tgt = t.target(lang)
        if t.zh in own and not (lang == "ja" and t.zh in po and t.zh != tgt):
            # 说话人用自己的名字自称（缇安「缇安知道…」）：官方 JA 改成一人称（ボク）、EN 常直接省略 → 不按术语查
            # 但把中文名原样留在 JA 里（「僕は…の白厄だ」）仍然算错
            continue
        if t.strict and tgt and not any(_term_present(x, po, lang) for x in t.targets(lang)):
            # 一致性优先：无论条目来源，偏离术语表都是 major（会被修订环节纠正）；官方的其他译法（en_alt/ja_alt）也算对
            E("terminology/wrong_term", "major", t.zh, f"expected '{tgt}'")

    added = _speaker_prefix_added(ps, po, kb)
    if added:
        E("accuracy/addition", "major", added, f"speaker name '{added}:' added at line start; the source has none, remove it")

    if lang == "en":
        han = _HAN.findall(po)
        if han:
            E("accuracy/untranslated", "major", "".join(han)[:20])
        if _FW_PUNCT.search(po):
            E("fluency/punctuation", "minor", note="full-width punctuation in English")
        ratio = len(po) / max(len(ps), 1)
        if ratio > 4.5 and len(ps) > 6:
            E("style/length", "minor", note=f"length ratio {ratio:.1f}")
    else:
        # 原文照抄：只在含简体专用字或较长（≥6 个汉字）时才算——「人工呼吸？」「三十。」在日语里本来就对
        if po.strip() == ps.strip() and (any(c in _SIMP_ONLY for c in ps) or len(_HAN.findall(ps)) >= 6):
            E("accuracy/untranslated", "critical", po[:20], "output is the Chinese source copied verbatim; translate it")
        else:
            # 报告包含简体专用字的整段连续汉字（如「对吧」而不是「对」），修订时指向更明确
            runs = [r for r in _HAN_RUN.findall(po) if any(c in _SIMP_ONLY for c in r)]
            # 补充：cp932 外的简体字（你/码/时…）、只用日文也有的字组成的中文词（意思是/以后…）、全角逗号「，」（日文用「、」）
            bad = _non_ja_han(po)
            runs += [r for r in _HAN_RUN.findall(po) if r not in runs and (any(c in bad for c in r) or _ZH_WORDS.search(r))]
            if "，" in po:
                runs.append("，")
            # 照抄的中文拟声 / 叠词（桀桀桀、来来来）：同一个汉字连写 3 次且原文里也有。
            # 只看原文里有的：官方日文里的「運運運運…」是故障字特效，不算
            runs += [m.group() for m in re.finditer(r"([一-鿿])\1\1", po) if m.group() in ps and m.group() not in runs]
            if runs:
                # 整句/大半句中文残留升级 critical：残留汉字 >= 4 且占正文（去标点空白）>= 50%
                res_han = sum(len(_HAN.findall(r)) for r in runs)
                body_len = len(re.sub(r"[\s，。！？、…—「」『』【】（）,.!?\"'\-]", "", po))
                sev = "critical" if (res_han >= 4 and body_len > 0 and res_han / body_len >= 0.5) else "major"
                E("accuracy/untranslated", sev, "、".join(runs)[:20],
                  f"Chinese left in Japanese: rewrite {'、'.join(runs)[:20]} in Japanese")
            # 无假名且有 ≥8 个连续汉字才算（「勇気、栄光、理性……」这种名词罗列是正常日语）；
            # 需含 ≥4 种不同汉字以排除故障字特效（「運運運運…」「██異常異常…」），满足条件时升 critical
            elif not _KANA.search(po):
                han_runs = _HAN_RUN.findall(po)
                longest = max(han_runs, key=len, default="")
                if len(longest) >= 8 and len(set(longest)) >= 4:
                    E("accuracy/untranslated", "critical", po[:20], "no kana at all: looks like untranslated Chinese")
        c = kb.persona(speaker)
        allowed = c.first_person() if c and c.status == "curated" else []
        if allowed:  # 角色卡上有已核实的一人称 → 用错算 major（玩家最敏感）
            wrong = [fp for fp in _first_persons(po) if fp not in allowed and fp not in ps]
            if wrong:
                E("character_voice", "major", wrong[0], f"first person should be {'/'.join(allowed)}")
            # 复数自称跟着单数走：一人称是 俺/僕/あたし 等的角色说「我々/我ら」判定为口吻错误
            elif not any(fp in ("私", "わたくし", "ワタシ") for fp in allowed):
                plural = next((w for w in ("我々", "我ら") if w in po), None)
                if plural:
                    E("character_voice", "major", plural, f"use {allowed[0].split('/')[0]}たち, not {plural}")
        for bp in (c.ja_bad_patterns if c else []):
            m = re.search(bp, po)
            if m:
                E("character_voice", "major", m.group(), f"character card forbids /{bp}/")
                break
        if "..." in po or "“" in po:
            E("locale_convention", "minor", note="use …… and 「」 in Japanese")
        ratio = len(po) / max(len(ps), 1)
        if ratio > 1.9 and len(ps) > 6:
            E("style/length", "minor", note=f"length ratio {ratio:.1f}")
    return errs


def first_person_consistency(rows: list[dict]) -> dict:
    """日语：同一说话人一人称是否统一。rows: {speaker, ja}。返回不一致的说话人。"""
    use: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        if not r.get("speaker") or not r.get("ja"):
            continue
        for fp in _first_persons(plain(r["ja"])):
            use[r["speaker"]][fp] += 1
    bad = {sp: dict(c) for sp, c in use.items() if len(c) > 1}
    return {"speakers_checked": len(use), "inconsistent": bad}
