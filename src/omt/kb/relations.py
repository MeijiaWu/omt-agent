"""称呼表抽取：从三语平行台词里统计「说话人 A 提到 B 时，目标语言的写法与敬称/称号」。

输入是对齐好的官方台词（中文 + 日文 / 英文，有一种就行），每行带说话人。
称呼由三样东西决定：说话人 A、对象 B、中文里名字后面的称谓词（大人 / 阁下 / 先生 / 小姐 / 女士 / 老师…，没有 = ""）。
官方数据上：中文没称谓 → EN 98% 不加称号；小姐 → Miss 90%；先生 → Mr. 86%；大人 → JA 様 99%；老师 → JA 先生 89%。
所以按（A, B, 称谓）分组统计，并分三级回退（样本不够时用更粗的规则）：
  pair   （A, B, 称谓）       例：遐蝶 → 格奈乌斯 + 阁下
  target （*, B, 称谓）       对象 + 称谓，不分说话人
  suffix （*, *, 称谓）       称谓的通用规则（大人 → 様 / Lady），写法用（*, B, 任意）的；能用到新地区的新角色
每组统计：
  ① 日文写法：片假名词或已知日文名，按 lift（这组句子里的频率 / 全体台词里的频率）挑；同一行里其他人名的写法先扣掉
  ② 日文敬称分布：写法后紧跟的さん / 様 / ちゃん / 殿…，没有 = 呼び捨て
  ③ 英文写法和称号分布（英文的「敬称」= 称号 Lord / Lady / Miss / Mr. …，没有 = (none)）
  ④ 直接称呼时的语气：中文是呼格的句子里，日文用敬体（です / ます）的比例
  ⑤ 置信度：按样本数、最高写法占比、最高敬称占比定 high / medium / low（日英分开）
日英规则不同（遐蝶对格奈乌斯：EN Lord / JA さん），分开统计，不能互相推。
另外按「小X / 阿X / 老X」挖昵称候选；只有译文侧找到显著对应词的才保留，标成 discovered。
只做统计，不调模型。输出里的例句含游戏原文，只能写进 data/。
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

HONORIFICS = ["お姉ちゃん", "お兄ちゃん", "姉さん", "兄さん", "ちゃん", "さん", "さま", "様", "くん", "君", "殿", "閣下", "先生",
              "所長", "女史", "嬢", "博士", "教授", "将軍", "卿", "氏"]
_HON_RE = re.compile("(" + "|".join(HONORIFICS) + ")")
ZH_TITLES = ["大人", "阁下", "先生", "小姐", "女士", "老师", "夫人", "殿下", "祭司", "姐姐", "哥哥", "阿姨", "叔叔", "前辈", "大姐",
             "大哥", "老爷", "将军", "所长", "博士", "教授"]
_KATA = re.compile(r"[ァ-ヺー・]{2,}")
_CAP = re.compile(r"\b[A-Z][a-z]+(?:[ -][A-Z][a-z]+)*\b")
_EN_STOP = set("The A An I It We You He She They This That What Why How When Where Who Is Are Was Were Do Does Did Don "
               "Can Will Would Should Could But And Or If So Then Now Yes No Oh Ah Hmm Well Let Just Not My Your Our His "
               "Her Their Its Me Us Him Them Okay Ok Please Thank Thanks Sorry Wait Look Come Go Here There Hey Huh Mr Miss "
               "Lady Sir Little Big Lord Madam Madame Master Mister Mrs Ms Dame Dr Doctor Captain Professor Teacher".split())
EN_TITLES = ["Your Excellency", "High Priestess", "High Priest", "Priestess", "General", "Lords", "Ladies", "Lady", "Lord",
             "Miss", "Mister", "Mr.", "Mrs.", "Ms.", "Madam", "Madame", "Sir", "Dame", "Master", "Teacher", "Professor",
             "Doctor", "Dr.", "Captain", "Auntie", "Uncle", "Sister", "Brother"]
_EN_TITLE_RE = re.compile(r"(?<![A-Za-z])(" + "|".join(re.escape(t) for t in EN_TITLES) + r")\s+$")
_POLITE = re.compile("です|ます|ません|ましょう|ください|でしょう|ございま")
_NICK = re.compile(r"(?<![一-鿿])([小阿老][一-鿿])(?![一-鿿])")
NICK_STOP = set("小心 小姐 小子 小孩 小时 小鬼 小的 小说 小事 小点 小声 小手 小猫 小鸟 小人 小家 小看 小气 小雨 小屋 小路 小镇 "
                "老师 老板 老人 老家 老实 老天 老爷 老大 老兄 老娘 老夫 老子 老是 老鼠 老虎 老头 老婆 老公 老友 老早 老了 老样 "
                "阿姨 阿婆 阿哈 阿爸 阿妈".split())
PUNCT_VOC = "，,！!…？?、。～~—"
ANY = None  # zh_suffix = None：不分称谓（只用来取写法）


def split_honorific(form: str) -> tuple[str, str]:
    for h in HONORIFICS:
        if form.endswith(h) and len(form) > len(h):
            return form[: -len(h)], h
    return form, ""


def norm_speaker(s: str | None) -> str | None:
    if not s:
        return None
    s = re.sub(r"[（(][男女][)）]$", "", s.strip())
    return None if re.fullmatch(r"[？?]+", s) else s


@dataclass
class Line:
    key: str
    speaker: str
    zh: str
    ja: str
    en: str | None = None


@dataclass
class Target:
    zh: str                      # 中文称呼（名字 / 别名 / 昵称）
    person: str | None = None    # 指向的角色（中文名）；昵称不知道指谁时为 None
    ja_known: set[str] = field(default_factory=set)   # 已知日文写法（不带敬称）
    en_known: set[str] = field(default_factory=set)
    discovered: bool = False


def mention_pattern(exprs) -> re.Pattern | None:
    exprs = sorted(exprs, key=len, reverse=True)
    if not exprs:
        return None
    return re.compile("(" + "|".join(map(re.escape, exprs)) + ")(" + "|".join(ZH_TITLES) + ")?")


def mentions(zh: str, pat: re.Pattern | None) -> set[tuple[str, str]]:
    """中文里提到的（称呼, 紧跟的称谓词）；没有称谓 = ""。"""
    return {(m.group(1), m.group(2) or "") for m in pat.finditer(zh)} if pat else set()


def _en_names(en: str) -> set[str]:
    """英文大写词组，去掉句首的虚词和称号（"Is March" → "March"）。"""
    out = set()
    for m in _CAP.findall(en):
        ws = re.split(r"[ -]", m)
        while ws and ws[0] in _EN_STOP:
            ws = ws[1:]
        if ws:
            out.add(" ".join(ws))
    return out


def _en_tokens(en: str, known: set[str]) -> set[str]:
    """英文里的候选写法：大写词组 + 原样出现的已知写法（如 Little Gray）。"""
    toks = _en_names(en)
    toks |= {k for k in known if re.search(r"(?<![A-Za-z])" + re.escape(k) + r"(?![A-Za-z])", en)}
    return toks


def en_titles_at(en: str, form: str) -> list[str]:
    """英文里每次出现 form 时前面的称号，没有 = "(none)"。Lords / Ladies 归成 Lord / Lady。"""
    out = []
    # 后面紧跟大写词 = 更长专名的一部分（Herta Space Station），不算称呼这个人
    for m in re.finditer(r"(?<![A-Za-z])" + re.escape(form) + r"(?![A-Za-z])(?!\s+[A-Z][a-z])", en):
        t = _EN_TITLE_RE.search(en[: m.start()])
        out.append({"Lords": "Lord", "Ladies": "Lady"}.get(t.group(1), t.group(1)) if t else "(none)")
    return out


def ja_honorifics_at(ja: str, form: str) -> list[str]:
    return [(_HON_RE.match(ja, m.end()) or [""])[0] or "呼び捨て" for m in re.finditer(re.escape(form), ja)]


def _prefixes(forms: set[str]) -> set[str]:
    """非片假名写法的前缀（≥2 字）：开拓者叫三月七「なの」（なのか的缩写）。片假名靠正则本身就能切出来。"""
    return {f[:i] for f in forms if not _KATA.fullmatch(f) for i in range(2, len(f))} - forms


def _vocative(zh: str, expr: str) -> bool:
    e = re.escape(expr)
    return bool(re.match(rf"^\s*{e}[{PUNCT_VOC}]", zh) or re.search(rf"[，,]\s*{e}[{PUNCT_VOC}]*\s*$", zh))


def _ja_tokens(ja: str, known: set[str], prefixes: set[str] = frozenset()) -> list[tuple[str, str, int]]:
    """日文里的候选写法：片假名词 + 已知写法（可能是汉字，如 開拓者 / 三月）。返回 (写法, 紧跟的敬称, 位置)。"""
    out = [(m.group(), m.end()) for m in _KATA.finditer(ja)]
    for k in known:
        if not _KATA.fullmatch(k):
            out += [(k, m.end()) for m in re.finditer(re.escape(k), ja)]
    for k in prefixes:  # 已知写法的前缀（なのか → なの）：不算已知，要过 lift 检验
        out += [(k, m.end()) for m in re.finditer(re.escape(k), ja)]
    res = []
    for tok, end in out:
        h = _HON_RE.match(ja, end)
        res.append((tok, h.group() if h else "", end))
    return res


def _conf(n: int, share: float, hon_share: float) -> str:
    return ("high" if n >= 5 and share >= 0.8 and hon_share >= 0.8 else
            "medium" if n >= 3 and share >= 0.6 and hon_share >= 0.6 else "low")


def _top(d: dict) -> tuple[str, float]:
    if not d:
        return "", 0.0
    k, v = max(d.items(), key=lambda x: x[1])
    return k, v / sum(d.values())


def extract(lines: list[Line], targets: dict[str, Target], min_n: int = 2, discover: bool = True,
            min_lift: float = 5.0) -> list[dict]:
    """返回称呼表的行：pair（A, B, 称谓）、target（*, B, 称谓）、target 不分称谓（*, B, None，只用来取写法）、
    suffix（*, *, 称谓）。按样本数降序。"""
    targets = dict(targets)
    if discover:
        nick = Counter()
        for ln in lines:
            for m in _NICK.finditer(ln.zh):
                w = m.group(1)
                if w not in NICK_STOP and w not in targets:
                    nick[(ln.speaker, w)] += 1
        for (_, w), n in nick.items():
            if n >= max(3, min_n) and w not in targets:
                targets[w] = Target(zh=w, discovered=True)
    pat = mention_pattern(targets)
    self_names = defaultdict(set)  # 角色 → 指向自己的称呼（说话人提到自己时不算称呼）
    for t in targets.values():
        if t.person:
            self_names[t.person].add(t.zh)
    all_known = {k for t in targets.values() for k in t.ja_known}
    all_prefixes = _prefixes(all_known)
    all_en_known = {k for t in targets.values() for k in t.en_known}

    g_ja, g_en = Counter(), Counter()
    n_ja = n_en = 0
    for ln in lines:
        if ln.ja:
            n_ja += 1
            g_ja.update({tok for tok, _, _ in _ja_tokens(ln.ja, all_known, all_prefixes)})
        if ln.en:
            n_en += 1
            g_en.update(_en_tokens(ln.en, all_en_known))

    groups: dict[tuple, list[tuple[Line, set[str], str]]] = defaultdict(list)
    for ln in lines:
        found = mentions(ln.zh, pat)
        names = {e for e, _ in found}
        for e, zt in found:
            if e == ln.speaker or e in self_names.get(ln.speaker, set()):
                continue
            item = (ln, names - {e}, zt)
            groups[(ln.speaker, e, zt, "pair")].append(item)
            groups[("*", e, zt, "target")].append(item)
            groups[("*", e, ANY, "target")].append(item)

    def sig(c: Counter, g: Counter, N: int, n_loc: int, known: set[str]):
        out = []
        for tok, v in sorted(c.items(), key=lambda x: (-x[1], -len(x[0])))[:12]:  # 次数相同取较长的写法
            lift = (v / max(n_loc, 1)) / (g[tok] / max(N, 1) + 1e-9)
            is_known = tok in known or any(tok.startswith(k[:2]) and k[:2] == tok[:2] for k in known if len(k) >= 2)
            if (is_known and v >= 1) or (v >= max(2, 0.3 * n_loc) and lift >= min_lift):
                out.append({"form": tok, "count": v, "share": round(v / max(n_loc, 1), 2), "lift": round(lift, 1),
                            "known": tok in known})
        return out

    rows = []
    for (sp, e, zt, level), items in groups.items():
        if len(items) < min_n:
            continue
        t = targets[e]
        c_ja, c_en, hon, tit = Counter(), Counter(), defaultdict(Counter), defaultdict(Counter)
        n_ja_local = n_en_local = 0
        for ln, others, _ in items:
            other_ja = {k for o in others for k in targets[o].ja_known}
            other_en = {k for o in others for k in targets[o].en_known}
            if ln.ja:
                n_ja_local += 1
                seen = set()
                for tok, h, _ in _ja_tokens(ln.ja, all_known | t.ja_known, _prefixes(t.ja_known)):
                    if any(tok in x or x in tok for x in other_ja):
                        continue
                    if tok not in seen:
                        c_ja[tok] += 1
                        seen.add(tok)
                    hon[tok][h or "呼び捨て"] += 1
            if ln.en:
                n_en_local += 1
                for w in _en_tokens(ln.en, all_en_known | t.en_known):
                    if any(w in x or x in w for x in other_en):
                        continue
                    c_en[w] += 1
                    tit[w].update(en_titles_at(ln.en, w))
        ja_sig = sig(c_ja, g_ja, n_ja, n_ja_local, t.ja_known)
        en_sig = sig(c_en, g_en, n_en, n_en_local, t.en_known)
        if t.discovered and not ja_sig and not en_sig:
            continue
        top, etop = (ja_sig[0] if ja_sig else None), (en_sig[0] if en_sig else None)
        hd = dict(hon[top["form"]].most_common()) if top else {}
        td = dict(tit[etop["form"]].most_common()) if etop else {}
        top_hon, hon_share = _top(hd)
        top_tit, tit_share = _top(td)
        voc = [ln for ln, _, z in items if ln.ja and _vocative(ln.zh, e + (z or ""))]
        pol = sum(1 for ln in voc if _POLITE.search(ln.ja))
        rows.append({
            "speaker": sp, "target": e, "zh_suffix": zt, "level": level, "person": t.person,
            "discovered": t.discovered, "n": len(items), "ja_n": n_ja_local,
            "ja": (top["form"] + ("" if top_hon == "呼び捨て" else top_hon)) if top else None,
            "ja_form": top["form"] if top else None, "ja_honorific": top_hon or None, "ja_honorific_dist": hd,
            "ja_alternatives": ja_sig[1:4],
            "confidence": _conf(n_ja_local, top["share"], hon_share) if top else "low",
            "en_n": n_en_local,
            "en": (etop["form"] if top_tit in ("(none)", "") else f"{top_tit} {etop['form']}") if etop else None,
            "en_form": etop["form"] if etop else None, "en_title": None if top_tit in ("(none)", "") else top_tit,
            "en_title_dist": td, "en_alternatives": en_sig[1:3],
            "en_confidence": _conf(n_en_local, etop["share"], tit_share) if etop else "low",
            "vocative_n": len(voc), "vocative_polite": round(pol / len(voc), 2) if voc else None,
            "evidence": [ln.key for ln, _, _ in items[:5]],
        })
    # 称谓的通用规则（*, *, 称谓）：把 pair 行的敬称 / 称号分布加起来
    agg = defaultdict(lambda: {"ja": Counter(), "en": Counter(), "n": 0})
    for r in rows:
        if r["level"] == "pair" and r["zh_suffix"]:
            a = agg[r["zh_suffix"]]
            a["ja"].update(r["ja_honorific_dist"])
            a["en"].update(r["en_title_dist"])
            a["n"] += r["n"]
    for zt, a in agg.items():
        jh, js = _top(a["ja"])
        eh, es = _top(a["en"])
        nj, ne = sum(a["ja"].values()), sum(a["en"].values())
        rows.append({"speaker": "*", "target": "*", "zh_suffix": zt, "level": "suffix", "person": None, "discovered": False,
                     "n": a["n"], "ja_n": nj, "ja": None, "ja_form": None, "ja_honorific": jh or None,
                     "ja_honorific_dist": dict(a["ja"].most_common()), "ja_alternatives": [],
                     "confidence": _conf(nj, 1.0, js) if jh else "low", "en_n": ne, "en": None, "en_form": None,
                     "en_title": None if eh in ("(none)", "") else eh, "en_title_dist": dict(a["en"].most_common()),
                     "en_alternatives": [], "en_confidence": _conf(ne, 1.0, es) if eh else "low",
                     "vocative_n": 0, "vocative_polite": None, "evidence": []})
    rows.sort(key=lambda r: (-r["n"], r["speaker"], r["target"], r["zh_suffix"] or ""))
    return rows


class AddressIndex:
    """按 pair → target → suffix 三级回退查称呼。resolve() 返回 (写法, 应有的敬称 / 称号, 级别, 行) 或 None。"""

    def __init__(self, rows: list[dict], lang: str):
        self.lang = lang
        self.by = {(r["speaker"], r["target"], r["zh_suffix"]): r for r in rows}

    def _ok(self, r) -> bool:
        return bool(r) and (r["confidence"] if self.lang == "ja" else r["en_confidence"]) != "low"

    def _form(self, r):
        return r["ja_form"] if self.lang == "ja" else r["en_form"]

    def _want(self, r):
        return r["ja_honorific"] if self.lang == "ja" else (r["en_title"] or "(none)")

    def resolve(self, sp: str, e: str, zt: str):
        for key, level in (((sp, e, zt), "pair"), (("*", e, zt), "target")):
            r = self.by.get(key)
            if self._ok(r) and self._form(r):
                return self._form(r), self._want(r), level, r
        if zt:
            rule, base = self.by.get(("*", "*", zt)), self.by.get(("*", e, ANY))
            if self._ok(rule) and base and self._form(base):
                return self._form(base), self._want(rule), "suffix", rule
        return None


def check_ours(rows: list[dict], ours: list[dict], targets: dict[str, Target], lang: str = "ja") -> list[dict]:
    """拿称呼表对照我们的译文（{id, speaker, zh, ja/en}）：A 的台词里提到 B 时，用的是不是官方写法和敬称（EN：称号）。"""
    idx = AddressIndex(rows, lang)
    pat = mention_pattern({r["target"] for r in rows if r["target"] != "*"} | set(targets))
    out = []
    for o in ours:
        sp = norm_speaker(o.get("speaker"))
        txt = o.get(lang)
        if not sp or not txt:
            continue
        for e, zt in mentions(o["zh"], pat):
            if e == sp:
                continue
            res = idx.resolve(sp, e, zt)
            if not res:
                continue
            form, want, level, r = res
            hs = set(ja_honorifics_at(txt, form) if lang == "ja" else en_titles_at(txt, form))
            status = "form_missing" if not hs else ("ok" if want in hs else "honorific_mismatch")
            # form_missing：可能改用了代词 / 省略（不一定是错），也可能换了写法
            if lang == "ja":
                official = form + ("" if want == "呼び捨て" else want)
            else:
                official = form if want == "(none)" else f"{want} {form}"
            out.append({"id": o["id"], "lang": lang, "speaker": sp, "target": e, "zh_suffix": zt, "level": level,
                        "status": status, "official": official, "zh": o["zh"], lang: txt})
    return out
