"""从【旧版本】官方三语 TextMap 自动挖掘术语（构建 L1/L2 的主力，不靠模型记忆）。

可以用 3.x 官方译文挖（工程优先：真实本地化团队本来就拿得到上游术语表）；但挖术语用过的行不能再当 chrF refs，
否则等于拿参考答案评自己。

两条确定性规则：
  A. 独立短条目：TextMap 里大量条目本身就是名字（角色/地名/道具/敌人）。
     中文 2–10 字、无句读，且英文是短标题式 → 直接对齐。
  B. <color> 上色片段：长句中游戏给关键词上色；三语上色片段数量一致时按序对齐。
同一中文键对应多个译名时取多数，并保留次选供人工复核。
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from ..markup import color_spans, plain

_PUNCT = re.compile(r"[，。！？、；：…「」『』“”（）\s]")


def _load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _is_name_like_zh(s: str) -> bool:
    return 2 <= len(s) <= 10 and not _PUNCT.search(s) and not re.search(r"[0-9a-zA-Z#{}<>]", s)


def _is_title_like_en(s: str) -> bool:
    words = s.split()
    return 1 <= len(words) <= 6 and not s.endswith((".", "?", "!")) and s[:1].isupper()


def mine(chs: str | Path, en: str | Path, ja: str | Path, min_count: int = 2, min_salience: int = 3) -> list[dict]:
    zh_map, en_map, ja_map = _load(chs), _load(en), _load(ja)
    pairs: dict[str, dict[str, Counter]] = defaultdict(lambda: {"en": Counter(), "ja": Counter(), "src": Counter()})

    for h, z in zh_map.items():
        e, j = en_map.get(h), ja_map.get(h)
        if not (z and e and j):
            continue
        zp = plain(z).strip()
        # 规则 A
        if _is_name_like_zh(zp) and _is_title_like_en(plain(e).strip()):
            pairs[zp]["en"][plain(e).strip()] += 1
            pairs[zp]["ja"][plain(j).strip()] += 1
            pairs[zp]["src"]["standalone"] += 1
        # 规则 B
        cz, ce, cj = color_spans(z), color_spans(e), color_spans(j)
        if cz and len(cz) == len(ce) == len(cj):
            for a, b, c in zip(cz, ce, cj):
                a = plain(a).strip()
                if _is_name_like_zh(a):
                    pairs[a]["en"][plain(b).strip()] += 1
                    pairs[a]["ja"][plain(c).strip()] += 1
                    pairs[a]["src"]["color"] += 1

    # 显著性：名字在其它长文本中被提及的次数（过滤掉 UI 杂项短串）
    corpus = "\n".join(v for v in zh_map.values() if v and len(v) > 12)
    out = []
    for z, c in pairs.items():
        total = sum(c["en"].values())
        if total < min_count and c["src"]["color"] == 0:
            continue
        sal = corpus.count(z)
        if sal < min_salience and c["src"]["color"] == 0:
            continue
        (e1, ne), (j1, nj) = c["en"].most_common(1)[0], c["ja"].most_common(1)[0]
        row = {"zh": z, "en": e1, "ja": j1, "type": "mined", "status": "mined", "freq": sal}
        alts = [x for x, _ in c["en"].most_common(3)[1:]] + [x for x, _ in c["ja"].most_common(3)[1:]]
        if alts:
            row["note"] = "alternatives: " + " | ".join(alts)
        out.append(row)
    out.sort(key=lambda r: -r["freq"])
    return out


def write_glossary(rows: list[dict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(yaml.safe_dump({"terms": rows}, allow_unicode=True, sort_keys=False), encoding="utf-8")
