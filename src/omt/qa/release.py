"""发布门禁（Release Gate）：判断一份 translations.jsonl 能不能当正式产物导出。

只检查「能不能放进游戏」的工程完整性，不代表翻译质量达标（质量看 MQM / 人工评测）。
不依赖流水线内部状态：只看原文和最终译文，所以对任何一次运行（包括旧版本）都能复查。

每种语言独立判定，任何一项不为 0 → release_ready = False（只能当草稿）：
  duplicate_ids        原文 id 重复（写回游戏时会互相覆盖）
  empty                译文为空
  leftover_tokens      译文里残留 ⟦…⟧ 内部标记（还原失败）
  markup_mismatch      占位符 / 成对标签 / 性别分支 / 注音 与原文不一致
                       （开拓者台词、对话选项、原文「他/她」可以多出性别分支，见 markup.gender_allowed）
  failed_chunks        流水线记录的失败块（来自 run_log.json）
"""
from __future__ import annotations

import re
from collections import Counter

from ..markup import _GENDER, _RUBY, gender_allowed, protect


def markup_signature(text: str, lang: str | None = None, side: str = "src") -> dict:
    """原子占位符、成对标签（按开标签原文计数）、性别分支数、注音数。
    英文允许去掉注音（只保留正文），所以 EN 的注音不计入比较。"""
    p = protect(text)
    sig = {
        "atoms": Counter(p.atoms.values()),
        "tags": Counter(o + "|" + c for o, c in p.tags.values()),
        "gender": len(_GENDER.findall(text)),
    }
    if lang != "en":
        sig["ruby"] = len(_RUBY.findall(text))
    return sig


def markup_problems(src: str, out: str, lang: str, speaker: str | None = None, kind: str | None = None) -> list[str]:
    a, b = markup_signature(src, lang), markup_signature(out, lang)
    probs = []
    for k in a:
        if k == "gender" and gender_allowed(src, speaker, kind) and b[k] >= a[k]:
            continue  # 开拓者台词 / 原文「他/她」：允许按男女分支（见 markup.gender_allowed）
        if a[k] != b[k]:
            probs.append(f"{k}: src={dict(a[k]) if isinstance(a[k], Counter) else a[k]} "
                         f"out={dict(b[k]) if isinstance(b[k], Counter) else b[k]}")
    return probs


def release_check(rows: list[dict], langs: list[str], failed_chunks: list[dict] | None = None,
                  max_examples: int = 10) -> dict:
    ids = Counter(r["id"] for r in rows)
    dup = [i for i, n in ids.items() if n > 1]
    report: dict = {}
    for lang in langs:
        empty, leftover, mismatch = [], [], []
        for r in rows:
            out = r.get(lang) or ""
            if not out.strip():
                empty.append(r["id"])
                continue
            if re.search(r"⟦[^⟧]*⟧", out):
                leftover.append(r["id"])
            probs = markup_problems(r["zh"], out, lang, r.get("speaker"), r.get("kind"))
            if probs:
                mismatch.append({"id": r["id"], "problems": probs})
        failed = [c for c in (failed_chunks or []) if c.get("lang") == lang]
        counts = {"duplicate_ids": len(dup), "empty": len(empty), "leftover_tokens": len(leftover),
                  "markup_mismatch": len(mismatch), "failed_chunks": len(failed)}
        report[lang] = {
            "release_ready": not any(counts.values()),
            **counts,
            "examples": {"duplicate_ids": dup[:max_examples], "empty": empty[:max_examples],
                         "leftover_tokens": leftover[:max_examples], "markup_mismatch": mismatch[:max_examples]},
        }
    report["release_ready"] = all(report[lang]["release_ready"] for lang in langs)
    return report
