"""MQM（Multidimensional Quality Metrics）错误体系 + 计分。

类别在 MQM 核心维度上加了游戏本地化专属的两项：
  markup         占位符/富文本损坏（游戏内会直接显示错误或崩版）
  character_voice 角色口吻/一人称/语尾与角色卡不符
严重度权重沿用 WMT MQM 惯例：critical 25 / major 5 / minor 1，标点类 minor 0.1。
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass

CATEGORIES = {
    "accuracy/mistranslation", "accuracy/omission", "accuracy/addition", "accuracy/untranslated",
    "fluency/grammar", "fluency/punctuation", "fluency/spelling",
    "terminology/wrong_term", "terminology/inconsistent",
    "style/register", "style/length", "character_voice",
    "locale_convention", "markup",
}
WEIGHTS = {"critical": 25.0, "major": 5.0, "minor": 1.0}


def error_penalty(category: str, severity: str) -> float:
    """MQM 单条错误罚分（全项目唯一权威公式）：标点 minor 0.1，其余按 WEIGHTS。"""
    if category == "fluency/punctuation" and severity == "minor":
        return 0.1
    return WEIGHTS.get(severity, 1.0)


@dataclass
class MQMError:
    seg_id: str
    lang: str
    category: str
    severity: str
    span: str = ""
    note: str = ""
    origin: str = "rule"  # rule（确定性检查）/ llm（评审 agent）
    deduped: bool = False  # True = 同一行同类已有更重或规则错误覆盖，不重复计入总 MQM
    rule_id: str = ""      # B7 规则注册表 ID（LLM 错误为空）
    mode: str = "enforce"  # B7 "enforce"（计分并触发修订）| "audit"（只报告，不计分不触发修订）

    @property
    def penalty(self) -> float:
        return error_penalty(self.category, self.severity)

    def to_dict(self) -> dict:
        d = asdict(self)
        if not d.get("deduped"):
            d.pop("deduped", None)
        if not d.get("rule_id"):
            d.pop("rule_id", None)
        if d.get("mode", "enforce") == "enforce":
            d.pop("mode", None)
        return d


def normalize(e: dict, seg_id: str, lang: str) -> MQMError | None:
    """把 LLM 评审输出规整到合法类别/严重度；不认识的类别归到最近的大类。"""
    cat = str(e.get("category", "")).strip().lower().replace(" ", "_")
    if cat not in CATEGORIES:
        head = cat.split("/")[0]
        cat = next((c for c in CATEGORIES if c.startswith(head)), "accuracy/mistranslation")
    sev = str(e.get("severity", "minor")).lower()
    if sev not in WEIGHTS:
        sev = "minor"
    return MQMError(seg_id, lang, cat, sev, str(e.get("span", ""))[:80], str(e.get("note", ""))[:200], "llm")


def summarize(errors: list[MQMError], src_chars: int, n_segments: int) -> dict:
    active = [e for e in errors if not e.deduped and e.mode == "enforce"]
    total = sum(e.penalty for e in active)
    per_seg = defaultdict(float)
    for e in active:
        per_seg[e.seg_id] += e.penalty
    cats = Counter(e.category for e in active)
    sev = Counter(e.severity for e in active)
    return {
        "segments": n_segments,
        "penalty_total": round(total, 2),
        "penalty_per_100_src_chars": round(100 * total / max(src_chars, 1), 3),
        "mqm_score": round(100 - 100 * total / max(src_chars, 1), 2),  # 越接近 100 越好
        "pass_rate": round(1 - sum(1 for v in per_seg.values() if v >= 5) / max(n_segments, 1), 4),
        "by_severity": dict(sev),
        "by_category": dict(cats.most_common()),
    }
