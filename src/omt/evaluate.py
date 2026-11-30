"""独立评测：对 translations.jsonl 打分，输出 report.json + report.md。

四组指标：
  1. MQM（规则 QA + 独立 judge 模型）—— 主指标，按类别/严重度拆分
  2. 术语准确率（strict 术语在译文中按表出现的比例）—— 一致性的直接度量
  3. 日语一人称一致性（同一说话人是否混用 私/僕/俺…）
  4. chrF（有官方译文 refs 时）—— 只作参考：游戏本地化允许大幅意译，chrF 低不等于错
"""
from __future__ import annotations

import asyncio
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from .agents.review import ReviewerAgent
from .data import Segment, group_scenes, read_jsonl
from .kb.store import KnowledgeBase
from .markup import plain
from .qa.checks import _term_present, check_segment, first_person_consistency
from .qa.mqm import MQMError, error_penalty, summarize


def chrf(hyp: str, ref: str, n: int = 6, beta: float = 2.0) -> float:
    h, r = hyp.replace(" ", ""), ref.replace(" ", "")
    if not h or not r:
        return 0.0
    precs, recs = [], []
    for k in range(1, n + 1):
        hc = Counter(h[i : i + k] for i in range(len(h) - k + 1))
        rc = Counter(r[i : i + k] for i in range(len(r) - k + 1))
        if not hc or not rc:
            continue
        m = sum((hc & rc).values())
        precs.append(m / sum(hc.values()))
        recs.append(m / sum(rc.values()))
    if not precs:
        return 0.0
    p, rr = sum(precs) / len(precs), sum(recs) / len(recs)
    return 0.0 if p + rr == 0 else 100 * (1 + beta**2) * p * rr / (beta**2 * p + rr)


def term_accuracy(rows: list[dict], kb: KnowledgeBase, lang: str) -> dict:
    hit = tot = 0
    misses = Counter()
    for r in rows:
        out = plain(r.get(lang, ""))
        me = kb.persona(r.get("speaker")) if r.get("speaker") else None
        own = {me.zh, *getattr(me, "aliases_zh", [])} if me else set()
        for t in kb.lookup(plain(r["zh"])):
            tgt = t.target(lang)
            if not (t.strict and tgt) or t.zh in own:  # 与规则 QA 同口径：自称不查
                continue
            tot += 1
            if any(_term_present(x, out, lang) for x in t.targets(lang)):  # 官方的其他译法也算对
                hit += 1
            else:
                misses[f"{t.zh}=>{tgt}"] += 1
    return {"occurrences": tot, "accuracy": round(hit / tot, 4) if tot else None,
            "top_misses": dict(misses.most_common(10))}


# 决定 judge 提示词和计分的代码：改了它们，旧报告就不再同口径。
# store.py 渲染 judge 提示词里的术语表 / 语域；markup.py + qa/release.py 决定规则 QA 的占位符和性别分支判定
_SCORING_CODE = ("agents/review.py", "qa/checks.py", "qa/mqm.py", "qa/release.py", "kb/store.py", "markup.py")


def eval_fingerprint(kb: KnowledgeBase, ctx=None) -> dict:
    """评测口径指纹：实际加载的 KB 和角色卡、计分代码、judge 后端。omt compare 两边不一致时拒绝比较。"""
    root = Path(__file__).parent
    code = hashlib.sha256(b"".join((root / f).read_bytes() for f in _SCORING_CODE)).hexdigest()[:16]
    judge = None
    if ctx is not None:
        fp = ctx.clients["judge"].fingerprint()
        judge = {k: fp.get(k) for k in ("backend", "model", "cache_tag", "model_path")}
    return {**kb.fingerprint(), "code": code, "judge": judge}


# 规则已报以下类别时，同一行 judge 报的同类错误标为 deduped=True，避免双重扣分（A4）
_RULE_PRIORITY_CATS = {"terminology/wrong_term", "markup", "accuracy/untranslated"}


def dedup_errors(errs: list[MQMError]) -> tuple[int, int]:
    """同行同类错误去重计分（A4）：原地标记被覆盖条目 deduped=True（不删除原始条目）。
    返回 (raw_count, active_count)。"""
    groups: dict[tuple[str, str, str], list[MQMError]] = defaultdict(list)
    for e in errs:
        e.deduped = False
        groups[(e.seg_id, e.lang, e.category)].append(e)
    for (_, _, cat), g in groups.items():
        if len(g) <= 1:
            continue
        if cat in _RULE_PRIORITY_CATS and any(e.origin == "rule" for e in g):
            rule_items = [e for e in g if e.origin == "rule"]
            keeper = max(rule_items, key=lambda e: e.penalty)
        else:
            keeper = max(g, key=lambda e: (e.penalty, 1 if e.origin == "rule" else 0))
        for e in g:
            if e is not keeper:
                e.deduped = True
    active = sum(1 for e in errs if not e.deduped)
    return len(errs), active


def short_dialogue_consistency(rows: list[dict], lang: str, max_len: int = 12) -> dict:
    """B3 审计报告（只报告、不计分、不强制）：同一 (说话人, 短中文原文) 在不同场景译出多种写法的情况。"""
    groups: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for r in rows:
        if r.get("kind") == "dialogue" and len(r.get("zh") or "") <= max_len and r.get(lang):
            groups[(r.get("speaker") or "?", r["zh"])][r[lang]] += 1
    inconsistent = {f"{sp}:{zh}": dict(c) for (sp, zh), c in groups.items() if len(c) > 1}
    return {"groups_checked": len(groups), "inconsistent_count": len(inconsistent),
            "examples": dict(list(inconsistent.items())[:10])}


async def evaluate(rows: list[dict], kb: KnowledgeBase, langs: list[str], ctx=None, judge_chunk: int = 30) -> dict:
    report: dict = {}
    src_chars = sum(len(plain(r["zh"])) for r in rows)
    for lang in langs:
        errs: list[MQMError] = []
        for r in rows:
            errs += check_segment(r["id"], r["zh"], r.get(lang, ""), lang, kb, None, r.get("speaker"), r.get("kind"))
        rv = None
        if ctx is not None:  # 独立 judge（按场景切块，避免跨场景拼接制造上下文噪声）
            segs = [Segment(id=r["id"], text=r["zh"], scene_id=r.get("scene_id") or "_noscene",
                            order=r.get("order") or 0, speaker=r.get("speaker")) for r in rows]
            rv = ReviewerAgent(ctx, lang, role="judge")
            outs = {r["id"]: r.get(lang, "") for r in rows}
            parts = group_scenes(segs, judge_chunk)
            judge_failed: list[str] = []

            async def judge(part):
                """judge 输出截断/坏 JSON → 对半拆分重试；单行仍失败则记录并跳过，不让一块拖垮整个评测。"""
                try:
                    return await rv.run(part, outs)
                except ValueError:
                    if len(part) == 1:
                        judge_failed.append(part[0].id)
                        return []
                    mid = len(part) // 2
                    return await judge(part[:mid]) + await judge(part[mid:])

            for res in await asyncio.gather(*[judge(p) for p in parts]):
                errs += res
        raw_n, active_n = dedup_errors(errs)
        # mqm_by_origin 按各来源原始错误计分（不受跨来源去重影响，保证 --origin llm 与 judge 分析口径独立）
        by_origin = {}
        for o in ("rule", "llm"):
            sub = [MQMError(e.seg_id, e.lang, e.category, e.severity, e.span, e.note, e.origin, mode=e.mode)
                   for e in errs if e.origin == o]
            by_origin[o] = summarize(sub, src_chars, len(rows))["penalty_total"]
        # 双轨分拆（按去重后的有效 enforce 错误拆分，两轨相加严格等于 mqm["penalty_total"]）
        by_track = {
            "kb_rule": summarize([e for e in errs if e.origin == "rule"], src_chars, len(rows))["penalty_total"],
            "semantic_llm": summarize([e for e in errs if e.origin == "llm"], src_chars, len(rows))["penalty_total"],
        }
        rep = {"mqm": summarize(errs, src_chars, len(rows)), "terminology": term_accuracy(rows, kb, lang),
               "mqm_by_origin": by_origin, "mqm_by_track": by_track,
               "track_b_note": "轨道 B 仅参考 KB 裸译名表（无 note/status）与极简语域标签，仍受术语增删影响，口径指纹会自动标记",
               "errors_raw_count": raw_n, "errors_deduped_count": active_n}
        if ctx is not None:
            rep["judge_failed_segments"] = judge_failed
            # 覆盖率必须报告：judge 没评上的行只剩规则错误，会让分数偏高
            rep["judge_coverage"] = round(1 - len(judge_failed) / max(len(rows), 1), 4)
            rep["judge_dropped_categories"] = dict(rv.dropped_cats) if rv else {}
        rep["errors"] = [e.to_dict() for e in errs]  # 逐条错误：CLI 写到 eval_errors.jsonl，供 omt compare 用
        refs = [(r.get(lang, ""), r["refs"][lang]) for r in rows if r.get("refs", {}).get(lang)]
        if refs:
            rep["chrF_vs_official"] = round(sum(chrf(plain(h), plain(x)) for h, x in refs) / len(refs), 2)
            rep["chrF_n"] = len(refs)
        if lang == "ja":
            rep["ja_first_person"] = first_person_consistency(rows)
        audit_rules = Counter(e.rule_id or e.category for e in errs if e.mode == "audit")
        rep["audit_warnings"] = {
            "short_dialogue_variants": short_dialogue_consistency(rows, lang),
            **({"rule_audit": dict(audit_rules)} if audit_rules else {}),
        }
        worst = defaultdict(float)
        for e in errs:
            if not e.deduped:
                worst[e.seg_id] += e.penalty
        rep["worst_segments"] = [
            {"id": i, "penalty": p, "errors": [e.to_dict() for e in errs if e.seg_id == i and not e.deduped]}
            for i, p in sorted(worst.items(), key=lambda x: -x[1])[:10]
        ]
        report[lang] = rep
    return report


def judge_agreement(gold: list[dict], errors: list[dict], lang: str, thr: float = 5.0,
                    exclude_cats: tuple[str, ...] = ()) -> dict:
    """judge 和人工标注的一致性（人工 gold 见 scripts/make_gold.py）。
    gold 每行：{"id", "<lang>_mqm": [{"category","severity"}...]}；只统计人工标过的行。
    以「该行有没有 major 以上错误」为二分类，judge 的 precision / recall；外加类别级命中。
    exclude_cats：两边都不计的类别。人工只标「知识库没覆盖的专名」时要排除 terminology/*，
    否则 judge 对知识库专名报的错误会被算成误报（那部分由规则 QA 负责）。"""
    errors = [e for e in errors if e["category"] not in exclude_cats]
    jp = defaultdict(float)
    jcats = defaultdict(set)
    for e in errors:
        if e["lang"] == lang:
            jp[e["seg_id"]] += error_penalty(e["category"], e["severity"])
            if e["severity"] in ("major", "critical"):
                jcats[e["seg_id"]].add(e["category"])
    tp = fp = fn = tn = cat_hit = cat_tot = 0
    for g in gold:
        ann = g.get(f"{lang}_mqm")
        if ann is None:
            continue
        ann = [a for a in ann if a["category"] not in exclude_cats]
        hp = sum(error_penalty(a["category"], a["severity"]) for a in ann)
        hb, jb = hp >= thr, jp.get(g["id"], 0) >= thr
        tp += hb and jb; fp += (not hb) and jb; fn += hb and not jb; tn += not (hb or jb)
        for a in ann:
            if a["severity"] in ("major", "critical"):
                cat_tot += 1
                cat_hit += a["category"] in jcats.get(g["id"], set())
    n = tp + fp + fn + tn
    return {"annotated": n, "precision": round(tp / (tp + fp), 3) if tp + fp else None,
            "recall": round(tp / (tp + fn), 3) if tp + fn else None,
            "accuracy": round((tp + tn) / n, 3) if n else None,
            "category_recall": round(cat_hit / cat_tot, 3) if cat_tot else None,
            "counts": {"tp": tp, "fp": fp, "fn": fn, "tn": tn}}


def render_md(report: dict, run_summary: dict | None = None) -> str:
    L = ["# Evaluation report", ""]
    if report.get("_meta"):
        L += [f"评测范围：{report['_meta']}", ""]
    for lang, rep in report.items():
        if lang.startswith("_"):
            continue
        m, t = rep["mqm"], rep["terminology"]
        L += [f"## {lang.upper()}", "",
              "| metric | value |", "|---|---|",
              f"| MQM score (100 = no errors) | {m['mqm_score']} |",
              f"| MQM penalty / 100 src chars | {m['penalty_per_100_src_chars']} |",
              f"| segment pass rate (penalty < 5) | {m['pass_rate']} |",
              f"| term accuracy | {t['accuracy']} ({t['occurrences']} occurrences) |"]
        if "chrF_vs_official" in rep:
            L.append(f"| chrF vs official (reference only) | {rep['chrF_vs_official']} (n={rep['chrF_n']}) |")
        if "judge_coverage" in rep:
            L.append(f"| judge coverage | {rep['judge_coverage']} ({len(rep['judge_failed_segments'])} segments unscored) |")
        if "mqm_by_origin" in rep:
            o = rep["mqm_by_origin"]
            L.append(f"| penalty from rule QA / LLM judge | {o['rule']} / {o['llm']} |")
        if "ja_first_person" in rep:
            fp = rep["ja_first_person"]
            L.append(f"| speakers with mixed first-person | {len(fp['inconsistent'])} / {fp['speakers_checked']} |")
        L += ["", f"Errors by category: `{json.dumps(m['by_category'], ensure_ascii=False)}`", ""]
    if report.get("_release"):
        g = report["_release"]
        L += ["## Release gate（工程完整性，不代表翻译质量）", "",
              "| lang | ready | empty | leftover ⟦⟧ | markup mismatch | failed chunks | duplicate ids |",
              "|---|---|---|---|---|---|---|"]
        for lang, d in g.items():
            if isinstance(d, dict):
                L.append(f"| {lang} | {'✅' if d['release_ready'] else '❌ draft only'} | {d['empty']} | "
                         f"{d['leftover_tokens']} | {d['markup_mismatch']} | {d['failed_chunks']} | {d['duplicate_ids']} |")
        L.append("")
    if run_summary and run_summary.get("edit_stats"):
        es = run_summary["edit_stats"]
        L += ["## Editor effectiveness（修订采用前的原始表现）", "", "| metric | value |", "|---|---|"]
        for k in ("candidates", "accepted", "rejected", "targeted_errors", "fixed_errors", "fix_rate",
                  "regressed_lines", "regression_rate", "rollback_rate"):
            if k in es:
                L.append(f"| {k} | {es[k]} |")
        L.append("")
    if run_summary:
        L += ["## Run performance", "", "| metric | value |", "|---|---|"]
        for k in ("segments", "unique_translated", "deduped", "chunks", "terms_resolved", "longtail_skipped",
                  "editor_fixed_lines", "retranslated_lines", "unresolved_after_edit", "wall_seconds", "segments_per_second", "llm_calls", "cache_hits",
                  "tokens_per_segment", "equiv_tokens", "equiv_llm_seconds", "events"):
            L.append(f"| {k} | {run_summary.get(k)} |")
    return "\n".join(L) + "\n"


def load_rows(path: str | Path) -> list[dict]:
    return read_jsonl(path)
