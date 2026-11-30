"""统一修订引擎（解决问题 5 + B1/B2 文本形态收敛）：pipeline.py 与 fix.py 共用同一份实现。

形态铁律：
- 仅 TranslatorAgent、EditorAgent 和 validate(prot, ...) 接触保护态（ProtectedText，含 ⟦…⟧）；
- 规则 QA、ReviewerAgent（打分与双向成对比较）、judge、落盘统一消费最终态（FinalText，已还原+口癖）。
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from .agents.review import EditorAgent, ReviewerAgent
from .agents.translator import TranslatorAgent
from .data import Segment
from .markup import FinalText, Protected, ProtectedText, finalize_text
from .qa.checks import check_protected_and_final
from .qa.mqm import MQMError

_RULE_TARGET_CATS = {"terminology/wrong_term", "accuracy/untranslated", "character_voice", "accuracy/addition", "markup"}


def pen(errs) -> float:
    return sum(e.penalty for e in errs if getattr(e, "mode", "enforce") == "enforce")


def hard(errs) -> int:
    """硬错误：critical（占位符损坏、空译文、整句照抄……）。"""
    return sum(1 for e in errs if e.severity == "critical" and getattr(e, "mode", "enforce") == "enforce")


def better(new, old) -> bool:
    """修订/重译的基础比较规则：先比 critical 数，再比罚分；严格变好才返回 True。"""
    if hard(new) != hard(old):
        return hard(new) < hard(old)
    return pen(new) < pen(old)


def _rule_serious(errs) -> Counter:
    return Counter((e.category, e.span) for e in errs
                   if e.origin == "rule" and getattr(e, "mode", "enforce") == "enforce"
                   and e.severity in ("major", "critical"))


def _rule_targets(errs) -> Counter:
    return Counter((e.category, e.span) for e in errs
                   if e.origin == "rule" and getattr(e, "mode", "enforce") == "enforce"
                   and e.category in _RULE_TARGET_CATS and e.severity in ("major", "critical"))


def _llm_crit_mistrans(errs) -> int:
    return sum(1 for e in errs if e.origin == "llm" and e.severity == "critical"
               and e.category in ("accuracy/mistranslation", "accuracy/omission"))


def _serious_cats(errs) -> Counter:
    return Counter(e.category for e in errs if e.severity in ("major", "critical"))


def _fmt(e: MQMError) -> str:
    return f"{e.severity} {e.category} [{e.origin}] {e.span}"


async def decide_accept(seg: Segment, old_final: str, new_final: str, old_errs: list, new_errs: list,
                        hint_errs: list, reviewer: ReviewerAgent | None = None) -> tuple[bool, str, dict | None]:
    """A1 共用分层采纳函数（pipeline 与 omt fix 共用）。返回 (accepted, path_or_reason, pair_detail)。
    ① 硬约束：按 (category, span) 集合校验，不能新增任何 major 以上规则错误或规则 critical。
    ② 规则目标（术语、中文残留、一人称、说话人前缀、标签）：修掉至少一个规则错误且未新增规则错误 → 直接采纳；
       仅当同一 Reviewer 在候选上报了旧稿没有的新增 critical 误译/漏译时，转第 ③ 步双向成对比较。
    ③ 语义目标：同一 Reviewer 分别独立打分，严格变好即采纳；打平时做双向成对比较（两次都选候选才采纳）。
    """
    if _rule_serious(new_errs) - _rule_serious(old_errs):
        return False, "rule_regression", None
    if sum(1 for e in new_errs if e.origin == "rule" and e.severity == "critical") > \
       sum(1 for e in old_errs if e.origin == "rule" and e.severity == "critical"):
        return False, "rule_regression", None

    old_rt, new_rt = _rule_targets(old_errs), _rule_targets(new_errs)
    if old_rt - new_rt:
        if _llm_crit_mistrans(new_errs) > _llm_crit_mistrans(old_errs):
            if reviewer is None:
                return False, "worse", None
            try:
                wins, detail = await reviewer.compare_pair(seg, old_final, new_final, hint_errs)
            except Exception:  # noqa: BLE001
                return False, "pair_failed", None
            return (True, "rule_tiebreak_accept", detail) if wins else (False, "rule_tiebreak_reject", detail)
        return True, "rule_accept", None

    if better(new_errs, old_errs):
        return True, "score_better", None
    if better(old_errs, new_errs):
        return False, "worse", None
    if reviewer is not None and hint_errs:
        try:
            wins, detail = await reviewer.compare_pair(seg, old_final, new_final, hint_errs)
        except Exception:  # noqa: BLE001
            return False, "no_gain", None
        if wins:
            return True, "pair_accept", detail
        return False, "no_gain", detail
    return False, "no_gain", None


async def retranslate_untranslated(segs: list[Segment], outs: dict[str, str], errs: dict[str, list],
                                   tr: TranslatorAgent, prot: dict[str, Protected], check, brief: str = "",
                                   prev_fn=None) -> int:
    """A6 + C3 共用单行重翻兜底：仍有中文残留的行升温度（最多 2 次：0.5 → 0.7）并带负面约束逐行重翻，保留非规则错误。"""
    n = 0
    for s in segs:
        untrans = [e for e in errs.get(s.id, []) if e.category == "accuracy/untranslated"]
        if not untrans:
            continue
        p_lines = prev_fn(s) if prev_fn else []
        old_rule = [e for e in errs[s.id] if e.origin == "rule"]
        best_o, best_e = None, old_rule
        cur_untrans = untrans
        for temp in (0.5, 0.7):
            bad_spans = " / ".join(dict.fromkeys(e.span for e in cur_untrans if e.span))
            prev_out = best_o or outs.get(s.id, "")
            note = (f"Previous attempt left untranslated Chinese ({bad_spans or prev_out[:30]}). "
                    "Do NOT repeat or copy any Chinese phrasing; translate the entire line naturally into the target language.")
            try:
                o = (await tr.run([s], prot, brief, p_lines, temperature=temp, extra_note=note)).get(s.id, "")
            except Exception:  # noqa: BLE001
                continue
            if not o:
                continue
            e2 = check(s, o)
            if better(e2, best_e):
                best_o, best_e = o, e2
            cur_untrans = [e for e in e2 if e.category == "accuracy/untranslated"]
            if not cur_untrans:
                break
        if best_o is not None:
            outs[s.id] = ProtectedText(best_o)
            errs[s.id] = best_e + [e for e in errs[s.id] if e.origin != "rule" and e.category != "accuracy/untranslated"]
            n += 1
    return n


@dataclass
class ReviseResult:
    outs: dict[str, str]  # 保护态最新文本
    finals: dict[str, FinalText]  # 最终态最新文本（已还原 + 口癖）
    errs: dict[str, list[MQMError]]
    scores: dict[str, list[MQMError]]
    stats: Counter = field(default_factory=Counter)
    edit_accounting: Counter = field(default_factory=Counter)
    accepted_info: dict[str, list[dict]] = field(default_factory=dict)
    rejected_info: dict[str, list[dict]] = field(default_factory=dict)
    verify_failed_count: int = 0


async def revise_group(
    segs: list[Segment],
    outs: dict[str, str],
    prot: dict[str, Protected],
    lang: str,
    ctx,
    errs: dict[str, list[MQMError]],
    scores: dict[str, list[MQMError]],
    *,
    tr: TranslatorAgent,
    rv: ReviewerAgent | None,
    glossary: dict[str, str],
    thr: float = 5.0,
    max_rounds: int = 2,
    verify: bool = True,
    rule_fix: bool = True,
    retranslate: bool = True,
    voice_transforms: bool = True,
    brief: str = "",
    prev: list[tuple[Segment, str]] | None = None,
    prev_fn=None,
    editor_cls=EditorAgent,
    log_tag: str = "revise",
) -> ReviseResult:
    """统一多轮修订核心（pipeline._lang_flow 与 fix.fix_run 共用）。
    - outs 存保护态（ProtectedText），finals 存最终态（FinalText）；
    - Editor 在保护态上改稿；
    - 规则 QA 与 Reviewer（含 compare_pair）统一检查最终态（已还原 + 口癖）；
    - 候选按 decide_accept 分层采纳；最后仍有中文残留走共用 retranslate_untranslated。
    """
    kb = ctx.kb
    by_id = {s.id: s for s in segs}
    to_final = lambda s, ptxt: finalize_text(prot[s.id], ptxt, s.speaker, lang, kb, voice_transforms)  # noqa: E731
    check = lambda s, ptxt: check_protected_and_final(s.id, s.text, ptxt, to_final(s, ptxt), lang, kb, prot[s.id], s.speaker, s.kind)  # noqa: E731
    trigger = lambda v: v if rule_fix else [e for e in v if e.origin != "rule"]  # noqa: E731

    finals: dict[str, FinalText] = {s.id: to_final(s, outs.get(s.id, "")) for s in segs}
    res = ReviseResult(outs=outs, finals=finals, errs=errs, scores=scores)

    for rnd in range(max_rounds):
        bad = [by_id[s.id] for s in segs if pen(trigger(errs[s.id])) >= thr]
        if not bad:
            break
        try:
            ed = editor_cls(ctx, lang)
            fixed = await ed.run(bad, {s.id: prot[s.id].text for s in bad}, outs, errs, glossary,
                                 attempt=rnd, prev=prev, brief=brief)
        except Exception as ex:  # noqa: BLE001
            print(f"[{log_tag}] {lang} editor failed on {bad[0].id}: {ex}")
            break
        cand = {i: t for i, t in fixed.items() if i in outs and t and t != outs[i]}
        if not cand:
            continue
        if not verify:
            res.stats["edits"] += len(cand)
            for i, t in cand.items():
                outs[i] = ProtectedText(t)
                finals[i] = to_final(by_id[i], t)
                errs[i] = check(by_id[i], t)
                scores[i] = list(errs[i])
            continue

        cand_finals = {i: to_final(by_id[i], t) for i, t in cand.items()}
        new_errs = {i: check_protected_and_final(i, by_id[i].text, t, cand_finals[i], lang, kb, prot[i],
                                                 by_id[i].speaker, by_id[i].kind)
                    for i, t in cand.items()}
        if rv is not None:
            try:
                # B1+B2：Reviewer 统一审最终态文本（与 omt eval judge 完全一致）
                for e in await rv.run([by_id[i] for i in cand], cand_finals):
                    new_errs[e.seg_id].append(e)
            except Exception as ex:  # noqa: BLE001 —— 复核失败：这一轮候选都不采用
                print(f"[{log_tag}] verify failed: {ex}")
                res.verify_failed_count += len(cand)
                res.stats["verify_failed"] += len(cand)
                continue

        for i, t in cand.items():
            o_cats, n_cats = _serious_cats(scores[i]), _serious_cats(new_errs[i])
            res.edit_accounting["candidates"] += 1
            res.edit_accounting["targeted_errors"] += sum(o_cats.values())
            res.edit_accounting["fixed_errors"] += sum((o_cats - n_cats).values())
            res.edit_accounting["regressed_lines"] += bool(n_cats - o_cats)
            res.stats["candidates"] += 1

            ok, path, pair_detail = await decide_accept(by_id[i], finals[i], cand_finals[i],
                                                        scores[i], new_errs[i], errs[i], rv)
            res.edit_accounting["accepted" if ok else "rejected"] += 1
            if ok:
                outs[i] = ProtectedText(t)
                finals[i] = cand_finals[i]
                errs[i] = new_errs[i]
                scores[i] = new_errs[i]
                res.stats["edits"] += 1
                res.stats["accepted"] += 1
                res.stats[f"accepted_{path}"] += 1
                res.accepted_info.setdefault(i, []).append({"round": rnd, "path": path,
                                                          **({"pair": pair_detail} if pair_detail else {})})
            else:
                res.stats["rejected"] += 1
                res.stats[f"rejected_{path}"] += 1
                res.rejected_info.setdefault(i, []).append({
                    "round": rnd, "reason": path, "text": str(cand_finals[i]),
                    "old_score": [_fmt(e) for e in scores[i]],
                    "new_score": [_fmt(e) for e in new_errs[i]],
                    **({"pair": pair_detail} if pair_detail else {}),
                })

    if retranslate:
        n_ret = await retranslate_untranslated(segs, outs, errs, tr, prot, check, brief=brief, prev_fn=prev_fn)
        if n_ret:
            res.stats["retranslated"] += n_ret
            for s in segs:
                finals[s.id] = to_final(s, outs.get(s.id, ""))
    return res
