"""定点修订（omt fix）：只改有问题的行，其余原样保留。

发布评测之后用：选出「当前规则 QA 有 major 以上错误」或「judge 报了 critical」的行，
按场景分组交给 Editor（带上错误说明），候选经 规则 QA + Reviewer 复核，严格变好才采用（pipeline.better），
两轮还没修好的中文残留再逐行重译一次。和流水线内的修订闭环是同一套采用规则。

注意：judge 的错误只用来选目标、给 Editor 当提示。采用与否：旧译文和候选都由流水线内的同一个 Reviewer
评分（规则 QA + Reviewer），同口径比较；任一次评分失败就保留旧译文。所以 judge 报了、Reviewer 不认的错误
不会让候选被采用。采用后要重新跑 omt eval（两个 judge）确认，不能直接拿 fix_log 里的数当结果。
同一去重组（pipeline.dedup_key）里旧译文相同的行，改动会同步过去，避免副本分叉。
"""
from __future__ import annotations

import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from .agents.review import EditorAgent, ReviewerAgent
from .agents.translator import TranslatorAgent
from .compare import load_errors
from .data import Segment, dump_jsonl
from .evaluate import load_rows
from .markup import ProtectedText, finalize_text, protect, reprotect
from .pipeline import build_ctx, dedup_key
from .qa.checks import check_protected_and_final
from .qa.mqm import MQMError
from .qa.release import release_check
from .revise import _fmt, pen as _pen, revise_group

SEV_RANK = {"minor": 0, "major": 1, "critical": 2}


def _judge_errors(run: Path, tags: list[str | None], min_sev: str) -> dict[tuple[str, str], list[MQMError]]:
    """各 judge 报的 LLM 错误（≥ min_sev），按 (id, lang) 合并、按 类别+片段 去重。"""
    out: dict[tuple[str, str], list[MQMError]] = defaultdict(list)
    seen = set()
    for tag in tags:
        try:
            errs = load_errors(run, tag)
        except FileNotFoundError:
            print(f"[fix] no eval_errors for tag {tag!r}, skipped")
            continue
        for e in errs:
            if e.get("origin") != "llm" or SEV_RANK.get(e.get("severity"), 0) < SEV_RANK[min_sev]:
                continue
            sid = e.get("seg_id") or e.get("id")
            key = (sid, e["lang"], e["category"], e.get("span", ""))
            if key in seen:
                continue
            seen.add(key)
            out[(sid, e["lang"])].append(MQMError(sid, e["lang"], e["category"], e["severity"],
                                                  e.get("span", ""), e.get("note", ""), origin="llm"))
    return out


async def fix_run(cfg: dict, kb, run: str | Path, out: str | Path, tags: list[str | None],
                  min_sev: str = "critical", backend: str | None = None, group: int = 10) -> dict:
    run, out = Path(run), Path(out)
    rows = load_rows(run / "translations.jsonl")
    row_by_id = {r["id"]: r for r in rows}
    ctx = build_ctx(cfg, kb, backend)
    p_cfg = cfg.get("pipeline", {})
    langs = p_cfg.get("langs", ["en", "ja"])
    thr = p_cfg.get("edit_threshold", 5)
    judge = _judge_errors(run, tags, min_sev)
    segs = {r["id"]: Segment(id=r["id"], text=r["zh"], scene_id=r.get("scene_id") or "_noscene",
                             order=r.get("order") or 0, speaker=r.get("speaker"), kind=r.get("kind") or "dialogue")
            for r in rows}
    prot = {i: protect(s.text) for i, s in segs.items()}
    log: dict = {"source_run": str(run), "tags": tags, "min_severity": min_sev, "lines": [], "stats": {}}
    new_text = {lang: {} for lang in langs}

    # B5：从 run_log.json / source_run_log.json 加载保存过的场景摘要（如有）
    scene_briefs: dict[str, str] = {}
    for log_name in ("run_log.json", "source_run_log.json"):
        lp = run / log_name
        if lp.exists():
            try:
                for ch in json.loads(lp.read_text(encoding="utf-8")).get("chunks") or []:
                    if ch.get("brief") and ch.get("scene") not in scene_briefs:
                        scene_briefs[ch["scene"]] = ch["brief"]
            except Exception:  # noqa: BLE001
                pass
            if scene_briefs:
                break

    voice_flag = p_cfg.get("voice_transforms", True)
    dedup_dlg = p_cfg.get("dedup_dialogue", False)

    for lang in langs:
        cur = {r["id"]: ProtectedText(reprotect(prot[r["id"]], r.get(lang) or "")) for r in rows}
        finals = {r["id"]: finalize_text(prot[r["id"]], cur[r["id"]], segs[r["id"]].speaker, lang, kb, voice_flag)
                  for r in rows}
        check = lambda s, ptxt, ftxt=None: check_protected_and_final(  # noqa: E731
            s.id, s.text, ptxt,
            ftxt if ftxt is not None else finalize_text(prot[s.id], ptxt, s.speaker, lang, kb, voice_flag),
            lang, kb, prot[s.id], s.speaker, s.kind,
        )
        # 同场景按 order 排序，用于给 Editor / 重翻提供前 3 行当前译文（A5、A6）
        scene_rows: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            scene_rows[segs[r["id"]].scene_id].append(r)
        for rs in scene_rows.values():
            rs.sort(key=lambda r: segs[r["id"]].order)
        pos_in_scene = {r["id"]: idx for rs in scene_rows.values() for idx, r in enumerate(rs)}

        def _prev_lines(s: Segment) -> list[tuple[Segment, str]]:
            rs = scene_rows[s.scene_id]
            idx = pos_in_scene[s.id]
            return [(segs[r["id"]], str(finals[r["id"]])) for r in rs[max(0, idx - 3):idx]]

        errs, why = {}, {}
        for r in rows:
            s = segs[r["id"]]
            rule = check(s, cur[s.id], finals[s.id])
            j = judge.get((s.id, lang), [])
            if _pen(rule) >= thr or j:
                errs[s.id] = rule + j
                why[s.id] = "rule+judge" if (_pen(rule) >= thr and j) else ("rule" if j == [] else "judge")
        by_scene = defaultdict(list)
        for i in errs:
            by_scene[segs[i].scene_id].append(segs[i])
        groups = [g[k:k + group] for g in by_scene.values() for k in range(0, len(g), group)]
        st = Counter(targets=len(errs))
        before = {i: list(v) for i, v in errs.items()}
        tr = TranslatorAgent(ctx, lang)
        rv = ReviewerAgent(ctx, lang)
        rejected: dict[str, list] = {}
        accepted_info: dict[str, list] = {}
        for g in groups:
            g = sorted(g, key=lambda s: s.order)
            gloss = tr.chunk_glossary(g)
            g_prev = _prev_lines(g[0])
            g_brief = scene_briefs.get(g[0].scene_id, "")
            # 旧译文的同口径分数：最终态规则 QA + 同一个 Reviewer 审最终态（B1+B2）
            score = {s.id: check(s, cur[s.id], finals[s.id]) for s in g}
            try:
                for e in await rv.run(g, {s.id: finals[s.id] for s in g}):
                    score[e.seg_id].append(e)
            except Exception as ex:  # noqa: BLE001 —— 旧译文评不了分就没法比较，整组保留旧译文
                print(f"[fix] {lang} review of old text failed on {g[0].id}: {ex}")
                st["review_failed"] += len(g)
                continue
            res = await revise_group(
                g, cur, prot, lang, ctx, errs, score,
                tr=tr, rv=rv, glossary=gloss,
                thr=thr, max_rounds=p_cfg.get("max_edit_rounds", 2),
                verify=True, rule_fix=True, retranslate=True, voice_transforms=voice_flag,
                brief=g_brief, prev=g_prev, prev_fn=_prev_lines,
                editor_cls=EditorAgent, log_tag="fix",
            )
            finals.update(res.finals)
            for k, v in res.stats.items():
                if k != "edits":
                    st[k] += v
            accepted_info.update(res.accepted_info)
            rejected.update(res.rejected_info)
        for i in before:
            final = str(finals[i])
            old = row_by_id[i].get(lang) or ""
            if final != old:
                new_text[lang][i] = final
            log["lines"].append({"id": i, "lang": lang, "why": why[i], "changed": final != old, "zh": segs[i].text,
                                 "old": old, "new": final,
                                 "errors_before": [_fmt(e) for e in before[i]],
                                 "errors_after": [_fmt(e) for e in errs[i]],
                                 **({"accepted": accepted_info[i]} if i in accepted_info else {}),
                                 **({"rejected": rejected[i]} if i in rejected else {})})
        # 去重组同步：仅同步实际参与去重的组（B3 默认仅非对话行）
        max_len = p_cfg.get("dedup_max_len", 12)
        members = defaultdict(list)
        for r in rows:
            k = dedup_key(segs[r["id"]], max_len, dedup_dlg)
            if k:
                members[(k, r.get(lang) or "")].append(r)
        for (_, old), rs in members.items():
            src = next((r for r in rs if r["id"] in new_text[lang]), None)
            if src is None or len(rs) < 2:
                continue
            for r in rs:
                if new_text[lang].get(r["id"]) != new_text[lang][src["id"]]:
                    new_text[lang][r["id"]] = new_text[lang][src["id"]]
                    st["dedup_synced"] += 1
                    log["lines"].append({"id": r["id"], "lang": lang, "why": f"dedup_sync:{src['id']}", "changed": True,
                                         "zh": r["zh"], "old": old, "new": new_text[lang][src["id"]],
                                         "errors_before": [], "errors_after": []})
        st["changed"] = len(new_text[lang])
        st["still_major"] = sum(_pen(errs[i]) >= thr for i in before)
        log["stats"][lang] = dict(st)
        print(f"[fix] {lang}: {dict(st)}")

    out.mkdir(parents=True, exist_ok=True)
    for f in ("glossary_run.yaml", "config_used.yaml"):
        if (run / f).exists() and run != out:
            shutil.copy(run / f, out / f)
    # run_log.json 不原样复制（里面的 token / 用时是上一版的）：原件改名保留，新写一份只带失败块（门禁要用）
    src_log = json.loads((run / "run_log.json").read_text(encoding="utf-8")) if (run / "run_log.json").exists() else {}
    if src_log and run != out:
        shutil.copy(run / "run_log.json", out / "source_run_log.json")
    for r in rows:
        for lang in langs:
            if r["id"] in new_text[lang]:
                r[lang] = new_text[lang][r["id"]]
    dump_jsonl(rows, out / "translations.jsonl")
    log["stats"]["llm"] = {"calls": ctx.stats.calls, "cache_hits": ctx.stats.cache_hits,
                           "tokens_in": ctx.stats.in_tokens, "tokens_out": ctx.stats.out_tokens}
    (out / "fix_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    failed = src_log.get("failed_chunks")
    if run != out:
        (out / "run_log.json").write_text(json.dumps({"source_run": str(run), "failed_chunks": failed,
                                                      "fix_stats": log["stats"]}, ensure_ascii=False, indent=1),
                                          encoding="utf-8")
    gate = release_check(rows, langs, failed)
    (out / "release.json").write_text(json.dumps(gate, ensure_ascii=False, indent=1), encoding="utf-8")
    log["stats"]["release_ready"] = gate["release_ready"]
    return log["stats"]
