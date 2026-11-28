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
from .voice import apply_voice
from .markup import protect, reprotect, restore
from .pipeline import Pipeline, _pen, decide_accept, dedup_key, retranslate_untranslated
from .qa.checks import check_segment
from .qa.mqm import MQMError
from .qa.release import release_check

SEV_RANK = {"minor": 0, "major": 1, "critical": 2}


def _fmt(e: MQMError) -> str:
    return f"{e.severity} {e.category} [{e.origin}] {e.span}"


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
    pipe = Pipeline(cfg, kb, backend)
    langs = pipe.langs
    thr = pipe.p.get("edit_threshold", 5)
    judge = _judge_errors(run, tags, min_sev)
    segs = {r["id"]: Segment(id=r["id"], text=r["zh"], scene_id=r.get("scene_id") or "_noscene",
                             order=r.get("order") or 0, speaker=r.get("speaker"), kind=r.get("kind") or "dialogue")
            for r in rows}
    prot = {i: protect(s.text) for i, s in segs.items()}
    log: dict = {"source_run": str(run), "tags": tags, "min_severity": min_sev, "lines": [], "stats": {}}
    new_text = {lang: {} for lang in langs}

    for lang in langs:
        check = lambda s, t: check_segment(s.id, s.text, t, lang, kb, prot[s.id], s.speaker, s.kind)  # noqa: E731
        cur = {r["id"]: reprotect(prot[r["id"]], r.get(lang) or "") for r in rows}
        # 同场景按 order 排序，用于给 Editor / 重翻提供前 3 行当前译文
        scene_rows: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            scene_rows[segs[r["id"]].scene_id].append(r)
        for rs in scene_rows.values():
            rs.sort(key=lambda r: segs[r["id"]].order)
        pos_in_scene = {r["id"]: idx for rs in scene_rows.values() for idx, r in enumerate(rs)}

        def _prev_lines(s: Segment) -> list[tuple[Segment, str]]:
            rs = scene_rows[s.scene_id]
            idx = pos_in_scene[s.id]
            return [(segs[r["id"]], cur[r["id"]]) for r in rs[max(0, idx - 3):idx]]

        errs, why = {}, {}
        for r in rows:
            s = segs[r["id"]]
            rule = check(s, cur[s.id])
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
        tr = TranslatorAgent(pipe.ctx, lang)
        rv = ReviewerAgent(pipe.ctx, lang)
        rejected: dict[str, list] = {}
        accepted_info: dict[str, list] = {}
        for g in groups:
            g = sorted(g, key=lambda s: s.order)
            gloss = tr.chunk_glossary(g)
            todo = list(g)
            g_prev = _prev_lines(g[0])
            # 旧译文的同口径分数：规则 QA + 同一个 Reviewer 独立打分（judge 报的错只进 errs 当提示，不参与打分比较）
            score = {s.id: check(s, cur[s.id]) for s in g}
            try:
                for e in await rv.run(g, cur):
                    score[e.seg_id].append(e)
            except Exception as ex:  # noqa: BLE001 —— 旧译文评不了分就没法比较，整组保留旧译文
                print(f"[fix] {lang} review of old text failed on {g[0].id}: {ex}")
                st["review_failed"] += len(g)
                continue
            for rnd in range(pipe.p.get("max_edit_rounds", 2)):
                if not todo:
                    break
                try:
                    fixed = await EditorAgent(pipe.ctx, lang).run(todo, {s.id: prot[s.id].text for s in todo},
                                                                  cur, errs, gloss, attempt=rnd, prev=g_prev)
                except Exception as ex:  # noqa: BLE001
                    print(f"[fix] {lang} editor failed on {todo[0].id}: {ex}")
                    break
                cand = {i: t for i, t in fixed.items() if i in errs and t and t != cur[i]}
                new = {i: check(segs[i], t) for i, t in cand.items()}
                if cand:
                    try:
                        for e in await rv.run([segs[i] for i in cand], cand):
                            new[e.seg_id].append(e)
                    except Exception as ex:  # noqa: BLE001 —— 复核失败：这一轮候选都不采用
                        print(f"[fix] verify failed: {ex}")
                        st["verify_failed"] += len(cand)
                        continue
                for i, t in cand.items():
                    st["candidates"] += 1
                    ok, path, pair_detail = await decide_accept(segs[i], cur[i], t, score[i], new[i], errs[i], rv)
                    if ok:
                        cur[i], errs[i], score[i] = t, new[i], new[i]
                        st["accepted"] += 1
                        st[f"accepted_{path}"] += 1
                        accepted_info.setdefault(i, []).append({"round": rnd, "path": path,
                                                                **({"pair": pair_detail} if pair_detail else {})})
                    else:
                        st["rejected"] += 1
                        st[f"rejected_{path}"] += 1
                        rejected.setdefault(i, []).append({"round": rnd, "reason": path, "text": restore(prot[i], t, lang),
                                                           "old_score": [_fmt(e) for e in score[i]],
                                                           "new_score": [_fmt(e) for e in new[i]],
                                                           **({"pair": pair_detail} if pair_detail else {})})
                todo = [s for s in todo if _pen(errs[s.id]) >= thr]
            # 兜底：还剩中文残留的逐行重译（保留非规则错误，带前 3 行当前译文）
            n_ret = await retranslate_untranslated(g, cur, errs, tr, prot, check, brief="", prev_fn=_prev_lines)
            if n_ret:
                st["retranslated"] += n_ret
        for i in before:
            final = restore(prot[i], cur[i], lang)
            if pipe.p.get("voice_transforms", True):
                final = apply_voice(final, segs[i].speaker, lang, kb)
            old = next(r for r in rows if r["id"] == i).get(lang) or ""
            if final != old:
                new_text[lang][i] = final
            log["lines"].append({"id": i, "lang": lang, "why": why[i], "changed": final != old, "zh": segs[i].text,
                                 "old": old, "new": final,
                                 "errors_before": [_fmt(e) for e in before[i]],
                                 "errors_after": [_fmt(e) for e in errs[i]],
                                 **({"accepted": accepted_info[i]} if i in accepted_info else {}),
                                 **({"rejected": rejected[i]} if i in rejected else {})})
        # 去重组同步：组里旧译文相同的行，取（按行序）第一个改动套用到全组
        max_len = pipe.p.get("dedup_max_len", 12)
        members = defaultdict(list)
        for r in rows:
            k = dedup_key(segs[r["id"]], max_len)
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
    log["stats"]["llm"] = {"calls": pipe.ctx.stats.calls, "cache_hits": pipe.ctx.stats.cache_hits,
                           "tokens_in": pipe.ctx.stats.in_tokens, "tokens_out": pipe.ctx.stats.out_tokens}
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
