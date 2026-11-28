"""编排器：多 agent 端到端流水线。

  ┌──────────── 全局一次 ────────────┐
  │ 去重 → 分块 → TermAgent 术语预解析 │ → 冻结术语表
  └──────────────────────────────────┘
        │ 场景间并行（asyncio），场景内块顺序（承接上下文）
        ▼
  ContextAgent(场景摘要, L4) ─┬─ EN: Translator → 规则QA → Reviewer(MQM) → Editor → 规则QA
                              └─ JA: Translator → 规则QA → Reviewer(MQM) → Editor → 规则QA
        ▼
  还原占位符 → translations.jsonl + glossary_run.yaml + run_log.json
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from .agents.base import Ctx
from .agents.context import ContextAgent
from .agents.review import EditorAgent, ReviewerAgent
from .agents.terms import TermAgent
from .agents.translator import TranslatorAgent
from .data import Segment, dump_jsonl, group_scenes
from .kb.store import KnowledgeBase
from .llm.backends import build_client
from .llm.base import EmptyResponse, Stats
from .voice import apply_voice
from .markup import protect, restore
from .qa.checks import check_segment
from .qa.release import release_check

ROLES = ("context", "terms", "translate", "review", "edit", "judge")


def load_config(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def build_ctx(cfg: dict, kb: KnowledgeBase, override_backend: str | None = None) -> Ctx:
    cache = cfg.get("cache_dir")
    built = {}
    clients = {}
    for role in ROLES:
        name = override_backend or cfg["roles"].get(role) or cfg["roles"]["translate"]
        if name not in built:
            built[name] = build_client(cfg["backends"][name], f"{cache}/{name}" if cache else None)
        clients[role] = built[name]
    return Ctx(kb=kb, clients=clients, stats=Stats(), cfg=cfg)


def _pen(errs) -> float:
    return sum(e.penalty for e in errs)


def _hard(errs) -> int:
    """硬错误：critical（占位符损坏、空译文、整句照抄……）。和普通罚分分开比较：
    6 个 major（30 分）换成 1 个 critical（25 分）总分变低，但字符串可能没法用。"""
    return sum(1 for e in errs if e.severity == "critical")


def better(new, old) -> bool:
    """修订/重译的采用规则：先比硬错误数，再比罚分；必须严格变好，否则保留旧译文（回滚）。"""
    if _hard(new) != _hard(old):
        return _hard(new) < _hard(old)
    return _pen(new) < _pen(old)


# 规则可直接判定的目标类别
_RULE_TARGET_CATS = {"terminology/wrong_term", "accuracy/untranslated", "character_voice", "accuracy/addition", "markup"}


def _rule_serious(errs) -> Counter:
    return Counter((e.category, e.span) for e in errs if e.origin == "rule" and e.severity in ("major", "critical"))


def _rule_targets(errs) -> Counter:
    return Counter((e.category, e.span) for e in errs
                   if e.origin == "rule" and e.category in _RULE_TARGET_CATS and e.severity in ("major", "critical"))


def _llm_crit_mistrans(errs) -> int:
    return sum(1 for e in errs if e.origin == "llm" and e.severity == "critical"
               and e.category in ("accuracy/mistranslation", "accuracy/omission"))


async def decide_accept(seg: Segment, old_text: str, new_text: str, old_errs: list, new_errs: list,
                        hint_errs: list, reviewer: ReviewerAgent | None = None) -> tuple[bool, str, dict | None]:
    """分层采纳函数（pipeline 与 omt fix 共用）。返回 (accepted, path_or_reason, pair_detail)。
    ① 硬约束：按 (category, span) 集合校验，不能新增任何 major 以上规则错误或 critical。
    ② 规则能判定的目标：修掉至少一个规则错误且未新增规则错误 → 直接采纳；
       仅当同一 Reviewer 在候选上报了旧稿没有的新增 critical 误译/漏译时，转第 ③ 步成对比较。
    ③ 只有 judge/LLM 报的语义目标：同一 Reviewer 分别独立打分，严格变好即采纳；
       打平时做双向成对比较（交换顺序两次都选候选才采纳）。
    """
    # ① 硬约束：不可新增 major/critical 规则错，且不可新增规则 critical
    if (_rule_serious(new_errs) - _rule_serious(old_errs)):
        return False, "rule_regression", None
    if sum(1 for e in new_errs if e.origin == "rule" and e.severity == "critical") > \
       sum(1 for e in old_errs if e.origin == "rule" and e.severity == "critical"):
        return False, "rule_regression", None

    # ② 规则目标：去掉至少一个规则错误
    old_rt, new_rt = _rule_targets(old_errs), _rule_targets(new_errs)
    if old_rt - new_rt:
        if _llm_crit_mistrans(new_errs) > _llm_crit_mistrans(old_errs):
            if reviewer is None:
                return False, "worse", None
            try:
                wins, detail = await reviewer.compare_pair(seg, old_text, new_text, hint_errs)
            except Exception:  # noqa: BLE001
                return False, "pair_failed", None
            return (True, "rule_tiebreak_accept", detail) if wins else (False, "rule_tiebreak_reject", detail)
        return True, "rule_accept", None

    # ③ 语义目标：先比独立打分，打平时做双向成对比较
    if better(new_errs, old_errs):
        return True, "score_better", None
    if better(old_errs, new_errs):
        return False, "worse", None
    if reviewer is not None and hint_errs:
        try:
            wins, detail = await reviewer.compare_pair(seg, old_text, new_text, hint_errs)
        except Exception:  # noqa: BLE001
            return False, "no_gain", None
        if wins:
            return True, "pair_accept", detail
        return False, "no_gain", detail
    return False, "no_gain", None


async def retranslate_untranslated(segs: list[Segment], outs: dict[str, str], errs: dict[str, list],
                                   tr: TranslatorAgent, prot: dict, check, brief: str = "",
                                   prev_fn=None) -> int:
    """单行重翻兜底（pipeline 与 omt fix 共用）：仍有中文残留的行逐行重翻，保留非规则错误。"""
    n = 0
    for s in segs:
        if not any(e.category == "accuracy/untranslated" for e in errs.get(s.id, [])):
            continue
        p_lines = prev_fn(s) if prev_fn else []
        try:
            o = (await tr.run([s], prot, brief, p_lines)).get(s.id, "")
        except Exception:  # noqa: BLE001
            continue
        e2 = check(s, o)
        old_rule = [e for e in errs[s.id] if e.origin == "rule"]
        if o and better(e2, old_rule):
            outs[s.id] = o
            errs[s.id] = e2 + [e for e in errs[s.id] if e.origin != "rule" and e.category != "accuracy/untranslated"]
            n += 1
    return n


def dedup_key(s: Segment, max_len: int) -> tuple | None:
    """去重组的键：短文本 / 非对话类按（文本, 说话人）合并只译一次；None = 不参与去重。
    对话按说话人分开：同一句「好。」不同角色说，日语一人称/语尾可能不同。omt fix 用同一个键同步改动。"""
    if len(s.text) <= max_len or s.kind != "dialogue":
        return (s.text, s.speaker if s.kind == "dialogue" else None)
    return None


def _serious_cats(errs) -> Counter:
    return Counter(e.category for e in errs if e.severity in ("major", "critical"))


class Pipeline:
    def __init__(self, cfg: dict, kb: KnowledgeBase, backend: str | None = None):
        self.cfg = cfg
        self.p = cfg.get("pipeline", {})
        self.langs = self.p.get("langs", ["en", "ja"])
        self.ctx = build_ctx(cfg, kb, backend)
        self.kb = kb
        self.log: dict = {"chunks": [], "edits": 0}
        # 修订效果统计（Fix Rate / Regression Rate / 回滚）
        self.edit_stats = Counter()

    def _review_on(self, chunk_key: str, has_rule_errors: bool) -> bool:
        mode = self.p.get("review_mode", "all")
        if mode is False or mode is True:  # YAML 1.1 把 off/on 解析成布尔值
            mode = "all" if mode else "off"
        if mode == "all":
            return True
        if mode == "off":
            return False
        if mode == "flagged":
            return has_rule_errors
        rate = float(mode)  # 抽样率，按块哈希确定性抽样，可复现
        return has_rule_errors or int(hashlib.md5(chunk_key.encode()).hexdigest(), 16) % 1000 < rate * 1000

    async def _lang_flow(self, lang: str, chunk: list[Segment], prot, brief: str, prev) -> tuple[dict, list]:
        tr = TranslatorAgent(self.ctx, lang)
        outs = await tr.run(chunk, prot, brief, prev)
        by_id = {s.id: s for s in chunk}
        check = lambda s, text: check_segment(s.id, s.text, text, lang, self.kb, prot[s.id], s.speaker, s.kind)  # noqa: E731
        rule = {s.id: check(s, outs.get(s.id, "")) for s in chunk}
        errs = {k: list(v) for k, v in rule.items()}
        key = f"{chunk[0].scene_id}:{chunk[0].id}:{lang}"
        reviewed = self._review_on(key, any(rule.values()))
        if reviewed:
            try:
                for e in await ReviewerAgent(self.ctx, lang).run(chunk, outs):
                    errs[e.seg_id].append(e)
            except (ValueError, EmptyResponse) as ex:  # 评审输出坏了 / 空回复（重试无意义）：这一块当作没评审，
                # 只按规则修订，译文照常保留。网络错误仍然上抛成 failed_chunk（重跑时翻译走缓存，只补评审）
                print(f"[review] {key} failed: {ex}")
                self.ctx.stats.event("review_failed")
                reviewed = False
                errs = {k: list(v) for k, v in rule.items()}
        pre = [e for v in errs.values() for e in v]

        thr = self.p.get("edit_threshold", 5)
        rule_fix = self.p.get("rule_fix", True)  # false = 规则错误不触发修订（消融：只靠 LLM 反思）
        verify = self.p.get("verify_edits", True)
        glossary = tr.chunk_glossary(chunk)
        trigger = lambda v: v if rule_fix else [e for e in v if e.origin != "rule"]  # noqa: E731
        # 修订闭环：Editor 给候选 → 规则 QA（硬约束）→ 定向复核（复用 Reviewer，只看改过的行）
        # → 候选严格更好才采用，否则回滚到旧译文。没被采用的行下一轮会被要求整行重写。
        # 没评审过的块（review_mode=off/flagged）旧译文只有规则错误 → 候选也只过规则 QA，两边同口径。
        # 复核失败 → 这一轮候选全部不采用（新旧两边口径不同，比较没有意义）。
        # verify_edits=false 时跳过复核，直接采用候选，之后只按规则错误决定下一轮。
        for rnd in range(self.p.get("max_edit_rounds", 2)):
            bad = [by_id[i] for i, v in errs.items() if _pen(trigger(v)) >= thr]
            if not bad:
                break
            fixed = await EditorAgent(self.ctx, lang).run(bad, {s.id: prot[s.id].text for s in bad},
                                                          outs, errs, glossary, attempt=rnd, prev=prev)
            cand = {i: t for i, t in fixed.items() if i in outs and t and t != outs[i]}
            if not verify:
                self.log["edits"] += len(cand)
                outs.update(cand)
                errs = {s.id: check(s, outs.get(s.id, "")) for s in chunk}
                continue
            new = {i: check(by_id[i], t) for i, t in cand.items()}
            rv = ReviewerAgent(self.ctx, lang) if (cand and reviewed) else None
            if rv is not None:
                try:
                    for e in await rv.run([by_id[i] for i in cand], cand):
                        new[e.seg_id].append(e)
                except Exception as ex:  # noqa: BLE001 —— 复核失败：保留旧译文
                    print(f"[verify] {key} failed: {ex}")
                    self.ctx.stats.event("verify_failed", len(cand))
                    continue
            accepted_map: dict[str, bool] = {}
            for i, t in cand.items():
                ok, _, _ = await decide_accept(by_id[i], outs[i], t, errs[i], new[i], errs[i], rv)
                accepted_map[i] = ok
            self._edit_accounting(errs, new, cand, accepted_map)
            for i, t in cand.items():
                if accepted_map[i]:
                    outs[i], errs[i] = t, new[i]
                    self.log["edits"] += 1
        # 最后兜底：仍有中文残留的行单独逐行重译
        if self.p.get("retranslate_fallback", True):
            n_ret = await retranslate_untranslated(chunk, outs, errs, tr, prot, check, brief=brief)
            if n_ret:
                self.log["retranslated"] = self.log.get("retranslated", 0) + n_ret
        post = [e for v in errs.values() for e in v if e.severity in ("major", "critical")]
        return outs, pre, post

    def _edit_accounting(self, old: dict, new: dict, cand: dict, accepted_map: dict[str, bool] | None = None) -> None:
        """按类别比较修订前后的 major/critical 错误。
        Fix Rate = 被修掉的原有错误 / 尝试修的原有错误；Regression = 引入了新类别严重错误的候选行 / 候选行。
        统计的是 Editor 的原始表现（采用之前），回滚机制挡掉的那部分单独记在 rejected。"""
        st = self.edit_stats
        for i in cand:
            o, n = _serious_cats(old[i]), _serious_cats(new[i])
            st["candidates"] += 1
            st["targeted_errors"] += sum(o.values())
            st["fixed_errors"] += sum((o - n).values())
            st["regressed_lines"] += bool(n - o)
            ok = accepted_map[i] if accepted_map is not None else better(new[i], old[i])
            st["accepted" if ok else "rejected"] += 1

    async def _safe_flow(self, lang, chunk, prot, brief, prev):
        """单块失败只影响这一块：译文留空并记录，重跑时只补这些块（成功的走缓存）。"""
        try:
            return await self._lang_flow(lang, chunk, prot, brief, prev)
        except Exception as e:  # noqa: BLE001
            print(f"[translate] {lang} {chunk[0].scene_id}/{chunk[0].id} failed: {e}")
            self.log.setdefault("failed_chunks", []).append({"lang": lang, "scene": chunk[0].scene_id,
                                                             "first_id": chunk[0].id, "error": str(e)[:300]})
            return {}, [], []

    async def _scene(self, chunks: list[list[Segment]], results: dict, sem: asyncio.Semaphore):
        async with sem:
            brief_prev, prev = "", {lang: [] for lang in self.langs}
            ca = ContextAgent(self.ctx)
            for chunk in chunks:
                prot = {s.id: protect(s.text) for s in chunk}
                brief = ""
                if self.p.get("scene_brief", True):
                    try:
                        b = await ca.run(chunk, brief_prev)
                    except Exception as e:  # noqa: BLE001 —— 摘要失败不影响翻译
                        print(f"[context] {chunk[0].scene_id} failed: {e}")
                        b = {}
                    brief = b.get("summary", "")
                    if brief:  # 摘要失败/为空时保留上一块的摘要，链条不断
                        brief_prev = brief
                flows = await asyncio.gather(*[self._safe_flow(lang, chunk, prot, brief, prev[lang])
                                               for lang in self.langs])
                for lang, (outs, pre_errs, post_errs) in zip(self.langs, flows):
                    for s in chunk:
                        results[s.id][lang] = apply_voice(restore(prot[s.id], outs.get(s.id, ""), lang), s.speaker, lang, self.kb) \
                            if self.p.get("voice_transforms", True) else restore(prot[s.id], outs.get(s.id, ""), lang)
                    prev[lang] = [(s, outs.get(s.id, "")) for s in chunk[-3:]]
                    self.log["chunks"].append({"scene": chunk[0].scene_id, "lang": lang, "n": len(chunk),
                                               "pre_edit_errors": [e.to_dict() for e in pre_errs],
                                               "post_edit_errors": [e.to_dict() for e in post_errs]})

    def _edit_summary(self) -> dict:
        st = dict(self.edit_stats)
        if st.get("candidates"):
            st["fix_rate"] = round(st.get("fixed_errors", 0) / max(st.get("targeted_errors", 0), 1), 3)
            st["regression_rate"] = round(st.get("regressed_lines", 0) / st["candidates"], 3)
            st["rollback_rate"] = round(st.get("rejected", 0) / st["candidates"], 3)
        return st

    def _fingerprints(self) -> dict:
        seen = {}
        for role, c in self.ctx.clients.items():
            seen.setdefault(id(c), {"roles": [], **c.fingerprint()})["roles"].append(role)
        return {",".join(v.pop("roles")): v for v in seen.values()}

    async def run(self, segs: list[Segment], out_dir: str | Path) -> dict:
        t0 = time.perf_counter()
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # 0) 去重：短文本 / 非对话类的完全重复只译一次（翻译记忆）
        max_len = self.p.get("dedup_max_len", 12)
        canon: dict[tuple, str] = {}
        alias: dict[str, str] = {}
        uniq = []
        for s in segs:
            k = dedup_key(s, max_len)
            if k and k in canon:
                alias[s.id] = canon[k]
                continue
            if k:
                canon.setdefault(k, s.id)
            uniq.append(s)

        # 1) 分块
        chunks = group_scenes(uniq, self.p.get("chunk_lines", 40))
        by_scene = defaultdict(list)
        for ch in chunks:
            by_scene[ch[0].scene_id].append(ch)

        # 2) 全局术语预解析 → 冻结
        t1 = time.perf_counter()
        ta = TermAgent(self.ctx)
        # 词频按去重前的全量语料算：去重会让高频短句里的专名看起来像长尾
        added = await ta.resolve(segs, chunks) if self.cfg.get("terms", {}).get("enabled", True) else []
        n_prov = self.kb.dump_terms(out_dir / "glossary_run.yaml", added)
        t_terms = time.perf_counter() - t1

        # 3) 场景并行翻译
        results: dict[str, dict] = defaultdict(dict)
        sem = asyncio.Semaphore(self.p.get("scene_concurrency", 8))
        await asyncio.gather(*[self._scene(chs, results, sem) for chs in by_scene.values()])
        for a, c in alias.items():
            results[a] = dict(results[c])

        # 4) 输出
        rows = []
        for s in segs:
            r = {"id": s.id, "scene_id": s.scene_id, "order": s.order, "speaker": s.speaker, "kind": s.kind,
                 "zh": s.text, **{lang: results[s.id].get(lang, "") for lang in self.langs}}
            if s.refs:
                r["refs"] = s.refs
            rows.append(r)
        dump_jsonl(rows, out_dir / "translations.jsonl")
        gate = release_check(rows, self.langs, self.log.get("failed_chunks"))
        (out_dir / "release.json").write_text(json.dumps(gate, ensure_ascii=False, indent=1), encoding="utf-8")

        st = self.ctx.stats
        wall = time.perf_counter() - t0
        summary = {
            "segments": len(segs), "unique_translated": len(uniq), "deduped": len(alias), "chunks": len(chunks),
            "terms_resolved": n_prov,
            "longtail_skipped": len(getattr(ta, "longtail_skipped", [])),
            "editor_fixed_lines": self.log["edits"],
            "retranslated_lines": self.log.get("retranslated", 0),
            "unresolved_after_edit": sum(len(c.get("post_edit_errors", [])) for c in self.log["chunks"]),
            "wall_seconds": round(wall, 2), "term_phase_seconds": round(t_terms, 2),
            "segments_per_second": round(len(segs) / max(wall, 1e-6), 2),
            "llm_calls": st.calls, "cache_hits": st.cache_hits, "failures": st.failures,
            "tokens_in": st.in_tokens, "tokens_out": st.out_tokens,
            "tokens_per_segment": round((st.in_tokens + st.out_tokens) / max(len(segs), 1), 1),
            # 等价成本：缓存命中也按当初真实生成的 token / 用时计入 → 不同配置之间可比
            "equiv_tokens": st.equiv_in + st.equiv_out, "equiv_llm_seconds": round(st.equiv_latency, 1),
            "events": dict(st.events),
            "edit_stats": self._edit_summary(),
            "release_ready": {lang: gate[lang]["release_ready"] for lang in self.langs},
            "backends": self._fingerprints(),
            "by_role": st.by_role,
        }
        (out_dir / "run_log.json").write_text(json.dumps({"summary": summary, **self.log}, ensure_ascii=False,
                                                         indent=1), encoding="utf-8")
        return summary
