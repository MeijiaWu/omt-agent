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
import ipaddress
import json
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlparse

import yaml

from .agents.base import Ctx
from .agents.context import ContextAgent
from .agents.review import EditorAgent, ReviewerAgent
from .agents.terms import TermAgent
from .agents.translator import TranslatorAgent
from .config import validate_config
from .data import Segment, dump_jsonl, group_scenes
from .kb.store import KnowledgeBase
from .llm.backends import build_client
from .llm.base import EmptyResponse, Stats
from .markup import FinalText, ProtectedText, finalize_text, protect
from .qa.checks import check_protected_and_final
from .qa.release import release_check
from .revise import revise_group

ROLES = ("context", "terms", "translate", "review", "edit", "judge")


def load_config(path: str | Path) -> dict:
    return validate_config(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def _is_local_url(url: str) -> bool:
    """只认本机 / 回环 / 私网地址；按解析后的主机名判断，不做子串匹配（防止 localhost.example.com 混过去）。"""
    host = urlparse(url or "").hostname
    if not host:
        return False
    if host == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_loopback or ip.is_private


def check_data_policy(cfg: dict, names: set[str]) -> None:
    """游戏原文不能外发：data_policy 默认 local_only，只检查这次真正要用到的后端（配置里的示例后端不受影响）。
    确需外发时，在配置里显式写 data_policy: allow_external。"""
    policy = cfg.get("data_policy", "local_only")
    if policy == "allow_external":
        return
    if policy != "local_only":
        raise ValueError(f"未知的 data_policy: {policy!r}（只支持 local_only / allow_external）")
    for name in sorted(names):
        b = cfg["backends"][name]
        kind = b.get("type")
        if kind == "mock" or (kind == "openai_compat" and _is_local_url(b.get("base_url", ""))):
            continue
        raise RuntimeError(f"data_policy=local_only：后端 {name}（type={kind}, base_url={b.get('base_url')}）"
                           "不在本机或内网，游戏原文不能发给外部服务。确需外发请在配置里显式写 data_policy: allow_external")


def _git_rev() -> str | None:
    """记录当前代码 commit（及 dirty 标记）写入 run_log 便于追溯；非 git 目录返回 None。"""
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, text=True).strip())
        return f"{sha}-dirty" if dirty else sha
    except Exception:  # noqa: BLE001
        return None


def build_ctx(cfg: dict, kb: KnowledgeBase, override_backend: str | None = None) -> Ctx:
    cache = cfg.get("cache_dir")
    built = {}
    clients = {}
    names = {override_backend or cfg["roles"].get(role) or cfg["roles"]["translate"] for role in ROLES}
    check_data_policy(cfg, names)
    for role in ROLES:
        name = override_backend or cfg["roles"].get(role) or cfg["roles"]["translate"]
        if name not in built:
            built[name] = build_client(cfg["backends"][name], f"{cache}/{name}" if cache else None)
        clients[role] = built[name]
    return Ctx(kb=kb, clients=clients, stats=Stats(), cfg=cfg)


def dedup_key(s: Segment, max_len: int, dedup_dialogue: bool = False) -> tuple | None:
    """去重组的键（B3）：默认只对非对话类行（UI/旁白/系统文本）去重，对白行留在场景上下文中翻译。
    设置 dedup_dialogue=True 可切回旧行为（≤max_len 的短对话按 (text, speaker) 去重）。"""
    if s.kind != "dialogue":
        return (s.text, None)
    if dedup_dialogue and len(s.text) <= max_len:
        return (s.text, s.speaker)
    return None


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

    async def _lang_flow(self, lang: str, chunk: list[Segment], prot, brief: str, prev) -> tuple[dict, list, list]:
        tr = TranslatorAgent(self.ctx, lang)
        raw_outs = await tr.run(chunk, prot, brief, prev)
        outs: dict[str, str] = {s.id: ProtectedText(raw_outs.get(s.id, "")) for s in chunk}
        voice_flag = self.p.get("voice_transforms", True)
        finals: dict[str, FinalText] = {
            s.id: finalize_text(prot[s.id], outs[s.id], s.speaker, lang, self.kb, voice_flag) for s in chunk
        }
        # B1+B2：保护态查 validate，最终态（已还原 + 口癖）跑规则 QA 与 Reviewer
        rule = {s.id: check_protected_and_final(s.id, s.text, outs[s.id], finals[s.id], lang, self.kb, prot[s.id],
                                                s.speaker, s.kind)
                for s in chunk}
        errs = {k: list(v) for k, v in rule.items()}
        key = f"{chunk[0].scene_id}:{chunk[0].id}:{lang}"
        reviewed = self._review_on(key, any(rule.values()))
        rv = ReviewerAgent(self.ctx, lang) if reviewed else None
        if rv is not None:
            try:
                for e in await rv.run(chunk, finals):
                    errs[e.seg_id].append(e)
            except (ValueError, EmptyResponse) as ex:
                print(f"[review] {key} failed: {ex}")
                self.ctx.stats.event("review_failed")
                reviewed = False
                rv = None
                errs = {k: list(v) for k, v in rule.items()}
        pre = [e for v in errs.values() for e in v]
        scores = {k: list(v) for k, v in errs.items()}

        res = await revise_group(
            chunk, outs, prot, lang, self.ctx, errs, scores,
            tr=tr, rv=rv, glossary=tr.chunk_glossary(chunk),
            thr=self.p.get("edit_threshold", 5),
            max_rounds=self.p.get("max_edit_rounds", 2),
            verify=self.p.get("verify_edits", True),
            rule_fix=self.p.get("rule_fix", True),
            retranslate=self.p.get("retranslate_fallback", True),
            voice_transforms=voice_flag,
            brief=brief, prev=prev, editor_cls=EditorAgent, log_tag=f"verify {key}",
        )
        self.log["edits"] += res.stats.get("edits", 0)
        if res.stats.get("retranslated"):
            self.log["retranslated"] = self.log.get("retranslated", 0) + res.stats["retranslated"]
        if res.verify_failed_count:
            self.ctx.stats.event("verify_failed", res.verify_failed_count)
        self.edit_stats.update(res.edit_accounting)
        post = [e for v in res.errs.values() for e in v if e.severity in ("major", "critical")]
        return res.finals, pre, post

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
                for lang, (finals, pre_errs, post_errs) in zip(self.langs, flows):
                    for s in chunk:
                        results[s.id][lang] = str(finals.get(s.id, ""))
                    prev[lang] = [(s, str(finals.get(s.id, ""))) for s in chunk[-3:]]
                    self.log["chunks"].append({"scene": chunk[0].scene_id, "lang": lang, "n": len(chunk),
                                               "brief": brief,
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

        # 0) 去重（B3）：默认只对非对话行去重，对白行保留在原场景上下文中
        max_len = self.p.get("dedup_max_len", 12)
        dedup_dlg = self.p.get("dedup_dialogue", False)
        canon: dict[tuple, str] = {}
        alias: dict[str, str] = {}
        uniq = []
        for s in segs:
            k = dedup_key(s, max_len, dedup_dlg)
            if k and k in canon:
                alias[s.id] = canon[k]
                continue
            if k:
                canon.setdefault(k, s.id)
            uniq.append(s)

        # 1) 分块（C2：行数 + 字符数双上限，避免长独白顶爆单槽上下文）
        chunks = group_scenes(uniq, self.p.get("chunk_lines", 40), self.p.get("chunk_chars", 1800))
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
            "git_commit": _git_rev(),
            "backends": self._fingerprints(),
            "by_role": st.by_role,
        }
        (out_dir / "run_log.json").write_text(json.dumps({"summary": summary, **self.log}, ensure_ascii=False,
                                                         indent=1), encoding="utf-8")
        return summary
