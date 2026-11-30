"""2026-11-27 最小修复的回归测试（见 docs/handover/05_fixes_2026-11-27.md）。只用自编假数据。"""
import asyncio
import json
from pathlib import Path

import pytest

from omt.agents.base import Ctx
from omt.agents.review import EditorAgent, ReviewerAgent
from omt.data import Segment, dump_jsonl, load_jsonl
from omt.evaluate import load_rows
from omt.kb.store import KnowledgeBase, Term
from omt.llm.base import LLMResult, Stats
from omt.pipeline import Pipeline, load_config
from omt.qa.mqm import MQMError

ROOT = Path(__file__).resolve().parents[1]


def _cfg(tmp_path, sets=()):
    from omt.cli import apply_overrides
    cfg = apply_overrides(load_config(ROOT / "config/default.yaml"), list(sets))
    cfg["cache_dir"] = str(tmp_path / "cache")
    return cfg


def _run(tmp_path, sets=(), segs=None, out="run"):
    kb = KnowledgeBase.load(ROOT / "tests/fixtures/kb")
    segs = segs or load_jsonl(ROOT / "examples/sample_scene.jsonl")
    return asyncio.run(Pipeline(_cfg(tmp_path, sets), kb, "mock").run(segs, tmp_path / out))


# ---------- 修订采纳（pipeline） ----------

class _BreakingEditor(EditorAgent):
    """把每一行都改成丢了占位符的 "x"（带标记的行会变成 critical）。"""
    async def run(self, segs, prot_text, outs, errors, glossary, attempt=0, prev=None, brief=""):
        return {s.id: "x" for s in segs}


def test_unreviewed_chunk_still_checks_candidates(tmp_path, monkeypatch):
    import omt.pipeline as pl
    monkeypatch.setattr(pl, "EditorAgent", _BreakingEditor)
    _run(tmp_path, sets=["pipeline.review_mode=off"])
    rows = load_rows(tmp_path / "run/translations.jsonl")
    marked = [r for r in rows if "<color" in r["zh"] or "{" in r["zh"]]  # 改成 "x" 会丢占位符 → critical
    assert marked and not any(r["en"] == "x" or r["ja"] == "x" for r in marked)  # 没评审的块，候选照样要过规则 QA
    # verify_edits=false 是消融用的 v3 行为（改了就采用），保持不变
    _run(tmp_path, sets=["pipeline.review_mode=off", "pipeline.verify_edits=false"], out="v3")
    assert any(r["en"] == "x" for r in load_rows(tmp_path / "v3/translations.jsonl"))


def test_verify_failure_keeps_old_text(tmp_path, monkeypatch):
    import omt.pipeline as pl

    class FailingVerifier(ReviewerAgent):  # 首轮评审正常；复核改过的行时崩
        async def run(self, chunk, outs):
            if len(chunk) > 2:
                return []
            raise RuntimeError("verifier down")

    monkeypatch.setattr(pl, "ReviewerAgent", FailingVerifier)
    s = _run(tmp_path)
    assert s["editor_fixed_lines"] == 0 and s["events"].get("verify_failed", 0) > 0


@pytest.mark.parametrize("exc", [ValueError("reply has no list field 'errors'"), "empty"])
def test_review_failure_does_not_blank_chunk(tmp_path, monkeypatch, exc):
    import omt.pipeline as pl
    from omt.llm.base import EmptyResponse
    err = EmptyResponse("empty content") if exc == "empty" else exc

    class BrokenReviewer(ReviewerAgent):
        async def run(self, chunk, outs):
            raise err

    monkeypatch.setattr(pl, "ReviewerAgent", BrokenReviewer)
    s = _run(tmp_path)
    rows = load_rows(tmp_path / "run/translations.jsonl")
    assert all(r["en"] and r["ja"] for r in rows)  # 评审坏了不能让整块译文变空
    assert s["events"].get("review_failed", 0) > 0 and s["editor_fixed_lines"] > 0  # 按规则修订照常


def test_brief_chain_survives_failure(tmp_path, monkeypatch):
    import omt.pipeline as pl
    seen = []

    class FlakyContext:
        def __init__(self, ctx):
            self.n = 0

        async def run(self, chunk, prev):
            seen.append(prev)
            self.n += 1
            if self.n == 2:
                raise RuntimeError("context down")
            return {"summary": f"S{self.n}"}

    monkeypatch.setattr(pl, "ContextAgent", FlakyContext)
    segs = [Segment(id=f"b{i}", text=f"第{i}句很长的测试台词，用来分块。", scene_id="s", order=i, speaker="白厄")
            for i in range(3)]
    _run(tmp_path, sets=["pipeline.chunk_lines=1"], segs=segs)
    assert seen == ["", "S1", "S1"]  # 第 2 块摘要失败，第 3 块仍拿到第 1 块的摘要


# ---------- LLM 输出结构 ----------

class _FakeClient:
    def __init__(self, texts):
        self.texts, self.evicted = list(texts), 0

    async def complete(self, req, stats=None):
        return LLMResult(self.texts.pop(0))

    def evict(self, req):
        self.evicted += 1


def _reviewer(texts):
    kb = KnowledgeBase()
    c = _FakeClient(texts)
    return ReviewerAgent(Ctx(kb=kb, clients={"review": c}, stats=Stats(), cfg={}), "en"), c


@pytest.mark.parametrize("bad", ['{"result": []}', '[{"id": "1"}]', '{"errors": "none"}'])
def test_reviewer_rejects_wrong_shape(bad):
    seg = [Segment(id="1", text="你好")]
    rv, c = _reviewer([bad, bad])
    with pytest.raises(ValueError):  # 以前：缺字段 = 零错误；顶层数组 = AttributeError
        asyncio.run(rv.run(seg, {"1": "Hello"}))
    assert c.evicted == 2  # 坏结果不留在缓存里
    rv, _ = _reviewer([bad, '{"errors": []}'])  # 重试一次拿到合法结果
    assert asyncio.run(rv.run(seg, {"1": "Hello"})) == []


# ---------- omt fix ----------

def _write_run(d: Path, rows):
    dump_jsonl(rows, d / "translations.jsonl")
    (d / "run_log.json").write_text(json.dumps({"summary": {"wall_seconds": 1}, "failed_chunks": []}))


def test_fix_compares_old_and_new_with_same_reviewer(tmp_path, monkeypatch):
    """judge 报了、Reviewer 不认的错误：不能因为「旧稿带 judge 罚分、新稿没有」就采用候选。"""
    import omt.fix as fx
    from omt.fix import fix_run

    class AltEditor(EditorAgent):
        async def run(self, segs, prot_text, outs, errors, glossary, attempt=0, prev=None, brief=""):
            return {s.id: outs[s.id] + " Indeed." for s in segs}

    monkeypatch.setattr(fx, "EditorAgent", AltEditor)
    run = tmp_path / "run"
    rows = [{"id": "f1", "scene_id": "s", "order": 1, "speaker": "白厄", "kind": "dialogue",
             "zh": "我们走吧。", "en": "Let's go.", "ja": "行こう。"}]
    _write_run(run, rows)
    dump_jsonl([{"seg_id": "f1", "lang": "en", "category": "accuracy/mistranslation", "severity": "major",
                 "origin": "llm", "span": "go"}], run / "eval_errors.jsonl")
    cfg = _cfg(tmp_path, ["pipeline.langs=[en]"])
    st = asyncio.run(fix_run(cfg, KnowledgeBase.load(ROOT / "tests/fixtures/kb"), run, tmp_path / "out", [None], "major", "mock"))
    assert st["en"]["targets"] == 1 and st["en"]["candidates"] > 0
    assert st["en"].get("accepted", 0) == 0 and st["en"]["changed"] == 0
    fl = json.loads((tmp_path / "out/fix_log.json").read_text())["lines"][0]
    assert fl["rejected"][0]["reason"] == "no_gain" and fl["rejected"][0]["text"].endswith("Indeed.")
    # run_log.json 不再原样复制：原件改名保留，新的一份只带失败块和本次统计
    log = json.loads((tmp_path / "out/run_log.json").read_text())
    assert log["source_run"] == str(run) and "summary" not in log and log["failed_chunks"] == []
    assert (tmp_path / "out/source_run_log.json").exists()


def test_fix_syncs_dedup_group(tmp_path, monkeypatch):
    import omt.fix as fx
    from omt.fix import fix_run

    class FirstOnlyEditor(EditorAgent):
        async def run(self, segs, prot_text, outs, errors, glossary, attempt=0, prev=None, brief=""):
            return {"d1": "よし、行こう。"} if any(x.id == "d1" for x in segs) else {}

    monkeypatch.setattr(fx, "EditorAgent", FirstOnlyEditor)
    run = tmp_path / "run"
    base = {"scene_id": "s", "speaker": "白厄", "kind": "dialogue", "zh": "好的，走吧。", "en": "OK, let's go.",
            "ja": "好的，走吧。"}  # 同一去重组的两份副本，都有中文残留
    _write_run(run, [{"id": "d1", "order": 1, **base}, {"id": "d2", "order": 2, **base}])
    cfg = _cfg(tmp_path, ["pipeline.langs=[ja]", "pipeline.dedup_dialogue=true"])
    st = asyncio.run(fix_run(cfg, KnowledgeBase.load(ROOT / "tests/fixtures/kb"), run, tmp_path / "out", [None], backend="mock"))
    out = {r["id"]: r["ja"] for r in load_rows(tmp_path / "out/translations.jsonl")}
    assert out["d1"] == "よし、行こう。" and out["d2"] == out["d1"]  # 副本不再分叉
    assert st["ja"]["dedup_synced"] >= 1


# ---------- 评测口径 / compare / refs ----------

def test_kb_fingerprint_ignores_run_glossary(tmp_path):
    from omt.evaluate import eval_fingerprint
    g1, g2 = tmp_path / "a/glossary_run.yaml", tmp_path / "b/glossary_run.yaml"
    for g, en in ((g1, "Foo"), (g2, "Bar")):
        g.parent.mkdir()
        g.write_text(f"terms:\n- {{zh: 测试词, en: {en}, status: provisional}}\n", encoding="utf-8")
    a, b = KnowledgeBase.load(ROOT / "tests/fixtures/kb", [g1]), KnowledgeBase.load(ROOT / "tests/fixtures/kb", [g2])
    assert a.fingerprint()["kb"] == b.fingerprint()["kb"]  # 每次运行自己的术语表不算口径差异
    assert a.fingerprint()["run_glossary"] != b.fingerprint()["run_glossary"]
    c = KnowledgeBase.load(ROOT / "tests/fixtures/kb", exclude=["amphoreus_official.yaml"])
    assert c.fingerprint()["kb"] != a.fingerprint()["kb"]
    fp = eval_fingerprint(a)
    assert fp["judge"] is None and len(fp["code"]) == 16


def _cmp_runs(tmp_path, fp_a, fp_b, failed_a=(), zh_b=None):
    rows = [{"id": f"{sc}{i}", "scene_id": sc, "zh": "这是一句测试用的中文台词。"} for sc in "abcd" for i in range(5)]
    for name, fp, failed in (("A", fp_a, failed_a), ("B", fp_b, ())):
        d = tmp_path / name
        rs = [dict(r) for r in rows]
        if name == "B" and zh_b:
            rs[0]["zh"] = zh_b
        dump_jsonl(rs, d / "translations.jsonl")
        dump_jsonl([{"seg_id": "a1", "lang": "en", "category": "accuracy/mistranslation", "severity": "major",
                     "origin": "llm"}], d / "eval_errors.jsonl")
        (d / "report.json").write_text(json.dumps({"_evaluated_ids": [r["id"] for r in rows], "_eval_fingerprint": fp,
                                                   "en": {"judge_failed_segments": list(failed)}}))
    return tmp_path / "A", tmp_path / "B"


def test_compare_refuses_mixed_fingerprint(tmp_path):
    from omt.compare import MixedEvalError, compare
    fp = {"kb": "k1", "code": "c1", "judge": {"model": "q"}, "run_glossary": {"g": "1"}}
    a, b = _cmp_runs(tmp_path, fp, {**fp, "kb": "k2"})
    with pytest.raises(MixedEvalError):
        compare(a, b, ["en"])
    assert compare(a, b, ["en"], allow_mixed=True)["fingerprint"] == ["kb"]
    a, b = _cmp_runs(tmp_path / "2", fp, {**fp, "run_glossary": {"g": "2"}})  # 只有本次术语表不同 → 照常比较
    assert compare(a, b, ["en"])["fingerprint"] == "match"


def test_compare_excludes_failed_and_shifted_rows(tmp_path):
    from omt.compare import compare
    fp = {"kb": "k", "code": "c", "judge": None}
    a, b = _cmp_runs(tmp_path, fp, fp, failed_a=["b0", "b1"], zh_b="插了一行之后错位的另一句。")
    rep = compare(a, b, ["en"])
    assert rep["excluded"] == {"zh_mismatch": 1, "judge_failed_en": 2}
    assert rep["common_segments"] == 19 and rep["en"]["segments"] == 17


def test_attach_refs_rejects_shifted_source(tmp_path):
    from omt.cli import attach_refs
    p = tmp_path / "refs.jsonl"
    dump_jsonl([{"id": "1", "zh": "我们出发吧", "en": "Let's go!", "match": "exact"},
                {"id": "2", "zh": "好的", "en": "Okay.", "match": "exact"},
                {"id": "3", "en": "Old ref without zh.", "match": "exact"}], p)
    rows = [{"id": "1", "zh": "我们出发吧"}, {"id": "2", "zh": "插行后这里换成了别的句子"}, {"id": "3", "zh": "随便"}]
    assert attach_refs(rows, str(p)) == (2, 1)
    assert rows[0]["refs"]["en"] == "Let's go!" and "refs" not in rows[1] and rows[2]["refs"]


# ---------- KB 备注 / 提示词 ----------

def test_evidence_never_in_prompt():
    kb = KnowledgeBase()
    kb.add_term(Term(zh="践行时", ja="践行の刻", note="noon; plain text only",
                     evidence="official JA (4/4 VO lines); ruby"))
    for lang in ("en", "ja"):
        out = kb.render_glossary(list(kb.terms.values()), lang)
        assert "VO lines" not in out and "ruby" not in out
    assert "noon; plain text only" in kb.render_glossary(list(kb.terms.values()), "ja")


def test_kb_notes_carry_no_evidence():
    """数据层：真实 KB 的 note（进提示词）里不能有出处 / 次数 / 日期 / 版本号这类证据，应写进 evidence。
    启发式检查，正则和 2026-11-27 迁移后的扫描一致；命中 E106 的失败模式（备注里的说明被模型当成指令）。"""
    import re
    pat = re.compile(r"verified|ruby|\(\d+|\d+/\d+|20\d\d-|v\d\.\d|found by|\bVO\b|Fandom|transcript", re.I)
    kb = KnowledgeBase.load(ROOT / "tests/fixtures/kb")
    bad = {z: t.note for z, t in kb.terms.items() if t.note and pat.search(t.note)}
    assert not bad, f"这些 note 里像是证据，移到 evidence：{bad}"


def test_real_prompts_carry_glossary_and_cards(tmp_path, monkeypatch):
    """MockLLM 只读 meta；这里直接检查真实模型会读到的提示词正文。"""
    from omt.llm.backends import MockLLM
    seen = []
    orig = MockLLM._call

    async def spy(self, req):
        seen.append(req)
        return await orig(self, req)

    monkeypatch.setattr(MockLLM, "_call", spy)
    _run(tmp_path)
    by_role = {}
    for r in seen:
        by_role.setdefault(r.role, []).append(r.user)
    for role in ("translate", "review"):
        text = "\n".join(by_role[role])
        assert "奥赫玛 => Okhema" in text, role  # 术语表
        assert "- 阿格莱雅 (Aglaea)" in text, role  # 角色卡
    assert not list((tmp_path / "cache").rglob("*.tmp"))  # 缓存原子写：不留临时文件


def test_mock_judge_covers_all_rows(tmp_path):
    """MockLLM 也要按 Reviewer 的格式回 judge（以前回 {}，被当成「零错误」静默通过）。"""
    from omt.evaluate import evaluate
    from omt.pipeline import build_ctx
    _run(tmp_path)
    cfg, kb = _cfg(tmp_path), KnowledgeBase.load(ROOT / "tests/fixtures/kb", [tmp_path / "run/glossary_run.yaml"])
    rep = asyncio.run(evaluate(load_rows(tmp_path / "run/translations.jsonl"), kb, ["en", "ja"], build_ctx(cfg, kb, "mock")))
    assert rep["en"]["judge_coverage"] == 1.0 and rep["ja"]["judge_coverage"] == 1.0


def test_compare_run_noise_flag(tmp_path):
    """bootstrap 不含运行间随机性：差值落在按「译文不同的行数」缩放的噪声 2σ 内 → 标注，不能当版本差异。"""
    from omt.compare import compare, judge_kind, run_noise
    assert judge_kind({"_eval_fingerprint": {"judge": {"model_path": "/m/gemma-4-31B.gguf"}}}, None) == "gemma"
    assert judge_kind({}, "gemma_kb7") == "gemma" and judge_kind({}, "kb7") == "qwen"
    full = run_noise("qwen", "ja", int(0.691 * 5511), 5511)
    assert abs(full - 0.1432) < 1e-3  # 全量 5511 行实测噪声（A7）
    assert run_noise("qwen", "ja", 0, 5500) == 0
    fp = {"kb": "k", "code": "c", "judge": None}
    a, b = _cmp_runs(tmp_path, fp, fp)
    for d, en in ((a, "A"), (b, "B")):  # 两边译文全不同、错误一样 → 差值 0，在噪声内
        rows = load_rows(d / "translations.jsonl")
        dump_jsonl([{**r, "en": en} for r in rows], d / "translations.jsonl")
    rn = compare(a, b, ["en"])["en"]["run_noise"]
    assert rn["changed_lines"] == 20 and rn["within_noise"] and rn["judge"] == "qwen"
