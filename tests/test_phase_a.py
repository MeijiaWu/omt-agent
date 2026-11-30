"""A 阶段修复（A1–A7）与 L3 硬指标门禁的回归测试（全部使用自编假数据）。"""
from __future__ import annotations

import pytest

import asyncio
import json
import subprocess
import sys
from pathlib import Path

from omt.agents.review import EditorAgent, ReviewerAgent
from omt.compare import compare, render_compare
from omt.data import Segment, dump_jsonl
from omt.evaluate import dedup_errors, evaluate
from omt.kb.store import Character, KnowledgeBase, Term
from omt.markup import protect
from omt.pipeline import build_ctx, load_config
from omt.revise import decide_accept, retranslate_untranslated
from omt.qa.checks import check_segment
from omt.qa.mqm import MQMError
from omt.qa.release import release_check

ROOT = Path(__file__).resolve().parent.parent


def _mini_kb() -> KnowledgeBase:
    kb = KnowledgeBase()
    kb.style = {
        "ja": {"language": "Japanese", "punctuation": ["三点リーダーは「……」"]},
        "en": {"language": "English", "punctuation": ["No full-width punctuation."]},
    }
    kb.add_term(Term(zh="白厄", en="Phainon", ja="ファイノン", type="character", status="curated",
                     note="Do not transliterate as Baie"))
    kb.characters["白厄"] = Character(zh="白厄", en="Phainon", ja="ファイノン", status="curated",
                                      ja_first_person="僕", voice={"ja": "丁寧で誠実", "en": "Warm and earnest"})
    return kb


class _StubPairReviewer:
    """可控的成对比较桩：seq 依次返回两次 _once 的结果 (old_first_winner, new_first_winner)。"""
    def __init__(self, wins: bool, detail: dict):
        self._wins = wins
        self._detail = detail
        self.calls = 0

    async def compare_pair(self, seg, old_text, new_text, errors):
        self.calls += 1
        return self._wins, self._detail


# ---------- A1: 分层采纳 + 双向成对比较 ----------

def test_a1_rule_fix_accepts_and_tiebreaks_llm_critical():
    seg = Segment(id="1", text="我们出发吧。", speaker="白厄")
    old_e = [MQMError("1", "ja", "character_voice", "major", "我々", "use 僕たち", "rule")]
    # ① 规则修对了、LLM 没报新增 critical → 直接采纳，不调成对比较
    rv = _StubPairReviewer(False, {"old_first": "A", "new_first": "B", "wins": False})
    ok, path, _ = asyncio.run(decide_accept(seg, "我々は行く。", "僕たちは行く。", old_e, [], old_e, rv))
    assert ok and path == "rule_accept" and rv.calls == 0

    # ② 规则修对了、LLM 误报 critical 误译 → 转成对比较，两次都选候选 → 采纳
    new_e_crit = [MQMError("1", "ja", "accuracy/mistranslation", "critical", "行く", "bad", "llm")]
    rv_win = _StubPairReviewer(True, {"old_first": "B", "new_first": "A", "wins": True})
    ok, path, det = asyncio.run(decide_accept(seg, "我々は行く。", "僕たちは行く。", old_e, new_e_crit, old_e, rv_win))
    assert ok and path == "rule_tiebreak_accept" and det["wins"] and rv_win.calls == 1

    # ③ 规则修对了但新增了 minor 标点 → 不误拒，采纳
    new_e_minor = [MQMError("1", "ja", "locale_convention", "minor", "", "punct", "rule")]
    ok, path, _ = asyncio.run(decide_accept(seg, "我々は行く。", "僕たちは行く...", old_e, new_e_minor, old_e, rv))
    assert ok and path == "rule_accept"


def test_a1_semantic_tie_pairwise_accept_and_inconsistent_reject():
    seg = Segment(id="2", text="当然不是。", speaker="白厄")
    hints = [MQMError("2", "ja", "accuracy/mistranslation", "critical", "もちろん", "reversed", "llm")]
    # 独立打分打平（两边 0 分），双向成对两次都选候选 → 采纳
    rv_win = _StubPairReviewer(True, {"old_first": "B", "new_first": "A", "wins": True})
    ok, path, det = asyncio.run(decide_accept(seg, "もちろんです。", "もちろん違います。", [], [], hints, rv_win))
    assert ok and path == "pair_accept" and det["wins"]

    # 两次顺序结论不一致 → 拒绝
    rv_split = _StubPairReviewer(False, {"old_first": "B", "new_first": "B", "wins": False})
    ok, path, det = asyncio.run(decide_accept(seg, "もちろんです。", "もちろん違います。", [], [], hints, rv_split))
    assert not ok and path == "no_gain" and det["old_first"] == "B" and det["new_first"] == "B"


def test_a1_rejects_new_rule_error_even_with_same_count():
    seg = Segment(id="3", text="白厄走吧。", speaker="白厄")
    old_e = [MQMError("3", "ja", "terminology/wrong_term", "major", "白厄", "expected", "rule")]
    # 修掉术语错但引入了一个不同类别的规则 major（总数都是 1）→ 按集合校验拒绝
    new_e = [MQMError("3", "ja", "accuracy/untranslated", "major", "走吧", "zh", "rule")]
    ok, path, _ = asyncio.run(decide_accept(seg, "Baie、行こう。", "ファイノン、走吧。", old_e, new_e, old_e, None))
    assert not ok and path == "rule_regression"


def test_a1_compare_pair_real_swap_calls(tmp_path):
    """验证 ReviewerAgent.compare_pair 真的交换 A/B 调了两次，只有 B + A 才算赢。"""
    cfg = load_config(ROOT / "config/default.yaml")
    cfg["cache_dir"] = str(tmp_path / "cache")
    ctx = build_ctx(cfg, _mini_kb(), "mock")
    rv = ReviewerAgent(ctx, "ja")
    seg = Segment(id="p1", text="当然不是。", speaker="白厄")
    hints = [MQMError("p1", "ja", "accuracy/mistranslation", "critical", "もちろん", "reversed", "llm")]

    # 两次分别回 B 和 A → wins=True
    seq = iter([{"winner": "B"}, {"winner": "A"}])
    async def fake_ask(*args, **kwargs):
        return next(seq)
    rv.ask = fake_ask
    wins, det = asyncio.run(rv.compare_pair(seg, "もちろんです。", "もちろん違います。", hints))
    assert wins and det == {"old_first": "B", "new_first": "A", "wins": True}

    # 两次都回 A（位置偏置）→ wins=False
    seq2 = iter([{"winner": "A"}, {"winner": "A"}])
    rv.ask = lambda *a, **kw: asyncio.sleep(0, result=next(seq2))
    wins2, det2 = asyncio.run(rv.compare_pair(seg, "もちろんです。", "もちろん違います。", hints))
    assert not wins2 and det2 == {"old_first": "A", "new_first": "A", "wins": False}


# ---------- A2: JA 整句中文残留升级 critical ----------

def test_a2_ja_untranslated_severity_upgrade():
    kb = _mini_kb()
    # 整句/大半句残留（≥4 汉字且占比 ≥50%）→ critical
    e_full = check_segment("1", "这件事情以后再说吧。", "这件事情以后再说。", "ja", kb)
    assert any(e.category == "accuracy/untranslated" and e.severity == "critical" for e in e_full)

    # 无假名且连续 ≥8 汉字、≥4 种不同字 → critical
    e_nokana = check_segment("2", "世界尽头的秘密。", "世界尽头秘密所在之处。", "ja", kb)
    assert any(e.category == "accuracy/untranslated" and e.severity == "critical" for e in e_nokana)

    # 故障字单字重复（<4 种不同字）→ 不误升 critical
    e_glitch = check_segment("3", "滋滋滋……", "運運運運運運運運運…", "ja", kb)
    assert not any(e.category == "accuracy/untranslated" for e in e_glitch)

    # 夹杂少量中文（占比 <50%）→ 保持 major
    e_part = check_segment("4", "意思是我们现在就得赶紧出发。", "意思是、私たちは今すぐ出発しなければならないのです。", "ja", kb)
    untr = [e for e in e_part if e.category == "accuracy/untranslated"]
    assert untr and all(e.severity == "major" for e in untr)


# ---------- A3: eval 计入标签错误 ----------

def test_a3_eval_counts_markup_critical_same_as_release():
    kb = _mini_kb()
    rows = [{"id": "m1", "scene_id": "s1", "order": 1, "speaker": "白厄", "kind": "dialogue",
             "zh": "你好，{NICKNAME}！", "en": "Hello!", "ja": "こんにちは！"}]
    rep = asyncio.run(evaluate(rows, kb, ["en", "ja"], ctx=None))
    gate = release_check(rows, ["en", "ja"])
    assert not gate["en"]["release_ready"] and not gate["ja"]["release_ready"]
    for lang in ("en", "ja"):
        assert rep[lang]["mqm"]["by_severity"].get("critical", 0) >= 1
        assert "markup" in rep[lang]["mqm"]["by_category"]


# ---------- A4: 规则与 judge 重复扣分去重（且不删原始条目） ----------

def test_a4_dedup_errors_preserves_raw_llm_entries(tmp_path):
    errs = [
        MQMError("1", "ja", "terminology/wrong_term", "major", "白厄", "expected", "rule"),
        MQMError("1", "ja", "terminology/wrong_term", "critical", "Baie", "wrong name", "llm"),
        MQMError("1", "ja", "accuracy/mistranslation", "major", "行く", "wrong", "llm"),
    ]
    raw_n, active_n = dedup_errors(errs)
    assert raw_n == 3 and active_n == 2
    # 术语类规则优先，judge 同类标 deduped=True 但仍在列表里
    assert not errs[0].deduped and errs[1].deduped and not errs[2].deduped
    assert errs[1].to_dict().get("deduped") is True
    assert "deduped" not in errs[0].to_dict()

    # compare 总分跳过 deduped，但 --origin llm 仍读得到原始 judge 错误
    for name in ("a", "b"):
        d = tmp_path / name
        d.mkdir()
        dump_jsonl([{"id": "1", "scene_id": "s1", "order": 1, "zh": "白厄走了。", "ja": "Baie行った。"}],
                   d / "translations.jsonl")
        (d / "report.json").write_text(json.dumps({"_eval_fingerprint": {"kb": "k", "code": "c", "judge": None}}))
    dump_jsonl([e.to_dict() for e in errs], tmp_path / "a/eval_errors.jsonl")
    dump_jsonl([], tmp_path / "b/eval_errors.jsonl")

    cmp_all = compare(tmp_path / "a", tmp_path / "b", ["ja"], origin=None)
    cmp_llm = compare(tmp_path / "a", tmp_path / "b", ["ja"], origin="llm")
    assert cmp_all["ja"]["by_category"]["terminology/wrong_term"]["count_a"] == 1
    assert cmp_llm["ja"]["by_category"]["terminology/wrong_term"]["count_a"] == 1
    assert "identical_lines_errors" in cmp_all["ja"]
    md = render_compare(cmp_all, "a", "b")
    assert "噪声检查" in md


# ---------- A5: EditorAgent 补齐 L0 style / 角色卡 / 术语 note / 说话人 / 前 3 行 ----------

def test_a5_editor_prompt_has_full_context(tmp_path):
    cfg = load_config(ROOT / "config/default.yaml")
    cfg["cache_dir"] = str(tmp_path / "cache")
    ctx = build_ctx(cfg, _mini_kb(), "mock")
    ed = EditorAgent(ctx, "ja")
    seen = {}

    async def capture(system, user, **kw):
        seen["system"], seen["user"] = system, user
        return {"translations": [{"id": "s2", "text": "ファイノン、行くよ。"}]}

    ed.ask = capture
    s1 = Segment(id="s1", text="准备好了吗？", speaker="白厄")
    s2 = Segment(id="s2", text="白厄走吧。", speaker="白厄")
    err = {"s2": [MQMError("s2", "ja", "terminology/wrong_term", "major", "白厄", "expected")]}
    asyncio.run(ed.run([s2], {"s2": "白厄走吧。"}, {"s2": "Baie行こう。"}, err, {"白厄": "ファイノン"},
                       attempt=0, prev=[(s1, "準備はいい？")]))
    assert "三点リーダー" in seen["system"]  # L0 style
    assert "白厄" in seen["user"] and "丁寧で誠実" in seen["user"]  # speaker + character card
    assert "Do not transliterate as Baie" in seen["user"]  # term note
    assert "準備はいい？" in seen["user"]  # preceding lines


# ---------- A6: 共用单行重翻兜底保留非规则错误 ----------

def test_a6_retranslate_untranslated_keeps_non_rule_errors():
    seg = Segment(id="r1", text="好的，走吧。", speaker="白厄")
    outs = {"r1": "好的，走吧。"}
    errs = {"r1": [
        MQMError("r1", "ja", "accuracy/untranslated", "critical", "好的", "zh", "rule"),
        MQMError("r1", "ja", "style/register", "minor", "x", "keep me", "llm"),
    ]}

    seen = {}

    class StubTr:
        async def run(self, chunk, prot, brief, prev, temperature=0.2, extra_note=""):
            seen["temperature"], seen["extra_note"] = temperature, extra_note
            return {"r1": "よし、行こう。"}

    check = lambda s, t: [] if "行こう" in t else [MQMError("r1", "ja", "accuracy/untranslated", "critical", "好的", "zh", "rule")]
    n = asyncio.run(retranslate_untranslated([seg], outs, errs, StubTr(), {"r1": protect(seg.text)}, check))
    assert n == 1 and outs["r1"] == "よし、行こう。"
    assert seen["temperature"] == 0.5 and "好的" in seen["extra_note"]
    assert len(errs["r1"]) == 1 and errs["r1"][0].category == "style/register" and errs["r1"][0].origin == "llm"

    # 第 1 次（temp=0.5）仍残留中文时，自动升温度到 0.7 做第 2 次重试
    temps = []

    class RetryTr:
        async def run(self, chunk, prot, brief, prev, temperature=0.2, extra_note=""):
            temps.append(temperature)
            return {"r1": "好的，走吧。" if len(temps) == 1 else "よし、行こう。"}

    outs2 = {"r1": "好的，走吧。"}
    errs2 = {"r1": [MQMError("r1", "ja", "accuracy/untranslated", "critical", "好的", "zh", "rule")]}
    n2 = asyncio.run(retranslate_untranslated([seg], outs2, errs2, RetryTr(), {"r1": protect(seg.text)}, check))
    assert n2 == 1 and outs2["r1"] == "よし、行こう。" and temps == [0.5, 0.7]


# ---------- L3 硬指标门禁脚本测试 ----------

@pytest.mark.skip(reason="scripts/ 不随公开版提供")
def test_l3_gate_script(tmp_path):
    run = tmp_path / "r"
    run.mkdir()
    (run / "release.json").write_text(json.dumps({"en": {"release_ready": True}, "ja": {"release_ready": True}, "release_ready": True}))
    (run / "run_log.json").write_text(json.dumps({"failed_chunks": [], "summary": {"edit_stats": {"regression_rate": 0.08}}}))
    (run / "report.kb8.json").write_text(json.dumps({"en": {"judge_coverage": 1.0}, "ja": {"judge_coverage": 1.0}}))
    (run / "eval_errors.kb8.jsonl").write_text("")

    cmd = [sys.executable, str(ROOT / "scripts/check_l3_gate.py"), "-r", str(run), "--tags", "kb8"]
    assert subprocess.run(cmd, check=False).returncode == 0

    # regression_rate 超标 → 拦截
    (run / "run_log.json").write_text(json.dumps({"failed_chunks": [], "summary": {"edit_stats": {"regression_rate": 0.25}}}))
    assert subprocess.run(cmd, check=False).returncode == 1
