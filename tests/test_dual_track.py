"""双轨审计（轨道 A 规则 + 轨道 B 语义 judge）回归测试（全部自编假数据）。"""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from omt.agents.review import JUDGE_CATS, ReviewerAgent
from omt.data import Segment
from omt.evaluate import evaluate
from omt.kb.store import Character, KnowledgeBase, Term
from omt.pipeline import build_ctx, load_config
from omt.qa.checks import check_segment
from omt.revise import pen

ROOT = Path(__file__).resolve().parent.parent


def _kb() -> KnowledgeBase:
    kb = KnowledgeBase()
    kb.add_term(Term(zh="白厄", en="Phainon", ja="ファイノン", type="character", status="curated",
                     strict=True, note="SECRET_NOTE_DO_NOT_LEAK_TO_JUDGE"))
    kb.add_term(Term(zh="悬锋祭典", en="Kremnos Festival", ja="クレムノス祭典", type="concept",
                     status="curated", strict=False, note="SOFT_NOTE"))
    kb.characters["缇宝"] = Character(
        zh="缇宝", en="Tribbie", ja="トリビー", status="curated",
        ja_first_person="あたち", ja_kana_map={"し": "ち"},
        voice={"ja": "幼く元気な口調で、し→ち の舌足らず。一人称「あたち」。"},
        register={"ja": "常体・幼く元気な口調", "en": "casual, childlike"},
    )
    return kb


@pytest.mark.parametrize("role", ["review", "judge"])
def test_judge_prompt_excludes_notes_first_person_and_quirks(tmp_path, role):
    cfg = load_config(ROOT / "config/default.yaml")
    cfg["cache_dir"] = str(tmp_path / "cache")
    ctx = build_ctx(cfg, _kb(), "mock")
    rv = ReviewerAgent(ctx, "ja", role=role)
    seen = {}

    async def capture(system, user, **kw):
        seen["system"], seen["user"] = system, user
        return {"errors": []}

    rv.ask = capture
    seg = Segment(id="1", text="白厄参加了悬锋祭典。", speaker="缇宝")
    asyncio.run(rv.run([seg], {"1": "ファイノンがクレムノス祭典に出たよ。"}))

    assert "ファイノン" in seen["user"]  # 裸译名表保留
    assert "SECRET_NOTE_DO_NOT_LEAK_TO_JUDGE" not in seen["user"]  # 无 note
    assert "tentative" not in seen["user"]  # 无 status
    assert "常体・幼く元気な口調" in seen["user"]  # 纯语域标签保留
    assert "あたち" not in seen["user"] and "し→ち" not in seen["user"] and "一人称" not in seen["user"]  # 无一人称/口癖
    assert "style/length" not in JUDGE_CATS and "accuracy/untranslated" in JUDGE_CATS


@pytest.mark.parametrize("role", ["review", "judge"])
def test_judge_drops_disallowed_categories_without_reclassifying(tmp_path, role):
    cfg = load_config(ROOT / "config/default.yaml")
    cfg["cache_dir"] = str(tmp_path / "cache")
    ctx = build_ctx(cfg, _kb(), "mock")
    rv = ReviewerAgent(ctx, "ja", role=role)

    async def fake_ask(*a, **kw):
        return {"errors": [
            {"id": "1", "category": "terminology/wrong_term", "severity": "major", "span": "x", "note": "drop"},
            {"id": "1", "category": "character_voice", "severity": "major", "span": "y", "note": "drop"},
            {"id": "1", "category": "style/length", "severity": "minor", "span": "z", "note": "drop"},
            {"id": "1", "category": "unknown_garbage", "severity": "critical", "span": "w", "note": "drop"},
            {"id": "1", "category": "accuracy/mistranslation", "severity": "critical", "span": "m", "note": "keep"},
        ]}

    rv.ask = fake_ask
    errs = asyncio.run(rv.run([Segment(id="1", text="你好。", speaker="缇宝")], {"1": "さようなら。"}))
    assert len(errs) == 1 and errs[0].category == "accuracy/mistranslation"
    assert rv.dropped_cats["terminology/wrong_term"] == 1
    assert rv.dropped_cats["character_voice"] == 1
    assert rv.dropped_cats["style/length"] == 1
    assert rv.dropped_cats["unknown_garbage"] == 1


def test_soft_term_only_in_audit_warnings_not_scored_or_revised():
    kb = _kb()
    errs = check_segment("1", "悬锋祭典开始了。", "懸鋒祭が始まった。", "ja", kb)
    soft = [e for e in errs if e.rule_id == "term.soft_missing"]
    assert len(soft) == 1 and soft[0].mode == "audit"
    assert pen(errs) == 0.0  # 不触发修订

    rows = [{"id": "1", "scene_id": "s1", "order": 1, "speaker": "白厄", "kind": "dialogue",
             "zh": "悬锋祭典开始了。", "ja": "懸鋒祭が始まった。"}]
    rep = asyncio.run(evaluate(rows, kb, ["ja"], ctx=None))
    assert rep["ja"]["mqm"]["penalty_total"] == 0.0
    assert rep["ja"]["audit_warnings"]["rule_audit"]["term.soft_missing"] == 1


def test_length_ratio_is_audit_only_not_scored():
    kb = _kb()
    zh = "他说过。但你依然欠我这一剑。"
    ja = "ああ、聞いた。だがそれでも、お前は俺に一振りの借りがある。"
    errs = check_segment("1", zh, ja, "ja", kb)
    lr = [e for e in errs if e.rule_id == "ja.length_ratio"]
    assert len(lr) == 1 and lr[0].mode == "audit"
    assert pen(errs) == 0.0

    rows = [{"id": "1", "scene_id": "s1", "order": 1, "speaker": "", "kind": "dialogue", "zh": zh, "ja": ja}]
    rep = asyncio.run(evaluate(rows, kb, ["ja"], ctx=None))
    assert rep["ja"]["mqm"]["penalty_total"] == 0.0
    assert rep["ja"]["audit_warnings"]["rule_audit"]["ja.length_ratio"] == 1


def test_two_tracks_sum_equals_deduped_total(tmp_path, monkeypatch):
    import omt.evaluate as ev
    cfg = load_config(ROOT / "config/default.yaml")
    cfg["cache_dir"] = str(tmp_path / "cache")
    kb = _kb()
    ctx = build_ctx(cfg, kb, "mock")

    class StubJudge(ReviewerAgent):
        async def run(self, chunk, outs):
            from omt.qa.mqm import MQMError
            return [
                # 与规则同类的 untranslated → 会被 A4 去重标 deduped=True
                MQMError("1", "ja", "accuracy/untranslated", "major", "意思是", "dup", "llm"),
                # 轨道 B 独立语义错误 → 计入 semantic_llm
                MQMError("1", "ja", "accuracy/mistranslation", "major", "x", "semantic", "llm"),
            ]

    monkeypatch.setattr(ev, "ReviewerAgent", StubJudge)
    rows = [{"id": "1", "scene_id": "s1", "order": 1, "speaker": "白厄", "kind": "dialogue",
             "zh": "白厄的意思是现在就出发。", "ja": "意思是、ファイノンは出発だ。"}]
    rep = asyncio.run(evaluate(rows, kb, ["ja"], ctx=ctx))["ja"]
    tracks = rep["mqm_by_track"]
    assert tracks["kb_rule"] == 5.0 and tracks["semantic_llm"] == 5.0
    assert abs((tracks["kb_rule"] + tracks["semantic_llm"]) - rep["mqm"]["penalty_total"]) < 1e-6


def test_real_cast_yaml_registers_are_clean():
    kb = KnowledgeBase.load(ROOT / "tests/fixtures/kb")
    assert len(kb.characters) >= 5
    for zh, ch in kb.characters.items():
        assert ch.register.get("ja") and ch.register.get("en"), f"{zh} missing register"
        for bad in ("「", "」", "一人称", "し→ち", "パム", "要確認"):
            assert bad not in ch.register["ja"], f"{zh} register leaks quirk/pronoun: {ch.register['ja']}"


def test_review_confirm_mistrans_only_filters_review_major_not_judge_or_critical(tmp_path):
    cfg = load_config(ROOT / "config/default.yaml")
    cfg["cache_dir"] = str(tmp_path / "cache")
    ctx = build_ctx(cfg, _kb(), "mock")
    seg = Segment(id="1", text="你好。", speaker="缇宝")

    # role="review"：major mistranslation 被立场反转复核否决后丢弃，critical 保持直通
    rv = ReviewerAgent(ctx, "ja", role="review")
    calls = []

    async def fake_review_ask(system, user, meta=None, **kw):
        calls.append(meta)
        if (meta or {}).get("confirm_mistrans"):
            return {"keep_error": False, "reason": "acceptable paraphrase"}
        return {"errors": [
            {"id": "1", "category": "accuracy/mistranslation", "severity": "major", "span": "a", "note": "fp"},
            {"id": "1", "category": "accuracy/mistranslation", "severity": "critical", "span": "b", "note": "real"},
        ]}

    rv.ask = fake_review_ask
    errs = asyncio.run(rv.run([seg], {"1": "こんにちは。"}))
    assert len(errs) == 1 and errs[0].severity == "critical"
    assert any((m or {}).get("confirm_mistrans") for m in calls)

    # role="judge"：不触发立场反转复核（保持 judge 口径纯净）
    jd = ReviewerAgent(ctx, "ja", role="judge")
    j_calls = []

    async def fake_judge_ask(system, user, meta=None, **kw):
        j_calls.append(meta)
        return {"errors": [
            {"id": "1", "category": "accuracy/mistranslation", "severity": "major", "span": "a", "note": "keep"},
        ]}

    jd.ask = fake_judge_ask
    j_errs = asyncio.run(jd.run([seg], {"1": "こんにちは。"}))
    assert len(j_errs) == 1 and not any((m or {}).get("confirm_mistrans") for m in j_calls)
