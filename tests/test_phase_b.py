"""B 阶段结构问题修复（B1–B7 + revise.py 统一）与后端数据外发策略的回归测试（全部自编假数据）。"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from omt.agents.context import SYSTEM as CONTEXT_SYSTEM
from omt.agents.review import EditorAgent, ReviewerAgent
from omt.data import Segment, dump_jsonl
from omt.evaluate import evaluate, load_rows
from omt.fix import fix_run
from omt.kb.store import Character, KnowledgeBase, Term
from omt.llm.backends import OpenAICompatClient, build_client
from omt.markup import FinalText, finalize_text, plain, protect
from omt.pipeline import Pipeline, dedup_key, load_config
from omt.qa.checks import check_segment
from omt.voice import apply_voice

ROOT = Path(__file__).resolve().parent.parent


def _kb_with_quirk() -> KnowledgeBase:
    kb = KnowledgeBase()
    kb.style = {"ja": {"language": "Japanese"}, "en": {"language": "English"}}
    kb.add_term(Term(zh="神谕", en="Oracle", ja="しんたく", type="concept", status="curated", strict=True))
    kb.characters["缇宝"] = Character(
        zh="缇宝", en="Tribbie", ja="トリビー", status="curated",
        ja_first_person="あたち", ja_kana_map={"し": "ち"}, ja_kana_keep=["よし"],
        en_alt=["Lady Tribbie"], ja_alt=["トリビー先生"],
    )
    kb.add_term(Term(zh="缇宝", en="Tribbie", ja="トリビー", type="character", status="curated",
                     en_alt=["Lady Tribbie"], ja_alt=["トリビー先生"]))
    return kb


# ---------- 后端：API key 检查 + 数据外发策略（游戏原文只在本机 / 内网处理） ----------

def test_api_key_guard_generic(monkeypatch):
    b = {"type": "openai_compat", "base_url": "http://localhost:8080/v1", "model": "m", "api_key_env": "OMT_TEST_KEY"}
    monkeypatch.delenv("OMT_TEST_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OMT_TEST_KEY"):
        build_client(b, None)
    monkeypatch.setenv("OMT_TEST_KEY", "dummy")
    assert isinstance(build_client(b, None), OpenAICompatClient)


def test_data_policy_local_only():
    from omt.pipeline import _is_local_url, build_ctx
    for url in ("http://localhost:8080/v1", "http://127.0.0.1:8080/v1", "http://[::1]:8080/v1",
                "http://10.0.0.5/v1", "http://192.168.1.20:8080/v1"):
        assert _is_local_url(url), url
    for url in ("https://api.example.com/v1", "http://localhost.example.com/v1", "http://8.8.8.8/v1", ""):
        assert not _is_local_url(url), url
    kb = KnowledgeBase()
    cfg = {"roles": {"translate": "remote"}, "backends": {
        "local": {"type": "openai_compat", "base_url": "http://localhost:8080/v1", "model": "m"},
        "remote": {"type": "openai_compat", "base_url": "https://api.example.com/v1", "model": "m"},
        "cloud": {"type": "anthropic", "model": "x"},
        "mock": {"type": "mock"}}}
    with pytest.raises(RuntimeError, match="local_only"):
        build_ctx(cfg, kb)                                   # 默认 local_only：外网后端拦截
    with pytest.raises(RuntimeError, match="local_only"):
        build_ctx(cfg, kb, "cloud")                          # 没有 base_url 的云端类型同样拦截
    build_ctx(cfg, kb, "local")                              # 只查真正用到的后端：示例后端不误伤
    build_ctx(cfg, kb, "mock")
    build_ctx({**cfg, "data_policy": "allow_external"}, kb)  # 显式放行才能外发
    with pytest.raises(ValueError, match="data_policy"):
        build_ctx({**cfg, "data_policy": "whatever"}, kb, "local")


def test_b3_dialogue_dedup_off_by_default():
    cfg = load_config(ROOT / "config/local.yaml")
    assert cfg["pipeline"].get("dedup_dialogue", False) is False   # B3：对白默认不去重（不写即为 False）


# ---------- 问题 1：三态文本形态显式区分 + 统一边界（B1 + B2） ----------

def test_b1_plain_strips_protected_and_matches_raw():
    samples = [
        "你好，{NICKNAME}！<color=#ff0000>黄金裔</color>来了。",
        "{M#他}{F#她}说：{RUBY_B#注音}正文{RUBY_E#}在这里。",
    ]
    for s in samples:
        p = protect(s)
        assert plain(p.text) == plain(s)


def test_b2_voice_protects_strict_ja_terms_and_returns_final_text():
    kb = _kb_with_quirk()
    # 「しんたく」是 strict 日文术语，含「し」，不应被替换成「ちんたく」；普通「でしょう」应变成「でちょう」
    out = apply_voice("しんたくでしょう？よし！", "缇宝", "ja", kb)
    assert "しんたく" in out and "でちょう" in out and "よし" in out
    ft = finalize_text(protect("神谕吧？"), "しんたくでしょう？", "缇宝", "ja", kb, True)
    assert isinstance(ft, FinalText) and "しんたくでちょう" in ft


def test_b1_reviewer_sees_final_text_not_protected_tokens(tmp_path, monkeypatch):
    import omt.pipeline as pl
    seen_targets = []

    class InspectReviewer(ReviewerAgent):
        async def run(self, chunk, outs):
            for s in chunk:
                seen_targets.append(outs.get(s.id, ""))
            return []

    monkeypatch.setattr(pl, "ReviewerAgent", InspectReviewer)
    cfg = load_config(ROOT / "config/default.yaml")
    cfg["cache_dir"] = str(tmp_path / "cache")
    cfg["pipeline"]["langs"] = ["en"]
    seg = Segment(id="t1", text="你好，{NICKNAME}！<color=#fff>白厄</color>。", scene_id="s1", order=1, speaker="白厄")
    asyncio.run(Pipeline(cfg, KnowledgeBase.load(ROOT / "kb"), "mock").run([seg], tmp_path / "run"))
    assert seen_targets and isinstance(seen_targets[0], FinalText)
    assert "⟦" not in seen_targets[0] and "{NICKNAME}" in seen_targets[0] and "<color=#fff>" in seen_targets[0]


# ---------- 问题 2：前置去重不再抽离对白（B3） ----------

def test_b3_dedup_only_non_dialogue_and_audit_report():
    dlg = Segment(id="1", text="好。", speaker="白厄", kind="dialogue")
    nar = Segment(id="2", text="调查结束。", speaker=None, kind="narration")
    assert dedup_key(dlg, 12) is None
    assert dedup_key(nar, 12) == ("调查结束。", None)
    assert dedup_key(dlg, 12, dedup_dialogue=True) == ("好。", "白厄")

    rows = [
        {"id": "1", "scene_id": "s1", "order": 1, "speaker": "白厄", "kind": "dialogue", "zh": "好。", "en": "Sure."},
        {"id": "2", "scene_id": "s2", "order": 1, "speaker": "白厄", "kind": "dialogue", "zh": "好。", "en": "Alright."},
    ]
    rep = asyncio.run(evaluate(rows, _kb_with_quirk(), ["en"], ctx=None))
    assert rep["en"]["audit_warnings"]["short_dialogue_variants"]["inconsistent_count"] == 1
    assert rep["en"]["mqm"]["penalty_total"] == 0.0  # 只报告不计分


# ---------- 问题 4：删 addressing + 保存场景摘要供 fix 复用（B4 + B5） ----------

def test_b4_b5_no_addressing_and_brief_persisted_for_fix(tmp_path, monkeypatch):
    assert "addressing" not in CONTEXT_SYSTEM
    cfg = load_config(ROOT / "config/default.yaml")
    cfg["cache_dir"] = str(tmp_path / "cache")
    cfg["pipeline"]["langs"] = ["ja"]
    segs = [Segment(id="s1-1", text="好的，走吧。", scene_id="s1", order=1, speaker="白厄")]
    asyncio.run(Pipeline(cfg, KnowledgeBase.load(ROOT / "kb"), "mock").run(segs, tmp_path / "run"))
    log = json.loads((tmp_path / "run/run_log.json").read_text(encoding="utf-8"))
    assert log["chunks"][0]["brief"].startswith("Scene with")

    # fix_run 读取 run_log.json 里的 brief 并传给 EditorAgent
    import omt.fix as fx
    captured = {}

    class BriefInspectEditor(EditorAgent):
        async def run(self, segs, prot_text, outs, errors, glossary, attempt=0, prev=None, brief=""):
            captured["brief"] = brief
            return {s.id: "よし、行こう。" for s in segs}

    monkeypatch.setattr(fx, "EditorAgent", BriefInspectEditor)
    # 写入一条带中文残留的行触发 fix
    dump_jsonl([{"id": "s1-1", "scene_id": "s1", "order": 1, "speaker": "白厄", "kind": "dialogue",
                 "zh": "好的，走吧。", "ja": "好的，走吧。"}], tmp_path / "run/translations.jsonl")
    asyncio.run(fix_run(cfg, KnowledgeBase.load(ROOT / "kb"), tmp_path / "run", tmp_path / "out", [None], backend="mock"))
    assert captured.get("brief", "").startswith("Scene with")


# ---------- B6：角色卡 en_alt / ja_alt 透传 ----------

def test_b6_character_alt_propagates_to_glossary_qa():
    kb = _kb_with_quirk()
    # 使用角色卡 ja_alt「トリビー先生」应通过术语检查
    errs = check_segment("c1", "缇宝来了。", "トリビー先生が来た。", "ja", kb, speaker="白厄")
    assert not any(e.category == "terminology/wrong_term" for e in errs)


# ---------- B7：规则代码注册表与 audit / enforce / off 模式 ----------

def test_b7_rule_registry_and_audit_mode():
    from omt.qa.checks import RULES
    from omt.qa.mqm import summarize
    from omt.revise import pen

    kb = _kb_with_quirk()
    assert "term.strict_missing" in RULES and "ja.zh_leftover_crit" in RULES

    # 默认 enforce：产出带 rule_id 的错误，计入 MQM 和修订罚分
    e_enf = check_segment("b1", "缇宝来了。", "誰かが来た。", "ja", kb, speaker="白厄")
    assert any(e.rule_id == "term.strict_missing" and e.mode == "enforce" for e in e_enf)
    assert summarize(e_enf, 10, 1)["penalty_total"] > 0 and pen(e_enf) > 0

    # 覆盖为 audit：仍报告，但不计入 MQM、不触发修订罚分
    e_aud = check_segment("b1", "缇宝来了。", "誰かが来た。", "ja", kb, speaker="白厄",
                          rule_overrides={"term.strict_missing": "audit"})
    assert any(e.rule_id == "term.strict_missing" and e.mode == "audit" for e in e_aud)
    assert summarize(e_aud, 10, 1)["penalty_total"] == 0.0 and pen(e_aud) == 0.0
    assert e_aud[0].to_dict()["mode"] == "audit" and e_aud[0].to_dict()["rule_id"] == "term.strict_missing"

    # 覆盖为 off：完全不报
    e_off = check_segment("b1", "缇宝来了。", "誰かが来た。", "ja", kb, speaker="白厄",
                          rule_overrides={"term.strict_missing": "off"})
    assert not any(e.rule_id == "term.strict_missing" for e in e_off)
