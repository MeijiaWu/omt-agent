"""可机检的架构契约测试（Enforceable Architecture）：防止已消除的混乱回流。"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest
from pydantic import ValidationError

from omt.agents.review import JUDGE_CATS
from omt.cli import apply_overrides
from omt.config import AppConfig, validate_config
from omt.data import Segment
from omt.evaluate import _SCORING_CODE
from omt.kb.store import Character, KnowledgeBase, Term
from omt.pipeline import load_config
from omt.qa.checks import RULES
from omt.qa.mqm import CATEGORIES, WEIGHTS, error_penalty

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "omt"


# ---------- 1. 方案 B：外部边界 Pydantic 强校验 ----------

def test_all_project_configs_pass_schema():
    for p in sorted((ROOT / "config").glob("*.yaml")):
        if p.name.startswith("chapter"):
            continue
        cfg = load_config(p)
        assert isinstance(cfg, dict) and "backends" in cfg


def test_config_rejects_typo_and_undefined_role_backend():
    cfg = load_config(ROOT / "config/local.yaml")
    with pytest.raises(ValidationError):
        apply_overrides(cfg, ["pipeline.reivew_mode=off"])  # 拼错字段必须启动即报错

    bad = load_config(ROOT / "config/local.yaml")
    bad["roles"]["review"] = "nonexistent_backend"
    with pytest.raises(ValidationError, match="nonexistent_backend"):
        validate_config(bad)

    bad2 = load_config(ROOT / "config/local.yaml")
    bad2["pipeline"]["review_mode"] = 1.5
    with pytest.raises(ValidationError):
        AppConfig.model_validate(bad2)


def test_kb_and_segment_reject_unknown_fields_and_string_bools():
    with pytest.raises(ValidationError):
        Term(zh="记忆", strict="false")  # 字符串不能静默当 True
    with pytest.raises(ValidationError):
        Term(zh="记忆", unknown_field="x")
    with pytest.raises(ValidationError):
        Character(zh="白厄", unknown_field="x")
    with pytest.raises(ValidationError):
        Segment(id="1", text="你好", extra_junk=123)

    # 真实 KB 必须全量通过校验
    kb = KnowledgeBase.load(ROOT / "tests/fixtures/kb")
    assert len(kb.characters) >= 5 and len(kb.terms) > 0


# ---------- 2. 双轨与计分不变量 ----------

def test_dual_track_categories_and_rules_invariants():
    track_a_only = {
        "terminology/wrong_term", "terminology/inconsistent",
        "markup", "character_voice", "locale_convention", "style/length",
    }
    assert JUDGE_CATS.issubset(CATEGORIES)
    assert JUDGE_CATS.isdisjoint(track_a_only), f"轨道 B 越界包含轨道 A 独占类别: {JUDGE_CATS & track_a_only}"

    for rid, spec in RULES.items():
        assert spec.id == rid
        assert spec.category in CATEGORIES, f"规则 {rid} 类别非法: {spec.category}"
        assert spec.severity in WEIGHTS, f"规则 {rid} 严重度非法: {spec.severity}"
        assert spec.mode in ("enforce", "audit", "off")


def test_scoring_code_files_exist_and_penalty_is_canonical():
    for rel in _SCORING_CODE:
        assert (SRC / rel).exists(), f"_SCORING_CODE 缺少文件: {rel}"
    assert error_penalty("fluency/punctuation", "minor") == 0.1
    assert error_penalty("accuracy/mistranslation", "critical") == 25.0


# ---------- 3. 代码洁净度与合规静态约束 ----------

def test_no_forbidden_external_domains_in_src():
    forbidden = ("api.deepseek.com", "api.openai.com")
    for py in SRC.rglob("*.py"):
        txt = py.read_text(encoding="utf-8")
        for dom in forbidden:
            assert dom not in txt, f"{py.relative_to(ROOT)} 包含禁止的外部商业 API 域名 {dom}"


def test_no_dead_modules_in_core_kb():
    assert not (SRC / "kb" / "miner.py").exists()
    assert not (SRC / "kb" / "relations.py").exists()
    # scripts/ 不随公开版提供


def test_revise_has_no_typeerror_compat_hack():
    tree = ast.parse((SRC / "revise.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and isinstance(node.type, ast.Name):
            assert node.type.id != "TypeError", "revise.py 不应保留迁就旧签名的 except TypeError 兼容补丁"


def test_c2_group_scenes_respects_max_chars():
    from omt.data import group_scenes

    segs = [Segment(id=f"s{i}", text="长" * 600, scene_id="sc1", order=i) for i in range(5)]
    # 5 行 × 600 字 = 3000 字，按 max_chars=1300 应切成 3 块（2+2+1），而非 1 块
    chunks = group_scenes(segs, max_lines=40, max_chars=1300)
    assert [len(c) for c in chunks] == [2, 2, 1]
    # max_chars=0 保持纯按行数切
    assert [len(c) for c in group_scenes(segs, max_lines=40, max_chars=0)] == [5]


def test_c6_translator_max_tokens_clamped_by_slot_ctx(tmp_path):
    from omt.agents.translator import TranslatorAgent
    from omt.pipeline import build_ctx

    cfg = load_config(ROOT / "config/default.yaml")
    cfg["cache_dir"] = str(tmp_path / "cache")
    cfg["backends"]["mock"]["n_ctx_per_slot"] = 4096
    ctx = build_ctx(cfg, KnowledgeBase(), "mock")
    tr = TranslatorAgent(ctx, "ja")
    chunk = [Segment(id=f"x{i}", text="台词" * 20, scene_id="s", order=i) for i in range(30)]
    big_user = "a" * 4000
    tok = tr._max_tokens(chunk, big_user)
    assert 512 < tok == 4096 - (len(tr.system + big_user) // 2) - 256
    assert tr._max_tokens(chunk, "a" * 8000) == 512


def test_no_sensitive_files_tracked_in_git():
    import subprocess
    if not (ROOT / ".git").exists():
        return
    tracked = subprocess.check_output(["git", "-C", str(ROOT), "ls-files"], text=True).splitlines()
    for p in tracked:
        name = Path(p).name
        assert not (name == ".env" or name.startswith(".env.")), f"密钥文件被 git 跟踪: {p}"
        assert not p.startswith(("data/", ".cache/", "logs/")), f"敏感目录文件被 git 跟踪: {p}"
        assert name != "translations.jsonl", f"含原文译文文件被 git 跟踪: {p}"


def test_corrupted_cache_file_is_recovered(tmp_path):
    import asyncio
    from omt.llm.backends import MockLLM
    from omt.llm.base import LLMRequest

    cli = MockLLM(cache_dir=tmp_path / "cache")
    req = LLMRequest(system="sys", user="usr", role="context", meta={"lines": []})
    bad_file = cli.cache_dir / f"{cli._key(req)}.json"
    bad_file.write_text("{corrupted json", encoding="utf-8")

    res = asyncio.run(cli.complete(req))
    assert not res.cached and "summary" in res.text
    # 第二次应命中重建后的合法缓存
    res2 = asyncio.run(cli.complete(req))
    assert res2.cached and res2.text == res.text


def test_project_prompt_vars_parameterized_with_backward_compat(tmp_path):
    """项目/篇章名通过 cfg['project'] 参数化：默认值与原文本一致，自定义值无硬编码残留。"""
    from omt.agents.context import ContextAgent
    from omt.agents.review import EditorAgent, PAIR_SYSTEM, ReviewerAgent
    from omt.agents.terms import EXTRACT_SYSTEM, RESOLVE_SYSTEM, TermAgent
    from omt.agents.translator import TranslatorAgent
    from omt.kb.store import KnowledgeBase
    from omt.pipeline import build_ctx, load_config

    cfg = load_config(ROOT / "config/default.yaml")
    cfg["cache_dir"] = str(tmp_path / "cache")
    ctx_def = build_ctx(cfg, KnowledgeBase(), "mock")

    # 1. 默认配置下渲染保持原字面，保证现有翻译/上下文/编辑缓存兼容
    tr_def = TranslatorAgent(ctx_def, "ja")
    ca_def = ContextAgent(ctx_def)
    ed_def = EditorAgent(ctx_def, "ja")
    ta_def = TermAgent(ctx_def)
    assert "translating Honkai: Star Rail (Amphoreus arc) from Simplified Chinese" in tr_def.system
    assert "working on Honkai: Star Rail (Amphoreus arc)." in ca_def.system
    assert "(Chinese -> Japanese, Honkai: Star Rail, Amphoreus arc)." in ed_def.system
    assert "(Honkai: Star Rail, Amphoreus arc: Greco-Roman flavored world" in EXTRACT_SYSTEM.format(**ta_def.project_vars())

    # 2. 自定义项目（含空 arc）完全替换，不残留 Honkai / Amphoreus
    cfg_custom = load_config(ROOT / "config/default.yaml")
    cfg_custom["cache_dir"] = str(tmp_path / "cache2")
    cfg_custom["project"] = {
        "name": "Chrono Odyssey",
        "arc": "",
        "setting_summary": "sci-fi time-travel RPG",
        "naming_style": "keep English proper nouns concise",
    }
    validate_config(cfg_custom)
    ctx_c = build_ctx(cfg_custom, KnowledgeBase(), "mock")
    for txt in (
        TranslatorAgent(ctx_c, "en").system,
        ContextAgent(ctx_c).system,
        EditorAgent(ctx_c, "en").system,
        PAIR_SYSTEM.format(lang_name="English", **ReviewerAgent(ctx_c, "en").project_vars()),
        EXTRACT_SYSTEM.format(**TermAgent(ctx_c).project_vars()),
        RESOLVE_SYSTEM.format(**TermAgent(ctx_c).project_vars()),
    ):
        assert "Chrono Odyssey" in txt
        assert "Honkai" not in txt and "Amphoreus" not in txt
        assert "()" not in txt and ", )" not in txt
