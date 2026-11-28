import pytest
import asyncio
import json
from pathlib import Path

from omt.data import from_textmap_diff, load_jsonl
from omt.evaluate import chrf, evaluate, load_rows
from omt.kb.miner import mine
from omt.kb.store import KnowledgeBase, Term
from omt.markup import protect, restore, validate
from omt.pipeline import Pipeline, build_ctx, load_config

ROOT = Path(__file__).resolve().parents[1]
KB_DIR = ROOT / "tests/fixtures/kb"  # 公开版：自编的示例 KB（真实 KB 不公开）


def _need(rel: str):
    if not (ROOT / rel).exists():
        pytest.skip(f"{rel} 不随公开版提供")



def test_markup_roundtrip():
    s = "{NICKNAME}，<color=#ffb7a2>{M#他}{F#她}</color>在#1[i]%的{RUBY_B#オンパロス}翁法罗斯{RUBY_E#}。\\n"
    p = protect(s)
    assert "⟦P1⟧" in p.text and "⟦T1⟧" in p.text and "⟦M:他⟧⟦F:她⟧" in p.text
    out = p.text.replace("⟦M:他⟧", "⟦M:he⟧").replace("⟦F:她⟧", "⟦F:she⟧")
    assert validate(p, out) == []
    assert "{M#he}{F#she}" in restore(p, out, "en")
    assert validate(p, out.replace("⟦P2⟧", ""))  # 丢占位符必须被发现


def test_kb_priority_and_longest_match(tmp_path):
    kb = KnowledgeBase.load(KB_DIR)
    hits = [t.zh for t in kb.lookup("黄金裔前往奥赫玛")]
    assert hits == ["黄金裔", "奥赫玛"]  # 最长匹配，不被“黄金”吃掉
    assert kb.terms["黑潮"].status == "curated"  # 官方核对条目覆盖 seed
    kb = KnowledgeBase.load(KB_DIR, exclude=["amphoreus_official.yaml"])  # 对照组：只有 seed
    assert kb.terms["黑潮"].status == "seed"
    kb.add_term(Term(zh="黑潮", en="Black Tide", ja="黒潮", status="mined"))
    assert kb.terms["黑潮"].ja == "黒潮"  # mined 覆盖 seed
    kb.add_term(Term(zh="黑潮", en="Dark Wave", status="provisional", layer="run"))
    assert kb.terms["黑潮"].en == "Black Tide"  # 低优先级不能覆盖


def _tm(tmp_path, name, d):
    p = tmp_path / name
    p.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    return p


def test_miner_and_diff(tmp_path):
    chs = _tm(tmp_path, "c.json", {"1": "晨昏之钥", "2": "去找<color=#f>晨昏之钥</color>吧。", "3": "晨昏之钥在哪？晨昏之钥很重要，真的很重要。", "4": "晨昏之钥"})
    en = _tm(tmp_path, "e.json", {"1": "Key of Twilight", "2": "Find the <color=#f>Key of Twilight</color>.", "3": "x", "4": "Key of Twilight"})
    ja = _tm(tmp_path, "j.json", {"1": "黄昏の鍵", "2": "<color=#f>黄昏の鍵</color>を探して。", "3": "x", "4": "黄昏の鍵"})
    rows = mine(chs, en, ja, min_count=2, min_salience=1)
    assert rows[0]["zh"] == "晨昏之钥" and rows[0]["ja"] == "黄昏の鍵"
    old = _tm(tmp_path, "old.json", {"1": "晨昏之钥"})
    segs = from_textmap_diff(chs, old, en, ja)
    assert {s.id for s in segs} == {"2", "3", "4"} and segs[0].refs.get("en")


def test_chrf():
    assert chrf("abc def", "abc def") > 99
    assert chrf("xyz", "abc") == 0


def test_pipeline_mock_end_to_end(tmp_path):
    cfg = load_config(ROOT / "config/default.yaml")
    cfg["cache_dir"] = str(tmp_path / "cache")
    kb = KnowledgeBase.load(KB_DIR)
    segs = load_jsonl(ROOT / "examples/sample_scene.jsonl")
    summary = asyncio.run(Pipeline(cfg, kb, "mock").run(segs, tmp_path / "run"))
    assert summary["segments"] == 12 and summary["deduped"] == 1
    assert summary["editor_fixed_lines"] > 0  # 注入的术语错误被 QA 捕获并修订
    rows = load_rows(tmp_path / "run/translations.jsonl")
    assert all(r["en"] and r["ja"] for r in rows)
    assert all("⟦" not in r["en"] + r["ja"] for r in rows)  # 占位符已还原
    kb2 = KnowledgeBase.load(KB_DIR, [tmp_path / "run/glossary_run.yaml"])
    rep = asyncio.run(evaluate(rows, kb2, ["en", "ja"], build_ctx(cfg, kb2, "mock")))
    assert rep["en"]["terminology"]["accuracy"] == 1.0
    assert rep["ja"]["terminology"]["accuracy"] == 1.0


def test_ja_first_person_rule():
    from omt.kb.store import Character
    from omt.qa.checks import check_segment
    kb = KnowledgeBase()
    kb.characters["测试员"] = Character(zh="测试员", en="Tester", ja="テスター", ja_first_person="僕/俺", status="curated")
    kb.characters["未核实"] = Character(zh="未核实", en="X", ja="X", ja_first_person="要確認")
    cats = lambda out, sp: [e.category for e in check_segment("1", "我来了", out, "ja", kb, None, sp)]  # noqa: E731
    assert "character_voice" in cats("私が来た", "测试员")
    assert "character_voice" not in cats("俺が来た", "测试员")
    assert "character_voice" not in cats("私が来た", "未核实")  # 未核实不检查
    assert "character_voice" not in cats("私が来た", None)
    assert "character_voice" in cats("我々が来た", "测试员")  # 复数自称应为 僕たち/俺たち


def test_ja_untranslated_rules():
    from omt.qa.checks import check_segment
    kb = KnowledgeBase()
    errs = lambda src, out: [(e.severity, e.span) for e in check_segment("1", src, out, "ja", kb)]  # noqa: E731
    assert ("major", "对吧") in errs("要跃迁了，对吧？", "跳躍するのね、对吧？")
    assert errs("小明，该出发了。", "小明，该出发了。")[0][0] == "critical"
    assert errs("城门被攻破后我们失去了联络", "城門被攻破後我們失去了聯絡")  # 无假名、长串汉字
    assert errs("小明，该出发了。", "小明、出発の時間だ。") == []
    assert errs("「勇气，荣耀，理智，坚韧，牺牲」……", "「勇気、栄光、理性、堅忍、犠牲」……") == []
    assert errs("人工呼吸？", "人工呼吸？") == [] and errs("三十。", "三十。") == []  # 日语里本来就对


def test_translator_split_on_bad_json():
    from omt.agents.translator import TranslatorAgent
    from omt.data import Segment
    calls = []

    from types import SimpleNamespace
    from omt.llm.base import Stats

    class T(TranslatorAgent):
        def __init__(self):
            self.ctx = SimpleNamespace(stats=Stats())

        async def _run_block(self, chunk, prot, brief, prev):
            calls.append(len(chunk))
            if len(chunk) > 2:
                raise ValueError("unparseable JSON")
            return {s.id: s.text.upper() for s in chunk}

    segs = [Segment(id=str(i), text=f"l{i}") for i in range(5)]
    out = asyncio.run(T().run(segs, {}, "", []))
    assert out == {str(i): f"L{i}" for i in range(5)} and calls[0] == 5


def test_term_candidate_cleaning():
    from omt.agents.terms import _clean
    assert _clean("荣耀。") == "荣耀"
    assert _clean("「永恒之地，翁法罗斯」") == "永恒之地，翁法罗斯"
    assert _clean("圣城」奥赫玛") is None


def test_dump_terms_keeps_strict_false(tmp_path):
    kb = KnowledgeBase()
    t = Term(zh="担忧", en="Concern", ja="懸念", status="provisional", layer="run", strict=False)
    kb.add_term(t)
    kb.dump_terms(tmp_path / "g.yaml", [t])
    kb2 = KnowledgeBase()
    kb2.load_glossary_file(tmp_path / "g.yaml")
    assert kb2.terms["担忧"].strict is False


def test_kb_ordinary_skips_candidates(tmp_path):
    from omt.agents.terms import TermAgent
    from omt.data import Segment
    (tmp_path / "L2_x").mkdir()
    (tmp_path / "L2_x" / "a.yaml").write_text("terms: []\nordinary: [担忧]\n", encoding="utf-8")
    kb = KnowledgeBase.load(tmp_path)
    ta = TermAgent.__new__(TermAgent)
    ta.kb = kb
    segs = [Segment(id=str(i), text="「担忧」与「百界门」") for i in range(3)]
    f = ta.candidates(segs)
    assert "担忧" not in f and "百界门" in f


# ---------------- v4：发布门禁 / 修订验证 / 评测工具 ----------------

def test_release_gate_and_raw_markup():
    from omt.qa.release import release_check
    rows = [
        {"id": "a", "zh": "欢迎，{NICKNAME}。", "en": "Welcome, {NICKNAME}.", "ja": "ようこそ、{NICKNAME}。"},
        {"id": "b", "zh": "都说了我是个好男孩/好女孩。", "en": "I told you I'm nice.",
         "ja": "{M#俺は優しい男だ。}{F#私は優しい女だ。}"},  # 原文没有的性别分支
        {"id": "c", "zh": "<color=#ffffff>火种</color>", "en": "Coreflame", "ja": ""},  # EN 丢标签、JA 空
        {"id": "d", "zh": "好。", "en": "OK ⟦P1⟧", "ja": "うん。"},  # 还原失败残留
    ]
    g = release_check(rows, ["en", "ja"], [{"lang": "ja", "first_id": "x"}])
    assert not g["release_ready"]
    assert g["en"]["markup_mismatch"] == 1 and g["en"]["leftover_tokens"] == 1 and g["en"]["empty"] == 0
    assert g["ja"]["markup_mismatch"] == 1 and g["ja"]["empty"] == 1 and g["ja"]["failed_chunks"] == 1
    ok = release_check(rows[:1], ["en", "ja"])
    assert ok["release_ready"]
    # 流水线内：模型在保护后的文本里写原始标签，也要被占位符校验抓到（→ critical → 触发修订）
    p = protect("都说了我是个好男孩/好女孩。")
    assert validate(p, "{M#俺は優しい男だ。}{F#私は優しい女だ。}")


def test_gender_branch_policy():
    from omt.markup import gender_allowed, merge_identical_gender, restore
    from omt.qa.release import release_check
    rows = [
        {"id": "t", "zh": "我们不是故意的！", "speaker": "开拓者", "en": "We didn't mean it!",
         "ja": "{M#わざとじゃないんだ！}{F#わざとじゃないの！}"},       # 开拓者：放行
        {"id": "s", "zh": "他/她更懂战斗。", "speaker": "某人", "en": "{M#He}{F#She} knows combat.", "ja": "彼/彼女は…"},  # 原文斜杠
        {"id": "x", "zh": "好。", "speaker": "某人", "en": "OK.", "ja": "{M#うん。}{F#ええ。}"},  # 其他人：仍拦
    ]
    g = release_check(rows, ["en", "ja"])
    assert g["en"]["release_ready"] and g["ja"]["markup_mismatch"] == 1
    assert g["ja"]["examples"]["markup_mismatch"][0]["id"] == "x"
    assert gender_allowed("她/他", None) and not gender_allowed("好男孩/好女孩", "某人")
    assert gender_allowed("都说了我是个好男孩/好女孩。", None, "option")  # 选项 = 开拓者
    assert merge_identical_gender("{M#準備OK！}{F#準備OK！}") == "準備OK！"
    assert merge_identical_gender("{M#だ}{F#よ}") == "{M#だ}{F#よ}"
    # 流水线：两支相同 → 不算问题，restore 时合并；开拓者的不同两支 → 放行；别人的 → critical
    p = protect("准备好了！")
    assert not validate(p, "{M#準備OK！}{F#準備OK！}") and restore(p, "{M#準備OK！}{F#準備OK！}", "ja") == "準備OK！"
    assert not validate(p, "{M#だ}{F#よ}", allow_gender=True) and validate(p, "{M#だ}{F#よ}")
    # 原文本来有分支：数量不能少
    q = protect("{M#他}{F#她}来了。")
    assert validate(q, "Someone came.", allow_gender=True)


def test_better_prefers_fewer_hard_errors():
    from omt.pipeline import better
    from omt.qa.mqm import MQMError
    E = lambda sev: MQMError("1", "en", "accuracy/mistranslation", sev)  # noqa: E731
    six_major, one_critical = [E("major")] * 6, [E("critical")]
    assert not better(one_critical, six_major)  # 罚分 25 < 30，但多了硬错误 → 不采用
    assert better(six_major[:1], six_major)
    assert not better(six_major, six_major)  # 必须严格变好


def _mock_run(tmp_path, segs=None, sets=(), patch_review=None, monkeypatch=None):
    from omt.cli import apply_overrides
    cfg = apply_overrides(load_config(ROOT / "config/default.yaml"), list(sets))
    cfg["cache_dir"] = str(tmp_path / "cache")
    if patch_review is not None:
        import omt.pipeline as pl
        monkeypatch.setattr(pl, "ReviewerAgent", patch_review)
    kb = KnowledgeBase.load(KB_DIR)
    segs = segs or load_jsonl(ROOT / "examples/sample_scene.jsonl")
    return asyncio.run(Pipeline(cfg, kb, "mock").run(segs, tmp_path / "run"))


def test_edit_verification_accepts_and_rolls_back(tmp_path, monkeypatch):
    s = _mock_run(tmp_path / "a")
    es = s["edit_stats"]
    assert es["candidates"] > 0 and es["accepted"] == es["candidates"] and es["fix_rate"] > 0
    assert s["release_ready"] == {"en": True, "ja": True}

    from omt.agents.review import ReviewerAgent
    from omt.qa.mqm import MQMError

    class StrictVerifier(ReviewerAgent):  # 首轮评审不报错；复核（只含改过的行）时说改错了
        async def run(self, chunk, outs):
            if len(chunk) > 2:
                return []
            return [MQMError(c.id, self.lang, "accuracy/mistranslation", "critical", origin="llm") for c in chunk]

    s = _mock_run(tmp_path / "b", patch_review=StrictVerifier, monkeypatch=monkeypatch)
    es = s["edit_stats"]
    assert es["rejected"] == es["candidates"] > 0 and s["editor_fixed_lines"] == 0  # 全部回滚
    assert es["regressed_lines"] == es["candidates"]


def test_ablation_switches(tmp_path):
    s = _mock_run(tmp_path, sets=["terms.enabled=false", "pipeline.prompt_glossary=false",
                                  "pipeline.review_mode=off", "pipeline.max_edit_rounds=0",
                                  "pipeline.retranslate_fallback=false", "pipeline.scene_brief=false"])
    assert s["terms_resolved"] == 0 and s["editor_fixed_lines"] == 0
    assert "context" not in s["by_role"] and "review" not in s["by_role"] and "edit" not in s["by_role"]


def test_dedup_keeps_speaker(tmp_path):
    from omt.data import Segment
    segs = [Segment(id=f"x{i}", text="好。", scene_id="s", order=i, speaker=sp, kind="dialogue")
            for i, sp in enumerate(["白厄", "缇宝", "白厄"])]
    s = _mock_run(tmp_path, segs=segs)
    assert s["deduped"] == 1 and s["unique_translated"] == 2


def test_sample_scenes_deterministic():
    from omt.data import sample_scenes
    rows = [{"id": f"{sc}-{i}", "scene_id": sc} for sc in "abcdefgh" for i in range(10)]
    a, b = sample_scenes(rows, 25), sample_scenes(list(reversed(rows)), 25)
    assert {r["id"] for r in a} == {r["id"] for r in b} and len(a) == 30  # 整场景，凑满 ≥25
    assert all(sum(r["scene_id"] == sc for r in a) in (0, 10) for sc in "abcdefgh")


def test_compare_paired_bootstrap(tmp_path):
    from omt.compare import compare
    from omt.data import dump_jsonl
    rows = [{"id": f"{sc}{i}", "scene_id": sc, "zh": "这是一句测试用的中文台词。"} for sc in "abcdefghij" for i in range(5)]
    for name, extra in (("A", 0), ("B", 3)):
        d = tmp_path / name
        dump_jsonl(rows, d / "translations.jsonl")
        errs = [{"seg_id": r["id"], "lang": "en", "category": "accuracy/mistranslation", "severity": "major",
                 "origin": "llm"} for k, r in enumerate(rows) if k % 10 < 1 + extra]
        dump_jsonl(errs, d / "eval_errors.jsonl")
    rep = compare(tmp_path / "A", tmp_path / "B", ["en"])
    t = rep["en"]["total"]
    assert t["diff_per_100_chars"] > 0 and t["ci95"][0] > 0 and t["p_b_worse"] > 0.95
    same = compare(tmp_path / "A", tmp_path / "A", ["en"])["en"]["total"]
    assert same["diff_per_100_chars"] == 0 and same["ci95"] == [0.0, 0.0]


def test_compare_tags_and_evaluated_ids(tmp_path):
    """不同 judge 的结果用 tag 分开存；只在两边都评过的行上比较；行级 kappa。"""
    import json
    from omt.compare import compare, flag_agreement
    from omt.data import dump_jsonl
    rows = [{"id": f"{sc}{i}", "scene_id": sc, "zh": "这是一句测试用的中文台词。"} for sc in "abcd" for i in range(5)]
    run = tmp_path / "R"
    dump_jsonl(rows, run / "translations.jsonl")
    err = lambda i: {"seg_id": i, "lang": "en", "category": "accuracy/mistranslation", "severity": "major", "origin": "llm"}  # noqa: E731
    dump_jsonl([err("a0"), err("a1")], run / "eval_errors.jsonl")            # 默认 judge：评了全部 20 行
    dump_jsonl([err("a0"), err("b0")], run / "eval_errors.gemma.jsonl")      # gemma：只评了场景 a、b
    (run / "report.gemma.json").write_text(json.dumps({"_evaluated_ids": [r["id"] for r in rows[:10]]}))
    rep = compare(run, run, ["en"], tag_a=None, tag_b="gemma")
    assert rep["common_segments"] == 10
    fa = rep["en"]["flag_agreement"]
    assert (fa["flagged_a"], fa["flagged_b"], fa["both"], fa["agreement"]) == (2, 2, 1, 0.8)
    assert flag_agreement([err("a0")], [err("a0")], {"a0", "a1"}, "en")["kappa"] == 1.0


def test_annotator_update_and_ids(tmp_path):
    _need("scripts/annotate.py")
    """标注服务器：只改标注字段、校验类别和严重度、原子写回；eval --ids 读 jsonl 或纯 id 列表。"""
    import importlib.util
    import json
    import pytest
    from omt.cli import read_ids
    spec = importlib.util.spec_from_file_location("annotate", Path(__file__).resolve().parents[1] / "scripts/annotate.py")
    ann = importlib.util.module_from_spec(spec); spec.loader.exec_module(ann)
    rows = [{"id": "1", "zh": "你好", "en": "Hi", "ja": "やあ", "en_mqm": None, "ja_mqm": None, "notes": ""}]
    r = ann.apply_update(rows, {"id": "1", "en_mqm": [], "ja_mqm": [{"category": "character_voice", "severity": "major",
                                                                   "span": "やあ"}], "notes": "?", "zh": "改原文"})
    assert r["en_mqm"] == [] and r["ja_mqm"][0]["note"] == "" and r["zh"] == "你好" and r["notes"] == "?"
    with pytest.raises(ValueError):
        ann.apply_update(rows, {"id": "1", "en_mqm": [{"category": "bogus", "severity": "major"}]})
    with pytest.raises(ValueError):
        ann.apply_update(rows, {"id": "1", "en_mqm": [{"category": "character_voice", "severity": "huge"}]})
    ann.apply_update(rows, {"id": "1", "ja_mqm": None})
    assert rows[0]["ja_mqm"] is None and rows[0]["en_mqm"] == []
    p = tmp_path / "g.jsonl"
    ann.write_jsonl_atomic(p, rows)
    assert json.loads(p.read_text())["en_mqm"] == [] and not (tmp_path / "g.jsonl.tmp").exists()
    (tmp_path / "ids.txt").write_text("a\nb\n\n")
    assert read_ids(str(tmp_path / "ids.txt")) == {"a", "b"} and read_ids(str(p)) == {"1"}


def test_align_official_refs():
    _need("scripts/align_official.py")
    """官方台词对齐：标准化后精确匹配；同句多译用场景里已确定的语音前缀消歧；消不掉标 ambiguous。"""
    import importlib.util
    spec = importlib.util.spec_from_file_location("al", Path(__file__).resolve().parents[1] / "scripts/align_official.py")
    al = importlib.util.module_from_spec(spec); spec.loader.exec_module(al)
    assert al.norm("「你好」，{NICKNAME}！ <i>世界</i>") == al.norm("你好世界")
    assert al.prefix("voice/chapter9_3_hero_101") == "chapter9_3"
    voice = [{"key": "voice/chapter9_3_hero_101", "zh": "我们出发吧！", "en": "Let's go!", "ja": "行こう！"},
             {"key": "voice/chapter9_3_hero_102", "zh": "好的。", "en": "Okay.", "ja": "うん。"},
             {"key": "voice/chapter9_7_hero_101", "zh": "好的。", "en": "Very well.", "ja": "承知した。"},
             {"key": "voice/chapter9_8_x_101", "zh": "是吗", "en": "Is that so?", "ja": "そう？"},
             {"key": "voice/chapter9_9_x_101", "zh": "是吗", "en": "Really?", "ja": "本当？"}]
    data = [{"id": "1", "scene_id": "s1", "text": "我们出发吧"}, {"id": "2", "scene_id": "s1", "text": "好的"},
            {"id": "3", "scene_id": "s2", "text": "是吗？"}, {"id": "4", "scene_id": "s2", "text": "没有配音的句子"}]
    refs = {r["id"]: r for r in al.align(data, voice)}
    assert refs["1"]["match"] == "exact" and refs["1"]["ja"] == "行こう！"
    assert refs["2"]["match"] == "scene" and refs["2"]["en"] == "Okay."
    assert refs["3"]["match"] == "ambiguous" and "4" not in refs
    assert al.check_languages(voice) == {"en": 1.0, "ja": 0.8}  # 「本当？」不含假名
    import pytest
    merged = al.merge_sources([{"key": "voice/Chapter9_3_Hero_101", "zh": "走吧"}, {"key": "voice/x_1", "zh": "嗯"}],
                              [{"key": "chapter9_3_hero_101", "en": "Let's go"}], [{"key": "chapter9_3_hero_101", "ja": "行こう"}])
    assert merged[0] == {"key": "chapter9_3_hero_101", "zh": "走吧", "en": "Let's go", "ja": "行こう", "speaker": None}
    assert merged[1]["en"] is None and merged[1]["ja"] is None
    with pytest.raises(SystemExit):  # 「译文」其实是中文原文 → 必须拒绝
        al.check_languages([{"zh": "好的。", "en": "好的。", "ja": "好的。"}] * 3)


def test_fandom_en_parse():
    _need("scripts/fetch_fandom_en.py")
    """Fandom 对白行：语音编号 → 游戏文件名键；模板里的专名要保留（曾被整段删掉，导致专名核对全错）。"""
    import importlib.util
    spec = importlib.util.spec_from_file_location("fe", Path(__file__).resolve().parents[1] / "scripts/fetch_fandom_en.py")
    fe = importlib.util.module_from_spec(spec); spec.loader.exec_module(fe)
    b = "'" * 3  # wiki 粗体
    wt = (f"==Dialogue==\n:{{{{A|VO chapter9 2 hero 101.ogg}}}} {b}Hero:{b} We fear {{{{Rubi|Zorvax|Titan of Gloom}}}}'s [[Dark Tide|tide]].\n"
          f":{{{{A|VO chapter9 2 hero 102 m.ogg}}}}{{{{A|VO chapter9 2 hero 102 f.ogg}}}} {b}Hero:{b} Tell {{{{MC|m=him|f=her}}}}.\n"
          f":{b}Hero:{b} No voice line here.\n:{{{{A|VO chapter9 2 hero 103.ogg}}}} {b}Hero:{b} {{{{Unknown|x}}}}.\n"
          "{{Other Languages\n|en = Test\n|zhs = 测试任务\n}}")
    rows = fe.parse_lines(wt)
    assert rows[0] == {"key": "chapter9_2_hero_101", "en": "We fear Zorvax's tide."}
    assert [r["key"] for r in rows[1:]] == ["chapter9_2_hero_102_m", "chapter9_2_hero_102_f"] and rows[1]["en"] == "Tell him."
    assert len(rows) == 3 and fe.zhs_title(wt) == "测试任务"


def test_term_alternatives_selfref_and_not_terms():
    """官方的其他译法也算对；说话人用自己名字自称不查术语；not_terms 挡住含术语字样的普通词；其他译法跨层取并集。"""
    from omt.evaluate import term_accuracy
    from omt.kb.store import Character
    from omt.qa.checks import check_segment
    kb = KnowledgeBase()
    kb.add_term(Term(zh="星港城", en="Castrum Stella", en_alt=["Stella"], ja="ステラ城", status="curated", layer="L2"))
    kb.add_term(Term(zh="星港城", en="Star Harbor", ja=None, status="seed", layer="L1", ja_alt=["星港"]))  # 低优先级
    kb.add_term(Term(zh="咪咪", en="Mimi", ja="ミミ", status="curated", layer="L2"))
    kb.add_term(Term(zh="小芽", en="Sprout", ja="スプラウト", status="curated", layer="L2"))
    kb.characters["小芽"] = Character(zh="小芽", en="Sprout", ja="スプラウト", ja_first_person="ボク", status="curated")
    kb.not_terms.add("咪咪眼"); kb._matcher = None
    t = kb.terms["星港城"]
    assert t.en == "Castrum Stella" and t.targets("en") == ["Castrum Stella", "Stella"] and t.targets("ja") == ["ステラ城", "星港"]
    cats = lambda errs: [e.category for e in errs]  # noqa: E731
    assert "terminology/wrong_term" not in cats(check_segment("1", "我们去星港城。", "Let's go to Stella.", "en", kb))
    assert "terminology/wrong_term" in cats(check_segment("1", "我们去星港城。", "Let's go to the harbor.", "en", kb))
    # 小芽自称「小芽」→ 官方 JA 用一人称：不算错；别人提到小芽仍要检查
    assert "terminology/wrong_term" not in cats(check_segment("1", "小芽知道的！", "ボク、知ってるぞ！", "ja", kb, None, "小芽"))
    assert "terminology/wrong_term" in cats(check_segment("1", "小芽知道的！", "あの子は知ってる。", "ja", kb, None, "路人"))
    assert [x.zh for x in kb.lookup("他笑得咪咪眼")] == [] and [x.zh for x in kb.lookup("咪咪来了")] == ["咪咪"]
    rows = [{"zh": "去星港城", "en": "To Stella", "speaker": None}, {"zh": "小芽来了", "en": "I'm here", "speaker": "小芽"}]
    assert term_accuracy(rows, kb, "en")["accuracy"] == 1.0 and term_accuracy(rows, kb, "en")["occurrences"] == 1
    assert "also acceptable: Stella" in kb.render_glossary([t], "en")


def test_apply_overrides():
    from omt.cli import apply_overrides
    cfg = apply_overrides({"pipeline": {"review_mode": "all"}},
                          ["pipeline.review_mode=0.2", "kb.exclude=[a.yaml, b.yaml]", "terms.enabled=false"])
    assert cfg == {"pipeline": {"review_mode": 0.2}, "kb": {"exclude": ["a.yaml", "b.yaml"]},
                   "terms": {"enabled": False}}


def test_judge_agreement():
    from omt.evaluate import judge_agreement
    gold = [{"id": "1", "en_mqm": [{"category": "accuracy/omission", "severity": "major"}]},
            {"id": "2", "en_mqm": []}, {"id": "3", "en_mqm": []}, {"id": "4", "en_mqm": None}]
    errs = [{"seg_id": "1", "lang": "en", "category": "accuracy/omission", "severity": "major"},
            {"seg_id": "2", "lang": "en", "category": "style/register", "severity": "major"}]
    r = judge_agreement(gold, errs, "en")
    assert r == {"annotated": 3, "precision": 0.5, "recall": 1.0, "accuracy": 0.667, "category_recall": 1.0,
                 "counts": {"tp": 1, "fp": 1, "fn": 0, "tn": 1}}
    # 排除类别：两边都不计 → 第 2 行 judge 的 style/register 不算误报
    r2 = judge_agreement(gold, errs, "en", exclude_cats=("style/register",))
    assert r2["counts"] == {"tp": 1, "fp": 0, "fn": 0, "tn": 2}


def test_cache_keeps_original_cost(tmp_path):
    from omt.llm.backends import MockLLM
    from omt.llm.base import LLMRequest, Stats
    c, st = MockLLM(cache_dir=tmp_path), Stats()
    req = LLMRequest(system="s", user="u" * 100, role="context")
    asyncio.run(c.complete(req, st))
    first = st.equiv_in
    asyncio.run(c.complete(req, st))
    assert st.cache_hits == 1 and st.in_tokens == first and st.equiv_in == 2 * first > 0
    tagged = MockLLM(cache_dir=tmp_path, cache_tag="q8")  # 换权重 → 不命中旧缓存
    assert tagged._key(req) != c._key(req)


def test_unknown_speaker_parse():
    pytest.importorskip("omt.scrape", reason="抓取模块不随公开版提供")
    from omt.scrape.miyoushe import _SPEAKER
    m = _SPEAKER.match("？？？：欢迎来到奥赫玛。")
    assert m and m.group(1) == "？？？" and m.group(2) == "欢迎来到奥赫玛。"
    assert _SPEAKER.match("???: hi").group(1) == "???"
    assert not _SPEAKER.match("真的吗？是啊：没错")  # 带标点的仍不当说话人
    m = _SPEAKER.match("「怪盗」某甲：你好。")   # 带称号的说话人
    assert m and m.group(1) == "「怪盗」某甲" and m.group(2) == "你好。"


def test_ja_residue_and_speaker_prefix_rules():
    from omt.qa.checks import check_segment
    kb = KnowledgeBase.load(KB_DIR)
    cats = lambda zh, out, lang="ja", spk=None: [(e.category, e.span) for e in check_segment("x", zh, out, lang, kb, None, spk)]  # noqa: E731
    assert ("accuracy/untranslated", "意思是") in cats("他的意思是可以。", "彼の意思是、大丈夫だ。")   # 日文也用的字组成的中文词
    assert any(c == "accuracy/untranslated" for c, _ in cats("那之后呢？", "それ以后は？"))
    assert any(c == "accuracy/untranslated" for c, _ in cats("你的东西", "お你的ものです"))          # cp932 外的简体字
    assert any(c == "accuracy/untranslated" for c, _ in cats("好，走吧", "よし，行こう"))             # 全角逗号
    assert not [c for c, _ in cats("没问题。", "問題ない。意思は伝わった。") if c == "accuracy/untranslated"]
    # 多出来的说话人前缀（原文没有）
    assert ("accuracy/addition", "Dan Heng") in cats("走吧。", "Dan Heng: Let's go.", "en")
    assert not [c for c, _ in cats("丹恒：走吧。", "Dan Heng: Let's go.", "en") if c == "accuracy/addition"]
    assert not [c for c, _ in cats("注意事项", "Note: be careful.", "en") if c == "accuracy/addition"]


def test_reprotect_roundtrip():
    from omt.markup import reprotect
    src = "<color=#ffffff>火种</color>交给{NICKNAME}，{M#他}{F#她}会来。"
    p = protect(src)
    out = "Give the <color=#ffffff>Coreflame</color> to {NICKNAME}; {M#he}{F#she} will come."
    t = reprotect(p, out)
    assert "<color" not in t and "{NICKNAME}" not in t and not validate(p, t)
    assert restore(p, t, "en") == out


def test_fix_run_mock(tmp_path):
    from omt.fix import fix_run
    cfg = load_config(ROOT / "config/default.yaml")
    cfg["cache_dir"] = str(tmp_path / "cache")
    kb = KnowledgeBase.load(KB_DIR)
    run = tmp_path / "run"
    asyncio.run(Pipeline(cfg, kb, "mock").run(load_jsonl(ROOT / "examples/sample_scene.jsonl"), run))
    rows = load_rows(run / "translations.jsonl")
    rows[0]["ja"] = rows[0]["zh"] + "，"  # 人为制造中文残留
    (run / "translations.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    st = asyncio.run(fix_run(cfg, kb, run, tmp_path / "fixed", [None], backend="mock"))
    assert st["ja"]["targets"] >= 1
    log = json.loads((tmp_path / "fixed/fix_log.json").read_text(encoding="utf-8"))
    assert any(x["id"] == rows[0]["id"] and x["lang"] == "ja" for x in log["lines"])
    assert len(load_rows(tmp_path / "fixed/translations.jsonl")) == len(rows)


def test_rule_false_positive_guards():
    from omt.qa.checks import _first_persons
    assert _first_persons("旧王オレイポンは") == [] and _first_persons("オレが行く") == ["オレ"]
    kb = KnowledgeBase.load(KB_DIR)
    assert not [t for t in kb.lookup("危机自可迎刃而解") if t.zh == "刃"]


def test_en_term_word_boundary():
    from omt.qa.checks import _term_present
    assert not _term_present("De", "Is Mydei safe?", "en")          # 短词不能算在别的词里
    assert _term_present("De", "Snowy, De, let's fly!", "en")
    assert not _term_present("De", "Defeat them.", "en")
    assert _term_present("Kremnos", "the Kremnoan warriors", "en")  # 词尾宽松
    assert _term_present("Titan", "the Titans", "en")
    assert not _term_present("Cas", "in any case", "en")


def test_translit_candidates_finds_unmarked_names():
    from omt.agents.terms import translit_candidates
    names = ["欧洛尼斯", "迈德斯", "阿利亚"]
    texts = ["欧洛尼斯来了。", "迈德斯说话了。", "王欧利斯还没有倒下！", "欧利斯王在等待。", "小迈，快走！", "今天天气很好。"]
    c = translit_candidates(texts, names)
    assert c["欧利斯"] == 2            # 不带引号 / 颜色的新名字
    assert c["小迈"] == 1              # 昵称
    assert "欧洛尼斯" not in c         # 已知名字不算
    assert not any("天" in w for w in c)


def test_card_bad_patterns(tmp_path):
    from omt.qa.checks import check_segment
    (tmp_path / "L3_characters").mkdir()
    (tmp_path / "L3_characters" / "c.yaml").write_text(
        "- zh: 小甲\n  ja: コウ\n  ja_bad_patterns: ['[のね]ち(?=[。！？]|$)']\n", encoding="utf-8")
    kb = KnowledgeBase.load(tmp_path)
    errs = check_segment("x", "我觉得没事。", "大丈夫だと思うのち。", "ja", kb, None, "小甲")
    assert any(e.category == "character_voice" and e.severity == "major" for e in errs)
    errs = check_segment("x", "没事的。", "大丈夫なんだち、", "ja", kb, None, "小甲")
    assert not any(e.category == "character_voice" for e in errs)


def test_ja_copied_reduplication():
    from omt.qa.checks import check_segment
    kb = KnowledgeBase()
    e = check_segment("x", "桀桀桀，原来是你！", "桀桀桀、あなたでしたか！", "ja", kb)
    assert any(x.category == "accuracy/untranslated" for x in e)
    e = check_segment("x", "运…", "運運運運…", "ja", kb)  # 译文自己造的叠字特效，原文没有 → 不算
    assert not any(x.category == "accuracy/untranslated" for x in e)


def test_voice_kana_map(tmp_path):
    from omt.voice import apply_voice
    (tmp_path / "L3_characters").mkdir()
    (tmp_path / "L3_characters" / "c.yaml").write_text(
        "- zh: 小甲\n  ja: コウ\n  ja_kana_map: {し: ち}\n  ja_kana_keep: [よし]\n", encoding="utf-8")
    kb = KnowledgeBase.load(tmp_path)
    assert apply_voice("よし、少し休んでいこうでしょ？", "小甲", "ja", kb) == "よし、少ち休んでいこうでちょ？"
    assert apply_voice("<color=#fff>しずか</color>{NICKNAME}し", "小甲", "ja", kb) == "<color=#fff>ちずか</color>{NICKNAME}ち"
    assert apply_voice("{RUBY_B#しん}神{RUBY_E#}", "小甲", "ja", kb) == "{RUBY_B#しん}神{RUBY_E#}"  # 标记内部不动
    assert apply_voice("少し", "别人", "ja", kb) == "少し" and apply_voice("shi", "小甲", "en", kb) == "shi"
