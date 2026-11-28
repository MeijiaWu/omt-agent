"""称呼表抽取（omt.kb.relations）：只用自编的假数据。"""
from omt.kb.relations import Line, Target, check_ours, extract, norm_speaker, split_honorific


def _filler(n=40):
    return [Line(f"f{i}", "路人", "今天天气不错。", "いい天気ですね。テストです。") for i in range(n)]


def _row(rows, sp, tg):
    return next((r for r in rows if r["speaker"] == sp and r["target"] == tg), None)


def test_honorific_and_vocative():
    lines = _filler() + [Line(f"a{i}", "甲", "乙，走吧。", "オツさん、行こう。") for i in range(5)]
    rows = extract(lines, {"乙": Target("乙", person="乙", ja_known={"オツ"})}, discover=False)
    r = _row(rows, "甲", "乙")
    assert r and r["ja"] == "オツさん" and r["ja_honorific"] == "さん" and r["confidence"] == "high"
    assert r["vocative_n"] == 5 and r["vocative_polite"] == 0.0


def test_prefix_short_form_and_self_mention():
    lines = _filler() + [Line(f"b{i}", "丁", "丙在哪里？", "なのはどこ？") for i in range(4)]
    lines += [Line(f"c{i}", "丙", "丙知道。", "わたしは知ってる。") for i in range(3)]
    tg = {"丙": Target("丙", person="丙", ja_known={"なのか"})}
    rows = extract(lines, tg, discover=False)
    assert _row(rows, "丁", "丙")["ja_form"] == "なの"   # 已知写法「なのか」的缩写
    assert _row(rows, "丙", "丙") is None                  # 说话人提到自己不算称呼


def test_discovered_nickname_and_check_ours():
    lines = _filler() + [Line(f"d{i}", "甲", "小戊，过来。", "ボッちゃん、こっちに来て。") for i in range(4)]
    lines += [Line(f"e{i}", "甲", "乙，走吧。", "オツさん、行こう。") for i in range(5)]
    tg = {"乙": Target("乙", person="乙", ja_known={"オツ"})}
    rows = extract(lines, tg)
    r = _row(rows, "甲", "小戊")
    assert r and r["discovered"] and r["ja"] == "ボッちゃん"
    ours = [{"id": "x1", "speaker": "甲", "zh": "乙，快来。", "ja": "オツ様、早く。"},
            {"id": "x2", "speaker": "甲", "zh": "乙，快来。", "ja": "オツさん、早く。"},
            {"id": "x3", "speaker": "甲", "zh": "乙，快来。", "ja": "早く来て。"}]
    st = {c["id"]: c["status"] for c in check_ours(rows, ours, tg)}
    assert st == {"x1": "honorific_mismatch", "x2": "ok", "x3": "form_missing"}


def test_en_titles_suffix_grouping_and_fallback():
    from omt.kb.relations import AddressIndex
    lines = _filler()
    lines += [Line(f"g{i}", "甲", "乙先生，走吧。", "オツさん、行こう。", "Mr. Otsu, let's go.") for i in range(5)]
    lines += [Line(f"h{i}", "甲", "乙在哪？", "オツはどこ？", "Where is Otsu?") for i in range(5)]
    lines += [Line("i0", "丙", "乙先生好。", "オツさん、こんにちは。", "Hello, Mr. Otsu.")]          # 丙只说过 1 次（< min_n）
    lines += [Line(f"j{i}", "丁", "戊来了。", "ボが来た。", "Bo is here.") for i in range(3)]   # 戊从没带过称谓
    tg = {"乙": Target("乙", person="乙", ja_known={"オツ"}, en_known={"Otsu"}),
          "戊": Target("戊", person="戊", ja_known={"ボ"}, en_known={"Bo"})}
    rows = extract(lines, tg, discover=False)
    r = next(x for x in rows if x["level"] == "pair" and x["speaker"] == "甲" and x["zh_suffix"] == "先生")
    assert r["en"] == "Mr. Otsu" and r["en_title"] == "Mr." and r["ja"] == "オツさん"
    bare = next(x for x in rows if x["level"] == "pair" and x["speaker"] == "甲" and x["zh_suffix"] == "")
    assert bare["en_title"] is None and bare["ja_honorific"] == "呼び捨て"   # 同一对人物，没称谓时不加
    ja, en = AddressIndex(rows, "ja"), AddressIndex(rows, "en")
    assert ja.resolve("甲", "乙", "先生")[2] == "pair"
    assert ja.resolve("丙", "乙", "先生")[:3] == ("オツ", "さん", "target")      # 丙的样本不够 → 回退到（*, 乙, 先生）
    assert en.resolve("己", "戊", "先生")[:3] == ("Bo", "Mr.", "suffix")        # 戊从没带过「先生」→ 通用规则 + 戊的写法


def test_en_titles_at_guards():
    from omt.kb.relations import en_titles_at
    assert en_titles_at("Bigger than Herta Space Station?", "Herta") == []      # 更长专名的一部分
    assert en_titles_at("Madam Herta said so.", "Herta") == ["Madam"]
    assert en_titles_at("Meet Lords Phainon and Mydei.", "Phainon") == ["Lord"]  # 复数称号归一


def test_helpers():
    assert split_honorific("ファイちゃん") == ("ファイ", "ちゃん")
    assert norm_speaker("开拓者(女)") == "开拓者" and norm_speaker("？？？") is None
