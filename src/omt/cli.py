"""命令行入口。

  omt translate  端到端多 agent 翻译
  omt eval       MQM / 术语准确率 / 一人称一致性 / chrF 报告 + 发布门禁
  omt compare    两次运行按场景配对 bootstrap，判断差异是否显著
  omt fix        定点修订（规则 QA major+ 或 judge critical）
  omt check      只跑发布门禁（不需要模型）
  omt scrape     米游社 wiki 剧情 → JSONL（本地运行）

translate / eval 都支持：
  --set pipeline.review_mode=off   覆盖配置（可多次；值按 YAML 解析）——消融实验用
  --sample-lines 500               按整场景确定性抽样（不同运行抽到同一批行）
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import yaml

from .compare import MixedEvalError, compare, render_compare
from .config import validate_config
from .data import dump_jsonl, load_jsonl, sample_scenes
from .evaluate import eval_fingerprint, evaluate, load_rows, render_md
from .kb.store import KnowledgeBase
from .pipeline import Pipeline, build_ctx, load_config
from .qa.release import release_check


def read_ids(path: str) -> set[str]:
    """--ids：jsonl 取每行的 "id"；否则每行一个 id。"""
    out = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.add(json.loads(line)["id"] if line.startswith("{") else line)
    return out


def attach_refs(rows: list[dict], path: str) -> tuple[int, int]:
    """把官方参考译文挂到 rows[i]["refs"]（只用精确或按场景消歧的匹配）。注意：进过提示词的行不该当参考。
    参考里记了对齐时的中文原文：和这一行的原文不同（重抓后行号错位）就拒绝挂载。返回（挂上的, 拒绝的）。"""
    refs, src = {}, {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("match") in ("exact", "scene"):
                refs[r["id"]] = {k: r[k] for k in ("en", "ja") if r.get(k)}
                src[r["id"]] = r.get("zh")
    n = bad = 0
    for r in rows:
        if r["id"] in refs:
            if src[r["id"]] is not None and src[r["id"]] != r["zh"]:
                bad += 1
                continue
            r["refs"] = {**r.get("refs", {}), **refs[r["id"]]}
            n += 1
    if bad:
        print(f"[refs] {bad} 条参考的原文和这一行不同（行号错位？），没有挂载")
    return n, bad


def apply_overrides(cfg: dict, sets: list[str]) -> dict:
    """--set a.b.c=value：按点号路径写入配置，value 按 YAML 解析（off / 0.2 / [x, y] / false 都能写）。"""
    for kv in sets:
        path, _, raw = kv.partition("=")
        node = cfg
        keys = path.strip().split(".")
        for k in keys[:-1]:
            node = node.setdefault(k, {})
        node[keys[-1]] = yaml.safe_load(raw)
    return validate_config(cfg) if (sets and {"backends", "roles"} <= set(cfg)) else cfg


def _load_cfg(a) -> dict:
    return validate_config(apply_overrides(load_config(a.config), a.set))


def main(argv=None):
    ap = argparse.ArgumentParser("omt")
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("translate")
    t.add_argument("-i", "--input", required=True); t.add_argument("-o", "--out", required=True)
    t.add_argument("--config", default="config/default.yaml"); t.add_argument("--kb", default="kb")
    t.add_argument("--glossary", action="append", default=[], help="额外术语表（如 mined），可多次指定")
    t.add_argument("--backend", help="所有角色强制使用某后端，如 mock")
    t.add_argument("--limit", type=int)
    t.add_argument("--sample-lines", type=int, help="按整场景确定性抽样约 N 行")
    t.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")

    e = sub.add_parser("eval")
    e.add_argument("-r", "--run", required=True)
    e.add_argument("--config", default="config/default.yaml"); e.add_argument("--kb", default="kb")
    e.add_argument("--glossary", action="append", default=[])
    e.add_argument("--judge", action="store_true", help="调用独立 judge 模型做 MQM 标注")
    e.add_argument("--backend")
    e.add_argument("--sample-lines", type=int, help="只评按整场景抽样的约 N 行（省 judge 成本；各运行抽到同一批）")
    e.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    e.add_argument("--refs", help="官方参考译文 jsonl（scripts/align_official.py 的输出）→ 报告里加 chrF；ambiguous 的不用")
    e.add_argument("--ids", help="只评这些行：jsonl（取每行的 id，例如 data/gold/gold_sample.jsonl）或每行一个 id 的文本")
    e.add_argument("--tag", help="结果另存为 report.<tag>.json / eval_errors.<tag>.jsonl，不覆盖默认 judge 的结果")

    c = sub.add_parser("compare")
    c.add_argument("run_a"); c.add_argument("run_b")
    c.add_argument("--langs", default="en,ja")
    c.add_argument("--origin", choices=["rule", "llm"], help="只比较某一来源的错误")
    c.add_argument("-o", "--out", help="另存 markdown")
    c.add_argument("--tag", help="两边都读 eval_errors.<tag>.jsonl（例如某个 judge 的结果）")
    c.add_argument("--tag-a"); c.add_argument("--tag-b")
    c.add_argument("--allow-mixed", action="store_true", help="两边评测口径（KB / 计分代码 / judge）不同也照样比较")

    f = sub.add_parser("fix", help="定点修订：只改规则 QA 有 major 以上错误、或 judge 报了 critical 的行（见 omt/fix.py）")
    f.add_argument("-r", "--run", required=True); f.add_argument("-o", "--out", required=True)
    f.add_argument("--config", default="config/default.yaml"); f.add_argument("--kb", default="kb")
    f.add_argument("--glossary", action="append", default=[])
    f.add_argument("--tags", default="", help="读哪些 judge 的 eval_errors（逗号分隔；空 = 默认 judge）")
    f.add_argument("--min-severity", default="critical", choices=["minor", "major", "critical"])
    f.add_argument("--backend"); f.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")

    k = sub.add_parser("check")
    k.add_argument("-r", "--run", required=True)
    k.add_argument("--langs", default="en,ja")

    sc = sub.add_parser("scrape", help="米游社 wiki 剧情 → JSONL（本地运行，仅个人研究）")
    sc.add_argument("--chapter", default="config/chapter4_amphoreus.yaml")
    sc.add_argument("--raw-dir", default="data/raw/miyoushe")
    sc.add_argument("-o", "--out", default="data/ch4_amphoreus.jsonl")
    sc.add_argument("--delay", type=float, default=1.5)
    sc.add_argument("--with-mission", action="store_true", help="同时保留任务步骤文本")

    a = ap.parse_args(argv)

    if a.cmd == "scrape":
        from collections import Counter
        from .scrape.miyoushe import fetch, parse_content, to_segments
        ch = yaml.safe_load(Path(a.chapter).read_text(encoding="utf-8"))
        parsed = []
        for q in ch["quests"]:
            try:
                title, lines = parse_content(fetch(q["id"], Path(a.raw_dir), a.delay))
            except Exception as ex:  # noqa: BLE001
                print(f"[skip] {q['id']} {q.get('title')}: {ex}")
                continue
            parsed.append((q["id"], title or q.get("title", ""), lines))
            kinds = Counter(x["kind"] for x in lines)
            print(f"{q['id']} {title}: {dict(kinds)}")
        kinds = ("dialogue", "narration", "option") + (("mission",) if a.with_mission else ())
        segs = to_segments(parsed, kinds)
        dump_jsonl(segs, a.out)
        print(f"{len(segs)} segments, {len({s['scene_id'] for s in segs})} scenes, "
              f"{len({s['speaker'] for s in segs if s['speaker']})} speakers -> {a.out}")

    elif a.cmd == "translate":
        cfg = _load_cfg(a)
        kb = KnowledgeBase.load(a.kb, a.glossary, cfg.get("kb", {}).get("exclude", []))
        segs = load_jsonl(a.input)[: a.limit] if a.limit else load_jsonl(a.input)
        if a.sample_lines:
            segs = sample_scenes(segs, a.sample_lines)
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "config_used.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
        summary = asyncio.run(Pipeline(cfg, kb, a.backend).run(segs, a.out))
        print(json.dumps(summary, ensure_ascii=False, indent=1))

    elif a.cmd == "eval":
        cfg = _load_cfg(a)
        run = Path(a.run)
        kb = KnowledgeBase.load(a.kb, a.glossary + [str(run / "glossary_run.yaml")],
                                cfg.get("kb", {}).get("exclude", []))
        rows = load_rows(run / "translations.jsonl")
        all_rows = rows
        if a.sample_lines:
            rows = sample_scenes(rows, a.sample_lines)
        if a.ids:
            want = read_ids(a.ids)
            rows = [r for r in rows if r["id"] in want]
        if a.refs:
            attach_refs(rows, a.refs)
        langs = cfg.get("pipeline", {}).get("langs", ["en", "ja"])
        ctx = build_ctx(cfg, kb, a.backend) if a.judge else None
        rep = asyncio.run(evaluate(rows, kb, langs, ctx))
        log = run / "run_log.json"
        full_log = json.loads(log.read_text(encoding="utf-8")) if log.exists() else {}
        summ = full_log.get("summary")
        judge = (a.backend or cfg["roles"].get("judge")) if a.judge else None
        rep["_meta"] = (f"{len(rows)}/{len(all_rows)} 行"
                        + (f"（按场景抽样 {a.sample_lines}）" if a.sample_lines else "")
                        + (f"（只评 {a.ids} 中的行）" if a.ids else "")
                        + f"；judge = {judge or '无（只有规则 QA）'}")
        rep["_release"] = release_check(all_rows, langs, full_log.get("failed_chunks"))
        rep["_evaluated_ids"] = [r["id"] for r in rows]  # omt compare 只在两边都评过的行上比较
        rep["_eval_fingerprint"] = eval_fingerprint(kb, ctx)
        errs = [e for lang in langs for e in rep[lang].pop("errors")]
        sfx = f".{a.tag}" if a.tag else ""
        dump_jsonl(errs, run / f"eval_errors{sfx}.jsonl")
        (run / f"report{sfx}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
        (run / f"report{sfx}.md").write_text(render_md(rep, summ), encoding="utf-8")
        print(render_md(rep, summ))

    elif a.cmd == "compare":
        ta, tb = a.tag_a or a.tag, a.tag_b or a.tag
        try:
            rep = compare(a.run_a, a.run_b, a.langs.split(","), a.origin, tag_a=ta, tag_b=tb,
                          allow_mixed=a.allow_mixed)
        except MixedEvalError as ex:
            raise SystemExit(f"[compare] {ex}")
        md = render_compare(rep, a.run_a + (f" [{ta}]" if ta else ""), a.run_b + (f" [{tb}]" if tb else ""))
        if a.out:
            Path(a.out).write_text(md, encoding="utf-8")
        print(md)

    elif a.cmd == "fix":
        from .fix import fix_run
        cfg = _load_cfg(a)
        kb = KnowledgeBase.load(a.kb, a.glossary + [str(Path(a.run) / "glossary_run.yaml")],
                                cfg.get("kb", {}).get("exclude", []))
        tags = [t.strip() or None for t in a.tags.split(",")]
        st = asyncio.run(fix_run(cfg, kb, a.run, a.out, tags, a.min_severity, a.backend))
        print(json.dumps(st, ensure_ascii=False, indent=1))
        raise SystemExit(0 if st.get("release_ready") else 1)

    elif a.cmd == "check":
        run = Path(a.run)
        log = run / "run_log.json"
        failed = json.loads(log.read_text(encoding="utf-8")).get("failed_chunks") if log.exists() else None
        g = release_check(load_rows(run / "translations.jsonl"), a.langs.split(","), failed)
        (run / "release.json").write_text(json.dumps(g, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps(g, ensure_ascii=False, indent=1))
        raise SystemExit(0 if g["release_ready"] else 1)


if __name__ == "__main__":
    main()
