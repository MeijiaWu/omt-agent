"""两次运行的配对比较：按场景做 bootstrap，判断 MQM 的差异是不是噪声。

用法：omt compare runs/full_v2 runs/full_v3   （两边都要先跑过 omt eval，生成 eval_errors.jsonl）

为什么按场景重抽样：同一场景内的行高度相关（同一批说话人、同一次块级翻译），
按行重抽样会低估方差、得到过窄的置信区间。只比较两边都有的行（例如同一份抽样）。
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from .evaluate import load_rows
from .markup import plain


def _sfx(tag: str | None) -> str:
    return f".{tag}" if tag else ""


def load_errors(run: str | Path, tag: str | None = None) -> list[dict]:
    p = Path(run) / f"eval_errors{_sfx(tag)}.jsonl"
    if not p.exists():
        raise FileNotFoundError(f"{p} 不存在：先运行 omt eval -r {run} [--judge]" + (f" --tag {tag}" if tag else ""))
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


class MixedEvalError(ValueError):
    """两边的评测口径不同（KB / 计分代码 / judge），比较结果不能当版本差异。"""


def _report(run: str | Path, tag: str | None) -> dict:
    p = Path(run) / f"report{_sfx(tag)}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def fingerprint_diff(rep_a: dict, rep_b: dict) -> list[str] | None:
    """口径不同的字段；任一边是旧报告（没记指纹）→ None（无法判断）。每次运行自己的术语表不算。"""
    fa, fb = rep_a.get("_eval_fingerprint"), rep_b.get("_eval_fingerprint")
    if fa is None or fb is None:
        return None
    return [k for k in ("kb", "code", "judge") if fa.get(k) != fb.get(k)]


# 运行间随机性基准（来自同配置 5511 行全量 3 次独立运行统计）：
# 同配置两次运行的「每 100 字罚分」差值的均方根，以及两次之间译文不同的行占比。
# 配对 bootstrap 只对场景重抽样，不含这部分随机性 → 用它给差值标一个噪声下限（量级估计，不是精确阈值）
RUN_NOISE = {("qwen", "en"): (0.0442, 0.556), ("qwen", "ja"): (0.1432, 0.691),
             ("gemma", "en"): (0.0829, 0.556), ("gemma", "ja"): (0.0691, 0.691)}
_NOISE_LINES = 5511


def judge_kind(rep: dict, tag: str | None) -> str:
    """judge 是 Qwen 还是 Gemma：优先看口径指纹里的模型文件，旧报告按 tag 猜（本项目默认 judge 是 Qwen）。"""
    j = (rep.get("_eval_fingerprint") or {}).get("judge") or {}
    path = f"{j.get('model_path') or ''} {j.get('model') or ''}".lower()
    if "gemma" in path or (not path.strip() and tag and "gemma" in tag):
        return "gemma"
    return "qwen"


def run_noise(judge: str, lang: str, n_changed: int, n_lines: int) -> float | None:
    """只有两边译文不同的行带采样随机性：sd ∝ √(不同的行数) / 总行数，按 501 行实测值缩放。"""
    ref = RUN_NOISE.get((judge, lang))
    if not ref or not n_lines:
        return None
    rms, frac = ref
    return rms * (n_changed / (frac * _NOISE_LINES)) ** 0.5 * (_NOISE_LINES / n_lines)


def judge_failed(rep: dict, lang: str) -> set[str]:
    """judge 没评上的行：只剩规则错误，比较时当成「零 LLM 错误」会偏乐观 → 排除。"""
    return set((rep.get(lang) or {}).get("judge_failed_segments") or [])


def evaluated_ids(run: str | Path, tag: str | None = None) -> set[str] | None:
    """这次评测实际覆盖的行（--sample-lines 时只是一部分）；旧报告没有记录 → None（= 全部行）。"""
    p = Path(run) / f"report{_sfx(tag)}.json"
    if not p.exists():
        return None
    ids = json.loads(p.read_text(encoding="utf-8")).get("_evaluated_ids")
    return set(ids) if ids is not None else None


def flag_agreement(errs_a: list[dict], errs_b: list[dict], ids: set[str], lang: str) -> dict:
    """行级一致性：两边是否都认为这一行有 major/critical 错误。Cohen's kappa 校正了偶然一致。
    同一译文、两个 judge → judge 间一致性；同一 judge、两个版本 → 版本间有多少行的判定变了。"""
    def flagged(errs):
        return {e["seg_id"] for e in errs if e["lang"] == lang and e["severity"] in ("major", "critical")} & ids
    fa, fb, n = flagged(errs_a), flagged(errs_b), len(ids) or 1
    both, only_a, only_b = len(fa & fb), len(fa - fb), len(fb - fa)
    agree = (n - only_a - only_b) / n
    pa, pb = len(fa) / n, len(fb) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return {"flagged_a": len(fa), "flagged_b": len(fb), "both": both, "agreement": round(agree, 4),
            "kappa": round((agree - pe) / (1 - pe), 4) if pe < 1 else 1.0}


def _penalty(e: dict) -> float:
    if e["category"] == "fluency/punctuation" and e["severity"] == "minor":
        return 0.1
    return {"critical": 25.0, "major": 5.0, "minor": 1.0}.get(e["severity"], 1.0)


def paired_bootstrap(a_by_scene: dict, b_by_scene: dict, chars_by_scene: dict, n: int = 2000,
                     seed: int = 0) -> dict:
    """统计量：B − A 的「每 100 原文字符罚分」。返回点估计、95% 区间、B 更差的概率。"""
    scenes = sorted(chars_by_scene)
    rng = random.Random(seed)

    def stat(sample):
        c = sum(chars_by_scene[s] for s in sample) or 1
        return 100 * (sum(b_by_scene.get(s, 0) for s in sample) - sum(a_by_scene.get(s, 0) for s in sample)) / c

    point = stat(scenes)
    boots = sorted(stat([rng.choice(scenes) for _ in scenes]) for _ in range(n))
    return {"diff_per_100_chars": round(point, 3),
            "ci95": [round(boots[int(0.025 * n)], 3), round(boots[int(0.975 * n) - 1], 3)],
            "p_b_worse": round(sum(x > 0 for x in boots) / n, 3), "scenes": len(scenes)}


def compare(run_a: str | Path, run_b: str | Path, langs: list[str], origin: str | None = None,
            top_categories: int = 6, tag_a: str | None = None, tag_b: str | None = None,
            allow_mixed: bool = False) -> dict:
    rep_a, rep_b = _report(run_a, tag_a), _report(run_b, tag_b)
    # 同一份译文、两个 judge / 两套 KB（κ、口径影响）本来就是比口径，不检查
    same_run = Path(run_a).resolve() == Path(run_b).resolve()
    diff = None if same_run else fingerprint_diff(rep_a, rep_b)
    if diff and not allow_mixed:
        raise MixedEvalError(f"两边评测口径不同（{', '.join(diff)}），差异不能算成版本差异。"
                             "用同一套 KB / judge 重评，或加 --allow-mixed")
    rows_a = {r["id"]: r for r in load_rows(Path(run_a) / "translations.jsonl")}
    rows_b = {r["id"]: r for r in load_rows(Path(run_b) / "translations.jsonl")}
    common = set(rows_a) & set(rows_b)
    for ev in (evaluated_ids(run_a, tag_a), evaluated_ids(run_b, tag_b)):
        if ev is not None:
            common &= ev  # 只比两边都评过的行，否则没评的行会被当成「零错误」
    # 同一个 id 两边原文不同（重抓后行号错位）→ 不是同一句，排除
    zh_mismatch = {i for i in common if rows_a[i]["zh"] != rows_b[i]["zh"]}
    common -= zh_mismatch
    # 总分比较（origin is None）跳过被去重的重复条目；单来源比较（--origin llm/rule）保留全部原始条目
    def _keep(e: dict) -> bool:
        if e["seg_id"] not in common:
            return False
        if origin is None:
            return not e.get("deduped")
        return e["origin"] == origin

    errs_a = [e for e in load_errors(run_a, tag_a) if _keep(e)]
    errs_b = [e for e in load_errors(run_b, tag_b) if _keep(e)]
    scene_of = {i: rows_a[i]["scene_id"] for i in common}
    out: dict = {"common_segments": len(common), "origin": origin or "all",
                 "fingerprint": "same_run" if same_run else ("missing" if diff is None else (diff or "match")),
                 "excluded": {"zh_mismatch": len(zh_mismatch)}}
    for lang in langs:
        failed = (judge_failed(rep_a, lang) | judge_failed(rep_b, lang)) & common
        out["excluded"][f"judge_failed_{lang}"] = len(failed)
        ids = common - failed
        chars = defaultdict(int)
        for i in ids:
            chars[scene_of[i]] += len(plain(rows_a[i]["zh"]))
        errs_a_l = [e for e in errs_a if e["seg_id"] in ids]
        errs_b_l = [e for e in errs_b if e["seg_id"] in ids]
        def agg(errs, cat=None):
            d = defaultdict(float)
            for e in errs:
                if e["lang"] == lang and (cat is None or e["category"] == cat):
                    d[scene_of[e["seg_id"]]] += _penalty(e)
            return d
        cats = defaultdict(lambda: [0, 0])
        for e in errs_a_l:
            if e["lang"] == lang:
                cats[e["category"]][0] += 1
        for e in errs_b_l:
            if e["lang"] == lang:
                cats[e["category"]][1] += 1
        top = sorted(cats, key=lambda c: -max(cats[c]))[:top_categories]
        total = paired_bootstrap(agg(errs_a_l), agg(errs_b_l), chars)
        same_ids = {i for i in ids if rows_a[i].get(lang, "") == rows_b[i].get(lang, "")}
        changed = len(ids) - len(same_ids)
        id_noise = {
            "lines": len(same_ids),
            "errors_a": sum(1 for e in errs_a_l if e["lang"] == lang and e["seg_id"] in same_ids),
            "errors_b": sum(1 for e in errs_b_l if e["lang"] == lang and e["seg_id"] in same_ids),
        }
        kind = judge_kind(rep_b, tag_b)
        sd = run_noise(kind, lang, changed, len(ids))
        noise = {"changed_lines": changed, "judge": kind, "noise_sd": None if sd is None else round(sd, 3),
                 "within_noise": sd is not None and changed > 0 and abs(total["diff_per_100_chars"]) < 2 * sd}
        out[lang] = {"segments": len(ids), "total": total, "run_noise": noise,
                     "identical_lines_errors": id_noise,
                     "flag_agreement": flag_agreement(errs_a_l, errs_b_l, ids, lang),
                     "by_category": {c: {"count_a": cats[c][0], "count_b": cats[c][1],
                                         **paired_bootstrap(agg(errs_a_l, c), agg(errs_b_l, c), chars)}
                                     for c in top}}
    return out


def render_compare(rep: dict, a: str, b: str) -> str:
    L = [f"# Compare: A = `{a}`  vs  B = `{b}`", "",
         f"共同行数 {rep['common_segments']}，错误来源 {rep['origin']}。差值 = B − A（每 100 原文字符罚分，越小越好）；"
         "按场景配对 bootstrap，95% 区间跨过 0 = 差异不显著。",
         f"评测口径：{rep.get('fingerprint')}；排除的行：{rep.get('excluded')}", ""]
    for lang, d in rep.items():
        if not isinstance(d, dict) or "total" not in d:
            continue
        t = d["total"]
        L += [f"## {lang.upper()}", "", "| 项 | A 条数 | B 条数 | B−A | 95% CI | P(B 更差) |", "|---|---|---|---|---|---|",
              f"| **总罚分** | | | {t['diff_per_100_chars']} | {t['ci95']} | {t['p_b_worse']} |"]
        rn = d.get("run_noise")
        if rn and rn["changed_lines"]:
            warn = ("**在运行间噪声范围内（< 2σ），不能当版本差异**" if rn["within_noise"]
                    else "超出运行间噪声的 2σ")
            L.insert(len(L) - 3, f"两边译文不同的行 {rn['changed_lines']}/{d['segments']}；"
                                 f"运行间噪声 σ ≈ {rn['noise_sd']}（{rn['judge']}，按 02 §4.5b 缩放，量级估计）→ {warn}。"
                                 "bootstrap 的 CI 不含这部分随机性。\n")
        fa = d.get("flag_agreement")
        for c, x in d["by_category"].items():
            L.append(f"| {c} | {x['count_a']} | {x['count_b']} | {x['diff_per_100_chars']} | {x['ci95']} | {x['p_b_worse']} |")
        if fa:
            L += ["", f"行级一致性（有 major/critical 的行）：A {fa['flagged_a']} 行、B {fa['flagged_b']} 行、"
                      f"两边都有 {fa['both']} 行；一致率 {fa['agreement']}，Cohen's κ = {fa['kappa']}"]
        idn = d.get("identical_lines_errors")
        if idn and idn["lines"]:
            L.append(f"噪声检查（译文相同的 {idn['lines']} 行）：A 报 {idn['errors_a']} 条、B 报 {idn['errors_b']} 条")
        L.append("")
    return "\n".join(L)
