"""数据层：统一的 Segment 结构 + 两种输入来源。

1. JSONL（推荐）：每行一个对象 {id, text, scene_id?, order?, speaker?, kind?, refs?}
   —— 有说话人和场景信息时质量最好（角色口吻、上下文）。
2. TextMap 版本差分：TextMapCHS.json(旧版本) vs TextMapCHS.json(3.0)，
   新增/改动的 hash 即 3.0 新文本；可选 scene_map.csv 补充 hash→场景/说话人/顺序。
   官方 EN/JP TextMap 若提供，作为 refs 只用于评测，绝不进入翻译 prompt。
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from pydantic import BaseModel, Field


class Segment(BaseModel):
    id: str
    text: str
    scene_id: str = "_noscene"
    order: int = 0
    speaker: str | None = None
    kind: str = "dialogue"  # dialogue / mission / item / book / ui ...
    refs: dict[str, str] = Field(default_factory=dict)  # lang -> 官方译文（仅评测用）
    meta: dict = Field(default_factory=dict)  # 来源信息：任务名、小节标题、分支路径等

    @property
    def content_hash(self) -> str:
        return hashlib.sha1(self.text.encode("utf-8")).hexdigest()[:16]


def load_jsonl(path: str | Path) -> list[Segment]:
    segs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                segs.append(Segment(**json.loads(line)))
    return segs


def dump_jsonl(rows: Iterable[dict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _load_textmap(path: str | Path | None) -> dict[str, str]:
    if not path:
        return {}
    with open(path, encoding="utf-8") as f:
        return {str(k): v for k, v in json.load(f).items()}


def from_textmap_diff(
    new_chs: str | Path,
    old_chs: str | Path | None = None,
    ref_en: str | Path | None = None,
    ref_ja: str | Path | None = None,
    scene_map: str | Path | None = None,
    min_len: int = 2,
) -> list[Segment]:
    """取出 new 版本中新增或改动的中文条目。

    scene_map.csv 列：hash,scene_id,order,speaker,kind（可缺列）。没有 scene_map 时
    所有条目落在 _noscene，按 hash 数值排序（上下文质量会下降，但流程可跑）。
    """
    new, old = _load_textmap(new_chs), _load_textmap(old_chs)
    en, ja = _load_textmap(ref_en), _load_textmap(ref_ja)
    meta: dict[str, dict] = {}
    if scene_map:
        with open(scene_map, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                meta[row["hash"]] = row

    segs = []
    for h, text in new.items():
        if not text or len(text.strip()) < min_len:
            continue
        if old and old.get(h) == text:
            continue
        m = meta.get(h, {})
        refs = {k: v for k, v in (("en", en.get(h)), ("ja", ja.get(h))) if v}
        segs.append(
            Segment(
                id=h,
                text=text,
                scene_id=m.get("scene_id") or "_noscene",
                order=int(m.get("order") or 0),
                speaker=m.get("speaker") or None,
                kind=m.get("kind") or "dialogue",
                refs=refs,
            )
        )
    segs.sort(key=lambda s: (s.scene_id, s.order, int(s.id) if s.id.lstrip("-").isdigit() else 0))
    return segs


def group_scenes(segs: list[Segment], max_lines: int = 40) -> list[list[Segment]]:
    """按场景分组，长场景切成 ≤max_lines 的块（翻译的最小调度单元）。"""
    by_scene: dict[str, list[Segment]] = defaultdict(list)
    for s in segs:
        by_scene[s.scene_id].append(s)
    chunks = []
    for scene in by_scene.values():
        scene.sort(key=lambda s: s.order)
        for i in range(0, len(scene), max_lines):
            chunks.append(scene[i : i + max_lines])
    return chunks


def sample_scenes(items: list, n_lines: int, seed: str = "omt") -> list:
    """按整场景确定性抽样，直到行数 ≥ n_lines；保留原顺序。
    以场景为单位：译者和 judge 都需要连续上下文；按 id 哈希：不同运行抽到同一批行，可做配对比较。"""
    sid = lambda x: x["scene_id"] if isinstance(x, dict) else x.scene_id  # noqa: E731
    sizes: dict[str, int] = defaultdict(int)
    for x in items:
        sizes[sid(x)] += 1
    order = sorted(sizes, key=lambda k: hashlib.sha1(f"{seed}:{k}".encode()).hexdigest())
    keep, n = set(), 0
    for k in order:
        if n >= n_lines:
            break
        keep.add(k)
        n += sizes[k]
    return [x for x in items if sid(x) in keep]
