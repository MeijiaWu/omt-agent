"""数据层：统一的 Segment 结构 + JSONL 读写与场景切块。

JSONL 格式：每行一个对象 {id, text, scene_id?, order?, speaker?, kind?, refs?}
—— 有说话人和场景信息时质量最好（角色口吻、上下文）。
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from pydantic import BaseModel, ConfigDict, Field


class Segment(BaseModel):
    model_config = ConfigDict(extra="forbid")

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


def read_jsonl(path: str | Path) -> list[dict]:
    """统一 JSONL 读取入口：逐行解析非空行返回 dict 列表。"""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_jsonl(path: str | Path) -> list[Segment]:
    return [Segment(**r) for r in read_jsonl(path)]


def dump_jsonl(rows: Iterable[dict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def group_scenes(segs: list[Segment], max_lines: int = 40, max_chars: int = 0) -> list[list[Segment]]:
    """按场景分组，长场景按行数（max_lines）与字符数（max_chars，>0 生效）双上限切块。"""
    by_scene: dict[str, list[Segment]] = defaultdict(list)
    for s in segs:
        by_scene[s.scene_id].append(s)
    chunks = []
    for scene in by_scene.values():
        scene.sort(key=lambda s: s.order)
        cur: list[Segment] = []
        cur_chars = 0
        for s in scene:
            n_ch = len(s.text)
            if cur and (len(cur) >= max_lines or (max_chars > 0 and cur_chars + n_ch > max_chars)):
                chunks.append(cur)
                cur, cur_chars = [], 0
            cur.append(s)
            cur_chars += n_ch
        if cur:
            chunks.append(cur)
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
