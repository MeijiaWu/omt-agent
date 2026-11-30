"""LLM 抽象层：统一接口 + 磁盘缓存 + 并发限流 + 重试 + 用量统计。

性能要点：
- 缓存键 = (backend, model, system, user, temperature)。重跑/断点续跑时已完成的请求零成本。
- system prompt 刻意设计为“稳定前缀”（L0 规则 + L2 设定），只有 user 部分随块变化：
  Anthropic 走 cache_control，llama.cpp 走 cache_prompt，前缀 KV 都能复用。
- 每个后端一个 Semaphore，本地 4090 和云 API 各自按承载能力限流。
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path


class EmptyResponse(RuntimeError):
    """模型返回空内容：配置问题（思考模式/上下文不够），重试无意义。"""


@dataclass
class LLMRequest:
    system: str
    user: str
    role: str  # context / terms / translate / review / edit —— 用于路由和统计
    temperature: float = 0.2
    max_tokens: int = 4096
    json_mode: bool = True
    meta: dict = field(default_factory=dict)  # 结构化载荷，只给 MockLLM 用，真实后端忽略


@dataclass
class LLMResult:
    text: str
    in_tokens: int = 0
    out_tokens: int = 0
    cached: bool = False
    latency: float = 0.0
    orig: dict | None = None  # 缓存命中时：当初生成的 token / 用时


@dataclass
class Stats:
    calls: int = 0
    cache_hits: int = 0
    in_tokens: int = 0
    out_tokens: int = 0
    latency: float = 0.0
    failures: int = 0
    by_role: dict = field(default_factory=dict)
    events: dict = field(default_factory=dict)  # 拆分重试、漏行补译等，用于观察截断率
    # 「等价成本」：缓存命中也按当初真实生成时的 token / 用时计入，
    # 这样有缓存的运行（消融、重跑）也能比较各配置的推理成本
    equiv_in: int = 0
    equiv_out: int = 0
    equiv_latency: float = 0.0

    def add(self, role: str, r: LLMResult) -> None:
        self.calls += 1
        self.cache_hits += r.cached
        self.in_tokens += r.in_tokens
        self.out_tokens += r.out_tokens
        self.latency += r.latency
        ei, eo, el = (r.orig or {}).get("in", r.in_tokens), (r.orig or {}).get("out", r.out_tokens), \
            (r.orig or {}).get("latency", r.latency)
        self.equiv_in += ei
        self.equiv_out += eo
        self.equiv_latency += el
        d = self.by_role.setdefault(role, {"calls": 0, "in": 0, "out": 0, "cached": 0, "equiv_latency": 0.0})
        d["calls"] += 1
        d["in"] += r.in_tokens
        d["out"] += r.out_tokens
        d["cached"] += r.cached
        d["equiv_latency"] = round(d.get("equiv_latency", 0.0) + el, 2)

    def event(self, name: str, n: int = 1) -> None:
        self.events[name] = self.events.get(name, 0) + n


class LLMClient:
    name = "base"

    def __init__(self, model: str = "", concurrency: int = 4, cache_dir: str | Path | None = None,
                 retries: int = 3, **kw):
        self.model = model
        self.sem = asyncio.Semaphore(concurrency)
        self.retries = retries
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.extra = kw

    async def _call(self, req: LLMRequest) -> LLMResult:  # 子类实现
        raise NotImplementedError

    def _key(self, req: LLMRequest) -> str:
        parts = [self.name, self.model, req.system, req.user, req.temperature]
        tag = self.extra.get("cache_tag")  # 换模型权重/量化时改这个值，避免命中旧模型的结果；不设则与旧缓存兼容
        if tag:
            parts.append(str(tag))
        raw = json.dumps(parts, ensure_ascii=False)
        return hashlib.sha256(raw.encode()).hexdigest()

    def fingerprint(self) -> dict:
        """记录进 run_log 的后端信息（可复现性）。子类可补充实际加载的模型文件。"""
        return {"backend": self.name, "model": self.model, "cache_tag": self.extra.get("cache_tag")}

    def evict(self, req: LLMRequest) -> None:
        """删掉某请求的缓存（例如输出是截断/坏 JSON，不能让重跑一直命中它）。"""
        if self.cache_dir:
            (self.cache_dir / f"{self._key(req)}.json").unlink(missing_ok=True)

    async def complete(self, req: LLMRequest, stats: Stats | None = None) -> LLMResult:
        key = self._key(req)
        path = self.cache_dir / f"{key}.json" if self.cache_dir else None
        if path and path.exists():
            try:
                d = json.loads(path.read_text(encoding="utf-8"))
                r = LLMResult(text=d["text"], cached=True, orig=d.get("cost"))
            except (json.JSONDecodeError, KeyError, TypeError, OSError):
                path.unlink(missing_ok=True)  # 损坏缓存自动清理并重建，不阻断运行
            else:
                if stats:
                    stats.add(req.role, r)
                return r
        last = None
        for attempt in range(self.retries):
            try:
                async with self.sem:
                    t0 = time.perf_counter()
                    r = await self._call(req)
                    r.latency = time.perf_counter() - t0
                if path and r.text.strip():  # 空结果绝不进缓存，否则重跑会一直命中坏结果
                    cost = {"in": r.in_tokens, "out": r.out_tokens, "latency": round(r.latency, 3)}
                    tmp = path.with_suffix(f".{os.getpid()}.tmp")  # 先写临时文件再改名：中断时不留半个缓存文件
                    tmp.write_text(json.dumps({"text": r.text, "cost": cost}, ensure_ascii=False), encoding="utf-8")
                    os.replace(tmp, path)
                if stats:
                    stats.add(req.role, r)
                return r
            except EmptyResponse:
                if stats:
                    stats.failures += 1
                raise
            except Exception as e:  # noqa: BLE001
                code = getattr(getattr(e, "response", None), "status_code", None)
                if code in (400, 401, 403, 404):  # 鉴权/参数错误，重试无意义，直接报错
                    raise RuntimeError(f"{self.name} HTTP {code}: {getattr(e.response, 'text', '')[:300]}") from e
                last = e
                await asyncio.sleep(min(2 ** attempt, 20))
        if stats:
            stats.failures += 1
        raise RuntimeError(f"{self.name} failed after {self.retries} retries: {last}")


def parse_json(text: str):
    """容错解析：去掉 ```json 围栏、截取第一个 {…} 或 […]。"""
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    for o, c in (("{", "}"), ("[", "]")):
        i, j = t.find(o), t.rfind(c)
        if i != -1 and j > i:
            try:
                return json.loads(t[i : j + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError(f"unparseable JSON: {text[:200]}")
