from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

from .base import EmptyResponse, LLMClient, LLMRequest, LLMResult


class OpenAICompatClient(LLMClient):
    """OpenAI 兼容接口：llama.cpp server / vLLM 等本地服务通用。"""
    name = "openai_compat"

    def __init__(self, base_url: str, model: str, api_key_env: str | None = None, **kw):
        super().__init__(model=model, **kw)
        import httpx
        self.base_url = base_url.rstrip("/")
        key = os.environ.get(api_key_env, "") if api_key_env else ""
        if api_key_env and not key:
            raise RuntimeError(f"环境变量 {api_key_env} 未设置：export {api_key_env}=sk-... "
                               f"或在 config 的 roles 里改用 local 后端")
        self.http = httpx.AsyncClient(timeout=600, headers={"Authorization": f"Bearer {key}"} if key else {})

    async def _call(self, req: LLMRequest) -> LLMResult:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": req.system},
                         {"role": "user", "content": req.user + self.extra.get("user_suffix", "")}],
            "temperature": req.temperature,
            "max_tokens": req.max_tokens,
            **self.extra.get("body", {}),  # 例如 llama.cpp 的 {"cache_prompt": true}
        }
        if req.json_mode and self.extra.get("json_grammar", True):
            body["response_format"] = {"type": "json_object"}
        r = await self.http.post(f"{self.base_url}/chat/completions", json=body)
        r.raise_for_status()
        d = r.json()
        u = d.get("usage", {})
        ch = d["choices"][0]
        msg = ch.get("message", {})
        text = re.sub(r"<think>.*?(</think>|$)", "", msg.get("content") or "", flags=re.S).strip()
        if not text:
            reasoning = msg.get("reasoning_content") or ""
            n_in, n_out = u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
            dump = Path(".cache/debug") / f"empty_{int(time.time() * 1000)}.json"
            dump.parent.mkdir(parents=True, exist_ok=True)
            dump.write_text(json.dumps({"request": body, "response": d}, ensure_ascii=False, indent=1), encoding="utf-8")
            if reasoning:
                hint = "模型仍在输出思考内容（reasoning_content 非空），思考模式实际上没关掉"
            elif ch.get("finish_reason") == "length" and n_out < 20:
                hint = (f"prompt {n_in} token 已接近/超过单槽上下文（-c ÷ --parallel），模型来不及生成就停了："
                        f"加大 -c、减小 --parallel，或调小 terms.batch_size / pipeline.chunk_lines")
            else:
                hint = "模型直接输出了结束符：检查 --jinja 聊天模板是否匹配该模型，或去掉 response_format 试试"
            raise EmptyResponse(f"empty content (finish_reason={ch.get('finish_reason')}, prompt_tokens={n_in}, "
                                f"completion_tokens={n_out}, reasoning={len(reasoning)} chars). {hint}. 原始请求/响应: {dump}")
        return LLMResult(text, u.get("prompt_tokens", 0), u.get("completion_tokens", 0))

    def fingerprint(self) -> dict:
        """llama-server 的 /props 给出实际加载的 gguf 和槽位配置，写进 run_log 便于复现。"""
        fp = super().fingerprint()
        fp["base_url"] = self.base_url
        if "localhost" in self.base_url or "127.0.0.1" in self.base_url:
            try:
                import httpx
                d = httpx.get(self.base_url.removesuffix("/v1") + "/props", timeout=2).json()
                fp.update(model_path=d.get("model_path"), total_slots=d.get("total_slots"),
                          n_ctx_per_slot=(d.get("default_generation_settings") or {}).get("n_ctx"))
            except Exception:  # noqa: BLE001 —— 不是 llama-server 或没开，跳过
                pass
        return fp


class AnthropicClient(LLMClient):
    """Anthropic Messages API；system 前缀打 cache_control，跨块复用。"""
    name = "anthropic"

    def __init__(self, model: str, api_key_env: str = "ANTHROPIC_API_KEY", **kw):
        super().__init__(model=model, **kw)
        import httpx
        key = os.environ.get(api_key_env, "")
        if not key:
            raise RuntimeError(f"环境变量 {api_key_env} 未设置：export {api_key_env}=sk-ant-... "
                               f"或在 config 的 roles 里改用 local 后端")
        self.http = httpx.AsyncClient(timeout=600, headers={
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        })

    async def _call(self, req: LLMRequest) -> LLMResult:
        user = req.user + ("\n\nRespond with JSON only." if req.json_mode else "")
        body = {
            "model": self.model,
            "max_tokens": req.max_tokens,
            "temperature": req.temperature,
            "system": [{"type": "text", "text": req.system, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": user}],
        }
        r = await self.http.post("https://api.anthropic.com/v1/messages", json=body)
        r.raise_for_status()
        d = r.json()
        text = "".join(b.get("text", "") for b in d["content"] if b.get("type") == "text")
        u = d.get("usage", {})
        return LLMResult(text, u.get("input_tokens", 0) + u.get("cache_read_input_tokens", 0), u.get("output_tokens", 0))


class MockLLM(LLMClient):
    """离线确定性后端：读 req.meta 而非 prompt，用于端到端测试流水线逻辑与性能统计。

    故意注入一种错误：id 以 '3' 结尾的行，首轮翻译不替换术语（模拟术语不一致），
    用来验证 QA → 修订 闭环确实生效。
    """
    name = "mock"

    @staticmethod
    def _coin(zh: str, lang: str) -> str:
        h = hashlib.sha1(zh.encode()).hexdigest()
        if lang == "en":
            return "Neo" + h[:4].capitalize()
        return "ネオ" + "".join("アイウエオカキクケコ"[int(c, 16) % 10] for c in h[:3])

    @staticmethod
    def _apply(src: str, gloss: dict[str, str], lang: str) -> str:
        t, slots = src, []
        for z in sorted(gloss, key=len, reverse=True):
            if z in t:
                slots.append(gloss[z])
                t = t.replace(z, f"\x00{len(slots) - 1}\x00")
        t = re.sub(r"[一-鿿]+", lambda m: f"<{len(m.group(0))}zh>", t)  # 未译部分打码
        t = re.sub(r"\x00(\d+)\x00", lambda m: slots[int(m.group(1))], t)
        return f"[{lang}] " + t

    async def _call(self, req: LLMRequest) -> LLMResult:
        m = req.meta
        if req.role == "context":
            out = {"summary": f"Scene with {len(m.get('lines', []))} lines.", "speakers": m.get("speakers", [])}
        elif req.role == "terms":
            out = {"terms": [{"zh": z, "en": self._coin(z, "en"), "ja": self._coin(z, "ja"), "type": "coined",
                              "rationale": "mock"} for z in m.get("candidates", [])]}
        elif req.role == "translate":
            g, lang = m["glossary"], m["lang"]
            out = {"translations": [
                {"id": x["id"], "text": self._apply(x["src"], {} if x["id"].endswith("3") else g, lang)}
                for x in m["lines"]]}
        elif req.role in ("review", "judge"):  # judge 就是 role="judge" 的 Reviewer
            if m.get("pair"):
                out = {"winner": "tie", "reason": "mock"}
            else:
                out = {"errors": []}
        elif req.role == "edit":
            g, lang = m["glossary"], m["lang"]
            out = {"translations": [{"id": x["id"], "text": self._apply(x["src"], g, lang)} for x in m["lines"]]}
        else:
            out = {}
        text = json.dumps(out, ensure_ascii=False)
        return LLMResult(text, in_tokens=len(req.system + req.user) // 2, out_tokens=len(text) // 2)


def build_client(cfg: dict, cache_dir: str | None) -> LLMClient:
    cfg = dict(cfg)
    kind = cfg.pop("type")
    cls = {"openai_compat": OpenAICompatClient, "anthropic": AnthropicClient, "mock": MockLLM}[kind]
    return cls(cache_dir=cache_dir, **cfg)
