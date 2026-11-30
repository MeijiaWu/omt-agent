#!/usr/bin/env python3
"""OMT 本地单句翻译 Web 服务（零外部依赖，仅绑定 127.0.0.1）。

用法：
  python3 examples/web_demo.py                          # 默认 http://127.0.0.1:8766，走 config/local.yaml
  python3 examples/web_demo.py --backend mock           # 离线演示（无需启动 llama-server）
  python3 examples/web_demo.py --port 8780 --kb kb
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from omt.agents.review import ReviewerAgent  # noqa: E402
from omt.agents.translator import TranslatorAgent  # noqa: E402
from omt.data import Segment  # noqa: E402
from omt.kb.store import KnowledgeBase  # noqa: E402
from omt.markup import ProtectedText, finalize_text, plain, protect  # noqa: E402
from omt.pipeline import build_ctx, load_config  # noqa: E402
from omt.qa.checks import check_protected_and_final  # noqa: E402
from omt.revise import revise_group  # noqa: E402


async def translate_one(
    *,
    text: str,
    speaker: str = "",
    kind: str = "dialogue",
    langs: list[str] | None = None,
    brief: str = "",
    enable_revise: bool = True,
    apply_voice_flag: bool = True,
    backend: str | None = None,
    cfg: dict,
    kb: KnowledgeBase,
) -> dict[str, Any]:
    """调用 OMT 真实核心流水线翻译单句，返回保护态、命中术语、初译、最终态与双轨质检明细。"""
    langs = [x for x in (langs or ["en", "ja"]) if x in ("en", "ja")] or ["en", "ja"]
    seg = Segment(id="live-1", scene_id="live", order=1, speaker=speaker.strip(), kind=kind, text=text)
    prot = protect(seg.text)
    matched = [
        {
            "zh": t.zh,
            "en": t.en or "",
            "ja": t.ja or "",
            "strict": t.strict,
            "status": t.status,
            "type": t.type,
        }
        for t in kb.lookup(plain(seg.text))
    ]
    persona = kb.persona(seg.speaker) if seg.speaker else None
    card = (
        {
            "zh": persona.zh,
            "en": persona.en or "",
            "ja": persona.ja or "",
            "status": persona.status,
            "ja_first_person": persona.ja_first_person or "",
            "register": persona.register,
            "ja_kana_map": persona.ja_kana_map,
        }
        if persona
        else None
    )

    run_cfg = json.loads(json.dumps(cfg))
    run_cfg["cache_dir"] = None  # 单句交互模式不写/不读缓存，确保每次实时响应
    ctx = build_ctx(run_cfg, kb, backend)

    results: dict[str, Any] = {}
    t_all = time.perf_counter()

    async def run_lang(lang: str) -> tuple[str, dict[str, Any]]:
        t0 = time.perf_counter()
        tr = TranslatorAgent(ctx, lang)
        raw_map = await tr.run([seg], {seg.id: prot}, brief.strip(), [], temperature=0.2)
        draft_prot = ProtectedText(raw_map.get(seg.id, ""))
        draft_final = str(finalize_text(prot, draft_prot, seg.speaker, lang, kb, apply_voice_flag=apply_voice_flag))
        rule_errs = check_protected_and_final(seg.id, seg.text, draft_prot, draft_final, lang, kb, prot, seg.speaker, seg.kind)

        llm_errs = []
        final_text = draft_final
        edit_stats: dict[str, Any] = {}
        revised = False
        if enable_revise:
            rv = ReviewerAgent(ctx, lang, role="review")
            llm_errs = await rv.run([seg], {seg.id: draft_final})
            all_errs = rule_errs + llm_errs
            res = await revise_group(
                [seg],
                {seg.id: draft_prot},
                {seg.id: prot},
                lang,
                ctx,
                {seg.id: all_errs},
                {seg.id: list(all_errs)},
                tr=tr,
                rv=rv,
                glossary=tr.chunk_glossary([seg]),
                thr=float(run_cfg.get("pipeline", {}).get("edit_threshold", 5.0)),
                max_rounds=int(run_cfg.get("pipeline", {}).get("max_edit_rounds", 2)),
                verify=bool(run_cfg.get("pipeline", {}).get("verify_edits", True)),
                rule_fix=bool(run_cfg.get("pipeline", {}).get("rule_fix", True)),
                retranslate=bool(run_cfg.get("pipeline", {}).get("retranslate_fallback", True)),
                voice_transforms=apply_voice_flag,
                brief=brief.strip(),
                log_tag="web",
            )
            final_text = str(res.finals[seg.id])
            revised = final_text != draft_final
            final_errs = res.errs[seg.id]
            rule_errs = [e for e in final_errs if e.origin == "rule"]
            llm_errs = [e for e in final_errs if e.origin == "llm"]
            edit_stats = dict(res.stats)

        return lang, {
            "draft_final": draft_final,
            "final": final_text,
            "revised": revised,
            "rule_errors": [e.to_dict() for e in rule_errs],
            "llm_errors": [e.to_dict() for e in llm_errs],
            "edit_stats": edit_stats,
            "wall_seconds": round(time.perf_counter() - t0, 2),
        }

    pairs = await asyncio.gather(*[run_lang(lang) for lang in langs])
    for lang, data in pairs:
        results[lang] = data

    return {
        "protected_src": prot.text,
        "matched_terms": matched,
        "speaker_card": card,
        "results": results,
        "wall_seconds": round(time.perf_counter() - t_all, 2),
        "tokens_in": ctx.stats.in_tokens,
        "tokens_out": ctx.stats.out_tokens,
        "calls": ctx.stats.calls,
    }


HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>OMT 单句实时翻译</title>
<style>
  :root { --bg:#0f1117; --card:#171a23; --border:#2a2f3f; --text:#e6e9f2; --muted:#9aa3b8; --accent:#5b8cff; --ok:#3ecf8e; --warn:#f5a524; --err:#f35369; }
  * { box-sizing:border-box; }
  body { margin:0; font:14px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); }
  .wrap { max-width:980px; margin:28px auto; padding:0 18px 48px; }
  h1 { font-size:20px; margin:0 0 4px; display:flex; align-items:center; gap:10px; }
  .sub { color:var(--muted); margin:0 0 18px; font-size:13px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px; margin-bottom:14px; }
  .row { display:flex; flex-wrap:wrap; gap:10px; align-items:center; margin-bottom:10px; }
  label { font-size:12px; color:var(--muted); display:flex; flex-direction:column; gap:4px; }
  label.inline { flex-direction:row; align-items:center; color:var(--text); font-size:13px; cursor:pointer; }
  select, input[type=text], textarea { background:#0d1017; color:var(--text); border:1px solid var(--border); border-radius:7px; padding:8px 10px; font:inherit; }
  textarea { width:100%; min-height:84px; resize:vertical; }
  button { background:var(--accent); color:#fff; border:0; border-radius:7px; padding:9px 18px; font-weight:600; cursor:pointer; }
  button:disabled { opacity:.5; cursor:wait; }
  button.ghost { background:#232838; color:var(--text); font-weight:500; padding:5px 10px; font-size:12px; }
  .grid2 { display:grid; grid-template-columns:1fr 1fr; gap:14px; }
  @media (max-width:760px) { .grid2 { grid-template-columns:1fr; } }
  .out-box { background:#0d1017; border:1px solid var(--border); border-radius:8px; padding:12px; font-size:15px; white-space:pre-wrap; word-break:break-word; }
  .tag { display:inline-block; padding:1px 7px; border-radius:999px; font-size:11px; margin-right:6px; background:#232838; color:var(--muted); }
  .tag.ok { background:rgba(62,207,142,.15); color:var(--ok); }
  .tag.warn { background:rgba(245,165,36,.15); color:var(--warn); }
  .tag.err { background:rgba(243,83,105,.15); color:var(--err); }
  .mono { font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:12px; color:#b8c2dc; }
  .err-list { margin:8px 0 0; padding-left:18px; font-size:12px; color:var(--muted); }
  .status { font-size:12px; color:var(--muted); margin-left:auto; }
</style>
</head>
<body>
<div class="wrap">
  <h1>OMT 单句实时翻译 <span class="tag ok" id="kbTag">loading...</span></h1>
  <p class="sub">复用 OMT 真实流水线：占位符保护 → 分层知识库匹配 → 翻译 → 双轨质检（轨道 A 规则 + 轨道 B 语义）→ 修订闭环</p>

  <div class="card">
    <div class="row">
      <span style="font-size:12px;color:var(--muted)">快捷示例：</span>
      <button class="ghost" type="button" onclick="fillEx(0)">占位符 + 性别分支</button>
      <button class="ghost" type="button" onclick="fillEx(1)">缇宝口癖（し→ち）</button>
      <button class="ghost" type="button" onclick="fillEx(2)">白厄台词 + 术语</button>
    </div>
    <label style="margin-bottom:10px">中文原文（支持 {NICKNAME}、&lt;color=#...&gt;、{M#他}{F#她}、{RUBY_B#...}）
      <textarea id="src" placeholder="输入要翻译的中文台词..."></textarea>
    </label>
    <div class="row">
      <label>说话人（角色卡）
        <select id="speaker"><option value="">（无 / 旁白）</option></select>
      </label>
      <label>类型
        <select id="kind">
          <option value="dialogue">dialogue</option>
          <option value="option">option</option>
          <option value="narration">narration</option>
        </select>
      </label>
      <label>后端
        <select id="backend">
          <option value="local">local（本机 llama-server）</option>
          <option value="mock">mock（离线演示）</option>
        </select>
      </label>
      <label style="flex:1;min-width:180px">可选场景背景（英文/中文简述）
        <input id="brief" type="text" placeholder="可留空" />
      </label>
    </div>
    <div class="row" style="margin-bottom:0">
      <label class="inline"><input type="checkbox" id="langEn" checked /> EN</label>
      <label class="inline"><input type="checkbox" id="langJa" checked /> JA</label>
      <label class="inline"><input type="checkbox" id="revise" checked /> 启用双轨审校与修订</label>
      <label class="inline"><input type="checkbox" id="voice" checked /> 启用角色口癖音变</label>
      <button id="go" type="button" onclick="run()">翻译（Ctrl+Enter）</button>
      <span class="status" id="status"></span>
    </div>
  </div>

  <div id="metaCard" class="card" style="display:none">
    <div style="margin-bottom:8px"><strong>保护态 ProtectedText：</strong><span id="protSrc" class="mono"></span></div>
    <div id="termsWrap" style="margin-bottom:6px"></div>
    <div id="cardWrap"></div>
  </div>

  <div id="resGrid" class="grid2"></div>
</div>

<script>
const EXAMPLES = [
  { text: "欢迎来到<color=#ffb7a2>奥赫玛</color>，{NICKNAME}。{M#他}{F#她}就是预言中的客人。", speaker: "阿格莱雅", kind: "dialogue" },
  { text: "白厄，我们一起去看看吧！大家都在等我们呢。", speaker: "缇宝", kind: "dialogue" },
  { text: "黑潮退去之前，我们必须守住火种，绝不能退缩。", speaker: "白厄", kind: "dialogue" }
];
function fillEx(i) {
  const e = EXAMPLES[i];
  document.getElementById("src").value = e.text;
  document.getElementById("speaker").value = e.speaker;
  document.getElementById("kind").value = e.kind;
}
async function init() {
  const r = await fetch("/api/meta");
  const d = await r.json();
  document.getElementById("kbTag").textContent = `KB: ${d.terms} 术语 / ${d.characters.length} 角色`;
  document.getElementById("backend").value = d.default_backend;
  const sel = document.getElementById("speaker");
  for (const c of d.characters) {
    const opt = document.createElement("option");
    opt.value = c.zh;
    opt.textContent = c.zh + (c.ja_first_person ? ` (一人称: ${c.ja_first_person})` : "");
    sel.appendChild(opt);
  }
  fillEx(0);
}
function esc(s) {
  return String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
}
async function run() {
  const text = document.getElementById("src").value.trim();
  if (!text) return;
  const langs = [];
  if (document.getElementById("langEn").checked) langs.push("en");
  if (document.getElementById("langJa").checked) langs.push("ja");
  if (!langs.length) return alert("至少选择一种目标语言");
  const btn = document.getElementById("go");
  const st = document.getElementById("status");
  btn.disabled = true;
  st.textContent = "翻译中...";
  try {
    const resp = await fetch("/api/translate", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        text,
        speaker: document.getElementById("speaker").value,
        kind: document.getElementById("kind").value,
        langs,
        brief: document.getElementById("brief").value,
        enable_revise: document.getElementById("revise").checked,
        apply_voice: document.getElementById("voice").checked,
        backend: document.getElementById("backend").value
      })
    });
    const d = await resp.json();
    if (!resp.ok) throw new Error(d.error || resp.statusText);
    st.textContent = `完成：${d.wall_seconds}s | calls=${d.calls} | in=${d.tokens_in} / out=${d.tokens_out}`;
    document.getElementById("metaCard").style.display = "block";
    document.getElementById("protSrc").textContent = d.protected_src;
    document.getElementById("termsWrap").innerHTML = "<strong>命中术语：</strong>" + (
      d.matched_terms.length
        ? d.matched_terms.map(t => `<span class="tag ${t.strict?'ok':''}">${esc(t.zh)} → EN:${esc(t.en)} / JA:${esc(t.ja)}${t.strict?'':' (soft)'}</span>`).join(" ")
        : "<span class='tag'>无</span>"
    );
    document.getElementById("cardWrap").innerHTML = d.speaker_card
      ? `<strong>角色卡：</strong><span class="tag">${esc(d.speaker_card.zh)} (${esc(d.speaker_card.status)})</span>` +
        (d.speaker_card.ja_first_person ? `<span class="tag">一人称: ${esc(d.speaker_card.ja_first_person)}</span>` : "") +
        (d.speaker_card.register?.ja ? `<span class="tag">JA 语域: ${esc(d.speaker_card.register.ja)}</span>` : "")
      : "";

    const grid = document.getElementById("resGrid");
    grid.innerHTML = "";
    for (const [lang, res] of Object.entries(d.results)) {
      const errs = [...res.rule_errors, ...res.llm_errors];
      const enf = errs.filter(e => (e.mode || "enforce") === "enforce");
      const aud = errs.filter(e => e.mode === "audit");
      const badge = enf.length === 0 ? `<span class="tag ok">0 扣分错</span>` : `<span class="tag err">${enf.length} 处扣分错</span>`;
      const revBadge = res.revised ? `<span class="tag warn">已修订</span>` : "";
      const audBadge = aud.length ? `<span class="tag">audit: ${aud.length}</span>` : "";
      const errHtml = errs.length
        ? `<ul class="err-list">${errs.map(e => `<li>[${esc(e.origin)}/${esc(e.mode||"enforce")}] <b>${esc(e.severity)}</b> ${esc(e.category)} ${e.span?`<code>${esc(e.span)}</code> `:""}${esc(e.note)}</li>`).join("")}</ul>`
        : "";
      const draftHtml = res.revised ? `<div style="margin-top:8px;font-size:12px;color:var(--muted)">初译：${esc(res.draft_final)}</div>` : "";
      const div = document.createElement("div");
      div.className = "card";
      div.innerHTML = `
        <div class="row" style="margin-bottom:8px">
          <strong style="font-size:16px">${lang.toUpperCase()}</strong>
          ${badge}${revBadge}${audBadge}
          <span class="status">${res.wall_seconds}s</span>
        </div>
        <div class="out-box">${esc(res.final)}</div>
        ${draftHtml}${errHtml}
      `;
      grid.appendChild(div);
    }
  } catch (e) {
    st.textContent = "错误：" + e.message;
  } finally {
    btn.disabled = false;
  }
}
document.addEventListener("keydown", e => { if ((e.ctrlKey || e.metaKey) && e.key === "Enter") run(); });
init();
</script>
</body>
</html>
"""


def make_handler(cfg: dict, kb: KnowledgeBase, default_backend: str):
    chars = sorted(
        [{"zh": c.zh, "ja_first_person": c.ja_first_person or ""} for c in kb.characters.values()],
        key=lambda x: x["zh"],
    )
    meta_bytes = json.dumps(
        {"terms": len(kb.terms), "characters": chars, "default_backend": default_backend},
        ensure_ascii=False,
    ).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str = "application/json; charset=utf-8"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):
            pass  # 保持终端清爽

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, HTML.encode("utf-8"), "text/html; charset=utf-8")
            elif self.path == "/api/meta":
                self._send(200, meta_bytes)
            else:
                self._send(404, b'{"error":"not found"}')

        def do_POST(self):
            if self.path != "/api/translate":
                self._send(404, b'{"error":"not found"}')
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                text = str(payload.get("text") or "").strip()
                if not text:
                    self._send(400, json.dumps({"error": "text 不能为空"}, ensure_ascii=False).encode("utf-8"))
                    return
                req_backend = payload.get("backend") or default_backend
                out = asyncio.run(
                    translate_one(
                        text=text,
                        speaker=str(payload.get("speaker") or ""),
                        kind=str(payload.get("kind") or "dialogue"),
                        langs=payload.get("langs") or ["en", "ja"],
                        brief=str(payload.get("brief") or ""),
                        enable_revise=bool(payload.get("enable_revise", True)),
                        apply_voice_flag=bool(payload.get("apply_voice", True)),
                        backend=req_backend,
                        cfg=cfg,
                        kb=kb,
                    )
                )
                self._send(200, json.dumps(out, ensure_ascii=False).encode("utf-8"))
            except Exception as ex:  # noqa: BLE001
                self._send(500, json.dumps({"error": str(ex)}, ensure_ascii=False).encode("utf-8"))

    return Handler


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="OMT 本地单句实时翻译 Web 服务")
    ap.add_argument("--config", default=str(ROOT / "config/local.yaml"))
    ap.add_argument("--kb", default=str(ROOT / "kb"))
    ap.add_argument("--backend", default="local", choices=["local", "mock"], help="前端默认选中的后端")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8766)
    a = ap.parse_args(argv)

    kb_path = Path(a.kb)
    if not kb_path.exists():
        kb_path = ROOT / "tests/fixtures/kb"
    cfg = load_config(a.config)
    kb = KnowledgeBase.load(kb_path)
    server = ThreadingHTTPServer((a.host, a.port), make_handler(cfg, kb, a.backend))
    print(f"[web_demo] listening on http://{a.host}:{a.port} (kb={kb_path}, terms={len(kb.terms)}, chars={len(kb.characters)}, default_backend={a.backend})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[web_demo] stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
