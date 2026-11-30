"""本地单句翻译网页服务（examples/web_demo.py）单元测试（使用 mock 后端与公开示例 KB）。"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_web_demo():
    spec = importlib.util.spec_from_file_location("web_demo", ROOT / "examples/web_demo.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_web_demo_translate_one_mock():
    wd = _load_web_demo()
    cfg = wd.load_config(ROOT / "config/default.yaml")
    kb = wd.KnowledgeBase.load(ROOT / "tests/fixtures/kb")
    out = asyncio.run(
        wd.translate_one(
            text="欢迎来到<color=#ffb7a2>奥赫玛</color>，{NICKNAME}。{M#他}{F#她}就是预言中的客人。",
            speaker="阿格莱雅",
            kind="dialogue",
            langs=["en", "ja"],
            enable_revise=True,
            apply_voice_flag=True,
            backend="mock",
            cfg=cfg,
            kb=kb,
        )
    )
    assert "⟦T1⟧" in out["protected_src"] and "⟦P1⟧" in out["protected_src"]
    assert any(t["zh"] == "奥赫玛" and t["en"] == "Okhema" for t in out["matched_terms"])
    assert out["speaker_card"] and out["speaker_card"]["zh"] == "阿格莱雅"
    assert set(out["results"]) == {"en", "ja"}
    assert out["results"]["en"]["final"] and out["results"]["ja"]["final"]


def test_web_demo_http_endpoints():
    wd = _load_web_demo()
    cfg = wd.load_config(ROOT / "config/default.yaml")
    kb = wd.KnowledgeBase.load(ROOT / "tests/fixtures/kb")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), wd.make_handler(cfg, kb, "mock"))
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as r:
            assert r.status == 200 and "OMT 单句实时翻译" in r.read().decode("utf-8")
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/meta", timeout=5) as r:
            meta = json.loads(r.read().decode("utf-8"))
            assert meta["terms"] > 0 and len(meta["characters"]) >= 5
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/translate",
            data=json.dumps({"text": "奥赫玛见。", "speaker": "白厄", "langs": ["ja"], "backend": "mock"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            res = json.loads(r.read().decode("utf-8"))
            assert r.status == 200 and "ja" in res["results"] and res["results"]["ja"]["final"]
        bad = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/translate",
            data=json.dumps({"text": "   "}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(bad, timeout=5)
            raise AssertionError("expected HTTP 400 for empty text")
        except urllib.error.HTTPError as e:
            assert e.code == 400
    finally:
        srv.shutdown()
        srv.server_close()
