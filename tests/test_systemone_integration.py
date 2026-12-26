"""Unit, security, and falsification tests for nemotron-3.5-decision /v1/systemone integration."""

from __future__ import annotations

import asyncio
import http.server
import json
import os
import sqlite3
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT.parent.parent / "workflows" / "inngest"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ops"))

import lifecycle_run as lr  # noqa: E402
import semantic_vector_tools as svt  # noqa: E402
from neural_controller import live_serving as ls  # noqa: E402
from neural_controller import rlm_distiller as rd  # noqa: E402
from neural_controller import shadow_daemon as sd  # noqa: E402
from neural_controller import systemone_client as sc  # noqa: E402


class _FakeSystemOneServer:
    def __init__(self, handler_fn):
        self.requests: list[tuple[str, dict[str, Any] | None]] = []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                outer.requests.append((self.path, None))
                code, payload = handler_fn("GET", self.path, None)
                body = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(n).decode("utf-8") if n else "{}"
                data = json.loads(raw)
                outer.requests.append((self.path, data))
                code, payload = handler_fn("POST", self.path, data)
                if code in (301, 302, 307):
                    self.send_response(code)
                    self.send_header("Location", "http://127.0.0.1:9999/hijack")
                    self.end_headers()
                    return
                body = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                return

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


def _make_recall_db(db_path: Path, secret_value: str) -> None:
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE entities (
            id INTEGER PRIMARY KEY, name TEXT UNIQUE, entity_type TEXT, tier TEXT,
            archived_at TEXT, superseded_by INTEGER, valid_until TEXT, created_at TEXT
        );
        CREATE TABLE observations (id INTEGER PRIMARY KEY, entity_id INTEGER, content TEXT);
        """
    )
    conn.execute(
        "INSERT INTO entities VALUES (1, 'noisy-neighbor', 'auto_memory/reference', 'reference', NULL, NULL, NULL, '2026-12-20 00:00:00')"
    )
    conn.execute(
        "INSERT INTO observations VALUES (1, 1, ?)",
        (f"Unrelated note with Bearer {secret_value} embedded.",),
    )
    conn.execute(
        "INSERT INTO entities VALUES (2, 'exact-fix', 'auto_memory/reference', 'reference', NULL, NULL, NULL, '2026-12-21 00:00:00')"
    )
    conn.execute(
        "INSERT INTO observations VALUES (2, 2, 'Fix Gemma 4 empty JSON by passing think=False in Ollama chat requests.')"
    )
    conn.commit()
    conn.close()


def test_url_validation_and_redirect_refusal():
    assert (
        sc.validate_systemone_url("http://127.0.0.1:11434/") == "http://127.0.0.1:11434"
    )
    with pytest.raises(ValueError):
        sc.validate_systemone_url("file:///etc/passwd")
    with pytest.raises(ValueError):
        sc.validate_systemone_url("http://user:pass@127.0.0.1:11434")
    with pytest.raises(ValueError):
        sc.validate_systemone_url("http://192.168.0.50:11434", allow_lan=False)
    assert (
        sc.validate_systemone_url("http://192.168.0.50:11434", allow_lan=True)
        == "http://192.168.0.50:11434"
    )
    with pytest.raises(ValueError):
        sc.validate_systemone_url("http://8.8.8.8:11434", allow_lan=True)

    srv = _FakeSystemOneServer(lambda m, p, d: (302, {}))
    try:
        with pytest.raises(sc.SystemOneError, match="redirect"):
            sc.score_pairs_systemone(
                "q", [("a", "b")], url=srv.url, model="nemotron-3.5-decision:latest"
            )
    finally:
        srv.close()


def test_opt_in_deep_rerank_reorders_redacts_and_fails_soft(tmp_path, monkeypatch):
    db_path = tmp_path / "m.db"
    sample_val = "UnitTest" + "BearerPlaceholder987654321"
    _make_recall_db(db_path, sample_val)

    mode = {"fail": False}

    def handler(method, path, data):
        if path == "/api/tags":
            return 200, {"models": [{"name": "nemotron-3.5-decision:latest"}]}
        if mode["fail"]:
            return 500, {"error": "gpu busy"}
        assert path == "/v1/systemone"
        assert sample_val not in data["state"]
        assert "<REDACTED>" in data["state"]
        return 200, {
            "answers": {
                "C0": {"type": "noul", "noul": 0.004},
                "C1": {"type": "noul", "noul": 0.912},
            }
        }

    srv = _FakeSystemOneServer(handler)
    try:
        monkeypatch.setenv("EM_DEEP_RERANK_URL", srv.url)
        monkeypatch.setenv("EM_DEEP_RERANK_MODEL", "nemotron-3.5-decision:latest")
        monkeypatch.setenv("EM_NEURAL_LIVE_RERANK", "0")  # isolate deep_rerank from L1

        async def fake_dense(db, q, limit, viewer, scope, include_superseded=False):
            return json.dumps(
                {
                    "query": q,
                    "count": 2,
                    "confidence": 0.72,
                    "low_confidence": False,
                    "embedder": "local",
                    "results": [
                        {
                            "name": "noisy-neighbor",
                            "entity_type": "auto_memory/reference",
                            "score": 0.72,
                        },
                        {
                            "name": "exact-fix",
                            "entity_type": "auto_memory/reference",
                            "score": 0.65,
                        },
                    ],
                }
            )

        async def fake_lex(q, pool, viewer, scope, match="any"):
            return {
                "success": True,
                "results": [
                    {"name": "noisy-neighbor", "entityType": "auto_memory/reference"},
                    {"name": "exact-fix", "entityType": "auto_memory/reference"},
                ],
            }

        monkeypatch.setattr(svt, "semantic_recall_json", fake_dense)

        # Default (deep_rerank=False): never contacts /v1/systemone
        out_default = json.loads(
            asyncio.new_event_loop().run_until_complete(
                svt.fused_recall_json(
                    db_path,
                    "How to fix Gemma 4 empty JSON?",
                    5,
                    search_nodes_fn=fake_lex,
                )
            )
        )
        assert "deep_rerank" not in out_default
        assert out_default["results"][0]["name"] == "noisy-neighbor"
        assert len(srv.requests) == 0

        # Opt-in deep_rerank=True: promotes exact-fix to rank 1 and attaches deep_rerank_p
        out_deep = json.loads(
            asyncio.new_event_loop().run_until_complete(
                svt.fused_recall_json(
                    db_path,
                    "How to fix Gemma 4 empty JSON?",
                    5,
                    search_nodes_fn=fake_lex,
                    deep_rerank=True,
                )
            )
        )
        assert out_deep["deep_rerank"]["active"] is True
        assert out_deep["deep_rerank"]["endpoint"] == "/v1/systemone"
        assert out_deep["results"][0]["name"] == "exact-fix"
        assert out_deep["results"][0]["deep_rerank_p"] == 0.912
        assert out_deep["results"][1]["name"] == "noisy-neighbor"
        assert out_deep["results"][1]["deep_rerank_p"] == 0.004

        # Falsification: HTTP 500 fails soft and preserves incumbent order
        mode["fail"] = True
        out_fail = json.loads(
            asyncio.new_event_loop().run_until_complete(
                svt.fused_recall_json(
                    db_path,
                    "How to fix Gemma 4 empty JSON?",
                    5,
                    search_nodes_fn=fake_lex,
                    deep_rerank=True,
                )
            )
        )
        assert out_fail["deep_rerank"]["active"] is False
        assert out_fail["results"][0]["name"] == "noisy-neighbor"

        # Status block reports installed/available cleanly
        sc.clear_status_cache()
        st = ls.get_neural_layer_status(db_path, state_dir=tmp_path / "empty_state")
        assert st["deep_rerank"]["installed"] is True
        assert st["deep_rerank"]["calibrated_threshold"] == 0.15
    finally:
        srv.close()


def test_graph_enrichment_systemone_choice_judge_and_fail_closed():
    mode = {"fail": False}

    def handler(method, path, data):
        if mode["fail"]:
            return 503, {"error": "overloaded"}
        assert path == "/v1/systemone"
        assert data["questions"]["N0"]["type"] == "choice"
        return 200, {
            "answers": {
                "N0": {
                    "type": "choice",
                    "choice": "relates_to",
                    "probabilities": {"relates_to": 0.84, "none": 0.01, "causes": 0.15},
                },
                "N1": {
                    "type": "choice",
                    "choice": "none",
                    "probabilities": {"relates_to": 0.01, "none": 0.99},
                },
                "N2": {
                    "type": "choice",
                    "choice": "causes",
                    "probabilities": {"causes": 0.51, "none": 0.49},
                },
            }
        }

    if not (WORKFLOWS / "graph_enrichment.py").is_file():
        pytest.skip("external monorepo workflow graph_enrichment.py not shipped in standalone repo")
    srv = _FakeSystemOneServer(handler)
    try:
        mod = lr.load_workflow_module(WORKFLOWS, "graph_enrichment")
        mod.OLLAMA_URL = srv.url
        mod.JUDGE_MODEL = "nemotron-3.5-decision:latest"
        subject = {
            "id": 100,
            "text": "Added think=False to Gemma 4 calls",
            "neighbors": [
                {
                    "id": 101,
                    "sim": 0.82,
                    "text": "Gemma 4 exhausts num_predict when think is true",
                },
                {"id": 102, "sim": 0.51, "text": "Autumn hike note"},
                {"id": 103, "sim": 0.60, "text": "Borderline pair"},
            ],
        }
        verdicts = mod._judge(subject)
        assert len(verdicts) == 1
        assert verdicts[0]["id"] == 101
        assert verdicts[0]["relation"] == "relates_to"

        # Fail-closed on server fault so caller retries instead of marking seen
        mode["fail"] = True
        with pytest.raises(sc.SystemOneError):
            mod._judge(subject)
    finally:
        srv.close()


def test_shadow_daemon_multi_model_filter_and_calibrated_threshold():
    assert sd._model_filter_matches(
        "nemotron-3.5-decision:latest",
        "autotrust-jev:9b-mxfp8,nemotron-3.5-decision:latest",
    )
    assert not sd._model_filter_matches(
        "gemma4:e2b",
        "autotrust-jev:9b-mxfp8,nemotron-3.5-decision:latest",
    )

    # nemotron-3.5-decision binarizes at calibrated 0.15; autotrust stays at 0.50
    rec_nemo = {
        "prompt": "Check enhanced-memory neural sync status",
        "client": "claude",
        "model": "nemotron-3.5-decision:latest",
        "candidates": [
            {
                "name": "m1",
                "cosine": 0.7,
                "rank": 0,
                "incumbent": True,
                "p_useful": 0.25,
                "text": "sync info",
            },
            {
                "name": "m2",
                "cosine": 0.6,
                "rank": 1,
                "incumbent": True,
                "p_useful": 0.05,
                "text": "unrelated",
            },
        ],
    }
    _, _, y_nemo, _, _, _ = sd._extract_prompt_batch(
        rec_nemo, bow_dim=64, ctx_dim=32, useful_threshold=0.50
    )
    assert y_nemo.tolist() == [1.0, 0.0]

    rec_auto = {**rec_nemo, "model": "autotrust-jev:9b-mxfp8"}
    _, _, y_auto, _, _, _ = sd._extract_prompt_batch(
        rec_auto, bow_dim=64, ctx_dim=32, useful_threshold=0.50
    )
    assert y_auto.tolist() == [0.0, 0.0]


def test_rlm_distiller_default_prefers_gemma4_and_qwen4_before_qwen25():
    assert rd.DEFAULT_MODEL == "gemma4:e4b-it-q8_0" or "EM_DISTILL_MODEL" in os.environ
    assert lr.Config().rlm_model == "gemma4:e4b-it-q8_0"
    assert rd.DEFAULT_MODEL_FALLBACKS.index(
        "gemma4:e4b-it-q8_0"
    ) < rd.DEFAULT_MODEL_FALLBACKS.index("qwen2.5-coder:latest")
    assert rd.DEFAULT_MODEL_FALLBACKS.index(
        "qwen4:35b-a3b-nvfp4"
    ) < rd.DEFAULT_MODEL_FALLBACKS.index("qwen2.5-coder:latest")
