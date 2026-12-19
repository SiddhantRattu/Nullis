"""Tests for native in-process Apex ONNX inference, 1-click companion downloads, and HF/Geo routing."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rag_agent.model_hub import (
    CURATED_HF_MODELS,
    HFDownloadManager,
    extract_quant_label,
    list_installed_models,
    safe_companion_path,
    safe_model_path,
    validate_model_filename,
    validate_repo_subpath,
)
from rag_agent.providers.apex_onnx import (
    ApexOnnxEngine,
    ApexOnnxProvider,
    format_apex_chat_prompt,
    get_apex_onnx_manager,
    trim_at_stop,
)
from rag_agent.providers.hf_local import HFLocalProvider
from rag_agent.server.app import create_app
from rag_agent.server.runtime import ServerRuntime


class _WordTokenizer:
    """Minimal deterministic tokenizer matching tokenizers.Tokenizer interface for unit tests."""

    def __init__(self, vocab: dict[str, int]) -> None:
        self.vocab = dict(vocab)
        self.id_to_tok = {v: k for k, v in vocab.items()}

    def token_to_id(self, token: str) -> int | None:
        return self.vocab.get(token)

    def encode(self, text: str):
        ids = [self.vocab.get(w, 3) for w in text.split()]
        return SimpleNamespace(ids=ids)

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        specials = {0, 1, 2}
        pieces = []
        for i in ids:
            if skip_special_tokens and i in specials:
                continue
            pieces.append(self.id_to_tok.get(i, ""))
        return "".join(pieces)


class _FakeOrtSession:
    """Fake ONNX Runtime session verifying unified KV + Canon cache stepping."""

    def __init__(self, script_ids: list[int], vocab_size: int = 32) -> None:
        self.script_ids = list(script_ids)
        self.vocab_size = vocab_size
        self.calls: list[dict[str, tuple[int, ...]]] = []
        self._step = 0

    def get_inputs(self):
        return [
            SimpleNamespace(name="input_ids", shape=["batch", "seq_len"]),
            SimpleNamespace(name="past_k", shape=[2, "batch", 2, "past_len", 8]),
            SimpleNamespace(name="past_v", shape=[2, "batch", 2, "past_len", 8]),
            SimpleNamespace(name="canon_a_cache", shape=[2, "batch", 16, 3]),
        ]

    def get_outputs(self):
        return [
            SimpleNamespace(name="logits", shape=["batch", "seq_len", self.vocab_size]),
            SimpleNamespace(name="present_k", shape=[2, "batch", 2, "total_len", 8]),
            SimpleNamespace(name="present_v", shape=[2, "batch", 2, "total_len", 8]),
            SimpleNamespace(name="present_canon_a", shape=[2, "batch", 16, 3]),
        ]

    def run(self, output_names, feed):
        self.calls.append({k: tuple(v.shape) for k, v in feed.items()})
        input_ids = feed["input_ids"]
        past_k = feed["past_k"]
        past_v = feed["past_v"]
        canon_a = feed["canon_a_cache"]

        bsz, seq_len = input_ids.shape
        past_len = past_k.shape[3]
        total_len = past_len + seq_len

        logits = np.full((bsz, seq_len, self.vocab_size), -10.0, dtype=np.float32)
        target_id = (
            self.script_ids[self._step] if self._step < len(self.script_ids) else 2
        )
        logits[0, -1, target_id] = 10.0
        self._step += 1

        present_k = np.zeros((2, bsz, 2, total_len, 8), dtype=np.float32)
        present_v = np.zeros((2, bsz, 2, total_len, 8), dtype=np.float32)
        present_canon_a = canon_a + 1.0
        return [logits, present_k, present_v, present_canon_a]


class ApexOnnxEngineTests(unittest.TestCase):
    def test_prompt_formatting_and_stop_trimming_match_serve_apex(self) -> None:
        prompt = format_apex_chat_prompt(
            [
                {"role": "system", "content": "You are Nullis Geo."},
                {"role": "user", "content": "What is EPA nitrate MCL?"},
            ]
        )
        self.assertEqual(
            prompt,
            "System:\nYou are Nullis Geo.\n\nUser:\nWhat is EPA nitrate MCL?\n\nAssistant:",
        )
        trimmed, hit = trim_at_stop("10 mg/L as N.\nUser:\nNext question", ("\nUser:", "\nSystem:"))
        self.assertTrue(hit)
        self.assertEqual(trimmed, "10 mg/L as N.")

    def test_apex_onnx_engine_prefill_cached_decode_streaming_and_stop_holdback(self) -> None:
        vocab = {
            "<|pad|>": 0,
            "<|bos|>": 1,
            "<|eos|>": 2,
            "unk": 3,
            "EPA ": 4,
            "MCL ": 5,
            "is ": 6,
            "10 mg/L.": 7,
            "\nUser:": 8,
            "leaked": 9,
        }
        tok = _WordTokenizer(vocab)
        # Emit tokens culminating in "\nUser:" stop sequence — "leaked" must NEVER be emitted!
        fake_sess = _FakeOrtSession([4, 5, 6, 7, 8, 9], vocab_size=32)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            model_path = Path(tmp) / "nullis_apex_geo_135m_int8.onnx"
            model_path.write_bytes(b"fake-onnx")
            cfg_path = Path(f"{model_path}.json")
            cfg_path.write_text(
                json.dumps(
                    {
                        "bos_id": 1,
                        "eos_id": 2,
                        "pad_id": 0,
                        "max_seq_len": 2048,
                        "n_layers": 2,
                        "n_kv_heads": 2,
                        "head_dim": 8,
                        "input_names": ["input_ids", "past_k", "past_v", "canon_a_cache"],
                        "output_names": ["logits", "present_k", "present_v", "present_canon_a"],
                        "cache_shapes": {"canon_a_cache": [2, 1, 16, 3]},
                    }
                ),
                encoding="utf-8",
            )

            engine = ApexOnnxEngine(
                model_path,
                config_path=cfg_path,
                session=fake_sess,
                tokenizer=tok,
            )
            provider = ApexOnnxProvider(model_path, engine=engine)

            chunks = list(
                provider.stream_chat(
                    model_path.name,
                    [{"role": "user", "content": "EPA nitrate"}],
                    temperature=0.0,
                )
            )
            token_text = "".join(c.text for c in chunks if c.kind == "token")
            done_chunks = [c for c in chunks if c.kind == "done"]

            self.assertEqual(token_text.strip(), "EPA MCL is 10 mg/L.")
            self.assertNotIn("User:", token_text)
            self.assertNotIn("leaked", token_text)
            self.assertEqual(len(done_chunks), 1)
            self.assertGreater(done_chunks[0].usage["completion_tokens"], 0)

            # Verify prefill started with past_len=0 and subsequent decode steps incremented past_len!
            self.assertEqual(fake_sess.calls[0]["past_k"][3], 0)
            prompt_len = fake_sess.calls[0]["input_ids"][1]
            self.assertGreater(prompt_len, 1)
            self.assertEqual(fake_sess.calls[1]["input_ids"], (1, 1))
            self.assertEqual(fake_sess.calls[1]["past_k"][3], prompt_len)
            self.assertEqual(fake_sess.calls[2]["past_k"][3], prompt_len + 1)

    def test_model_hub_validation_and_companion_onnx_download(self) -> None:
        self.assertEqual(validate_model_filename("nullis_apex_geo_135m_int8.onnx"), "nullis_apex_geo_135m_int8.onnx")
        self.assertEqual(validate_model_filename("Nullis-Geo-4B-Q4_K_M.gguf"), "Nullis-Geo-4B-Q4_K_M.gguf")
        self.assertEqual(extract_quant_label("nullis_apex_geo_135m_int8.onnx"), "INT8 ONNX")
        self.assertEqual(validate_repo_subpath("onnx/nullis_apex_geo_135m_int8.onnx"), "onnx/nullis_apex_geo_135m_int8.onnx")
        with self.assertRaises(ValueError):
            validate_model_filename("../evil.onnx")
        with self.assertRaises(ValueError):
            validate_repo_subpath("../secret.json")

        requested_urls: list[str] = []

        class _FakeStreamResp:
            def __init__(self, body: bytes) -> None:
                self.status_code = 200
                self.headers = {"content-length": str(len(body))}
                self._body = body

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def raise_for_status(self) -> None:
                return None

            def iter_bytes(self, chunk_size: int = 65536):
                yield self._body

        class _FakeHttpxClient:
            def __init__(self, *args, **kwargs) -> None:
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def stream(self, method: str, url: str, headers=None):
                requested_urls.append(url)
                if url.endswith(".onnx"):
                    return _FakeStreamResp(b"ONNX-WEIGHTS-BYTES")
                if url.endswith(".onnx.json"):
                    return _FakeStreamResp(b'{"max_seq_len": 2048, "tokenizer_filename": "tokenizer_geo_32k.json"}')
                return _FakeStreamResp(b'{"version": "1.0"}')

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            models_dir = Path(tmp)
            safe_model_path(models_dir, "nullis_apex_geo_135m_int8.onnx")
            safe_companion_path(models_dir, "tokenizer_geo_32k.json")

            mgr = HFDownloadManager()
            apex_entry = CURATED_HF_MODELS[0]
            with patch("rag_agent.model_hub.httpx.Client", _FakeHttpxClient):
                job = mgr.start_model_download(
                    models_dir,
                    repo_id=apex_entry["repo_id"],
                    filename=apex_entry["filename"],
                    model_id=apex_entry["id"],
                    repo_path=apex_entry["repo_path"],
                    companion_files=apex_entry["companion_files"],
                )
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    cur = mgr.get_job(job["job_id"])
                    if cur and cur["status"] in {"completed", "failed", "cancelled"}:
                        break
                    time.sleep(0.05)
                final_job = mgr.get_job(job["job_id"])

            self.assertIsNotNone(final_job)
            self.assertEqual(final_job["status"], "completed", final_job)
            self.assertTrue((models_dir / "nullis_apex_geo_135m_int8.onnx").is_file())
            self.assertTrue((models_dir / "nullis_apex_geo_135m_int8.onnx.json").is_file())
            self.assertTrue((models_dir / "tokenizer_geo_32k.json").is_file())

            installed = list_installed_models(models_dir)
            self.assertEqual(len(installed), 1)
            self.assertEqual(installed[0]["filename"], "nullis_apex_geo_135m_int8.onnx")
            self.assertEqual(installed[0]["engine"], "onnx")
            self.assertTrue(any(u.endswith("/onnx/nullis_apex_geo_135m_int8.onnx") for u in requested_urls))
            self.assertTrue(any(u.endswith("/onnx/nullis_apex_geo_135m_int8.onnx.json") for u in requested_urls))
            self.assertTrue(any(u.endswith("/tokenizer_geo_32k.json") for u in requested_urls))

    def test_hf_local_provider_and_api_run_onnx_without_llama_server(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            models_dir = root / "models"
            models_dir.mkdir(parents=True, exist_ok=True)
            onnx_file = models_dir / "nullis_apex_geo_135m_int8.onnx"
            onnx_file.write_bytes(b"fake-onnx")
            Path(f"{onnx_file}.json").write_text(
                json.dumps({"max_seq_len": 2048, "tokenizer_filename": "tokenizer_geo_32k.json"}),
                encoding="utf-8",
            )
            (models_dir / "tokenizer_geo_32k.json").write_text('{"version": "1.0"}', encoding="utf-8")

            # HFLocalProvider lists and queries ONNX models even when llama-server binary is absent!
            hf_prov = HFLocalProvider(
                models_dir,
                active_model=onnx_file.name,
                runtime_dir=root / "empty-runtime",
            )
            with patch("rag_agent.providers.hf_local.find_llama_server_binary", return_value=None):
                models = hf_prov.list_models(include_capabilities=True)
                self.assertEqual([m.name for m in models], [onnx_file.name])
                self.assertEqual(models[0].capabilities.context_length, 2048)
                self.assertFalse(models[0].capabilities.tools)

            # FastAPI /api/hf/activate and /api/geo/status and DELETE model
            cfg_file = root / "config.json"
            with patch.dict(
                os.environ,
                {
                    "RAG_DISABLE_WATCHER": "1",
                    "RAG_CONFIG_FILE": str(cfg_file),
                    "RAG_INDEX_DIR": str(root / "index"),
                    "RAG_LOGS_DIR": str(root / "logs"),
                    "RAG_HF_MODELS_DIR": str(models_dir),
                },
                clear=False,
            ), patch("rag_agent.server.app.find_llama_server_binary", return_value=None):
                rt = ServerRuntime(config_path=cfg_file)
                app = create_app(runtime=rt, enable_watcher=False)
                try:
                    with TestClient(app) as client:
                        geo = client.get("/api/geo/status").json()
                        self.assertTrue(geo["apex_135m"]["ready"])
                        self.assertTrue(geo["apex_135m"]["onnx_installed"])
                        self.assertEqual(geo["apex_135m"]["status"], "ready")

                        act = client.post(
                            "/api/hf/activate",
                            json={"filename": onnx_file.name, "start_server": True},
                        )
                        self.assertEqual(act.status_code, 200, act.text)
                        payload = act.json()
                        self.assertEqual(payload["engine"], "onnx")
                        self.assertTrue(payload["server_started"])
                        self.assertIsNone(payload["server_error"])

                        dl_del = client.delete(f"/api/hf/models/{onnx_file.name}")
                        self.assertEqual(dl_del.status_code, 200)
                        self.assertFalse(onnx_file.exists())
                        self.assertFalse(Path(f"{onnx_file}.json").exists())
                finally:
                    get_apex_onnx_manager().unload()
                    rt.close()


if __name__ == "__main__":
    unittest.main()
