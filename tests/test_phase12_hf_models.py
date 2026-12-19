"""Phase 12 tests: Built-in Hugging Face GGUF Model Hub and managed llama-server provider."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from rag_agent.config import RagConfig  # noqa: E402
from rag_agent.model_hub import (  # noqa: E402
    HFDownloadManager,
    _safe_extract_runtime_zip,
    _select_llama_release_assets,
    build_catalog,
    extract_quant_label,
    safe_model_path,
    validate_gguf_filename,
    validate_repo_id,
)
from rag_agent.providers import HFLocalProvider, create_provider  # noqa: E402
from rag_agent.providers.base import ChatResponse, StreamChunk  # noqa: E402
from rag_agent.providers.hf_local import LlamaServerManager, find_llama_server_binary  # noqa: E402
from rag_agent.server import ServerRuntime, create_app  # noqa: E402
from test_phase9 import FakeEmbedder, FakeProvider, FakeReranker  # noqa: E402


class Phase12HuggingFaceModelsTests(unittest.TestCase):
    def test_validation_hardware_fit_and_zipslip_protection(self) -> None:
        self.assertEqual(validate_repo_id("Qwen/Qwen3-4B-GGUF"), "Qwen/Qwen3-4B-GGUF")
        for bad_repo in ("", "no-slash", "../evil/repo", "owner/repo with space"):
            with self.assertRaises(ValueError):
                validate_repo_id(bad_repo)

        self.assertEqual(validate_gguf_filename("model-q4.gguf"), "model-q4.gguf")
        for bad_file in ("", "../secret.gguf", "dir/model.gguf", "CON.gguf", "weights.bin"):
            with self.assertRaises(ValueError):
                validate_gguf_filename(bad_file)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models_dir = root / "models"
            models_dir.mkdir()
            (models_dir / "Qwen3-4B-Q4_K_M.gguf").write_bytes(b"gguf" * 1024)

            p = safe_model_path(models_dir, "Qwen3-4B-Q4_K_M.gguf")
            self.assertEqual(p.parent, models_dir.resolve())

            hw_8gb = {"ram": {"total_gb": 16.0}, "gpus": [{"name": "RTX 4060", "vram_total_gb": 8.0}]}
            cat = build_catalog(
                models_dir,
                hw_8gb,
                active_provider="huggingface",
                active_model="Qwen3-4B-Q4_K_M.gguf",
            )
            qwen4b = next(c for c in cat if c["id"] == "qwen3-4b")
            self.assertTrue(qwen4b["installed"])
            self.assertTrue(qwen4b["active"])
            self.assertEqual(qwen4b["fit"], "recommended")

            # ZipSlip extraction must block ../ traversal
            bad_zip = root / "bad.zip"
            with zipfile.ZipFile(bad_zip, "w") as zf:
                zf.writestr("../escape.dll", b"oops")
            with self.assertRaises(ValueError):
                _safe_extract_runtime_zip(bad_zip, root / "rt_bad")

            # Valid nested zip flattens cleanly into runtime_dir
            good_zip = root / "good.zip"
            exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
            with zipfile.ZipFile(good_zip, "w") as zf:
                zf.writestr(f"build/bin/{exe_name}", b"MZ")
                zf.writestr("build/bin/ggml.dll", b"dll")
            out_bin = _safe_extract_runtime_zip(good_zip, root / "rt_ok")
            self.assertTrue(out_bin.is_file())
            self.assertTrue((root / "rt_ok" / "ggml.dll").is_file())

    def test_download_manager_resumable_and_cancel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp) / "models"
            models_dir.mkdir(parents=True, exist_ok=True)
            part_file = models_dir / "tiny-q4.gguf.part"
            part_file.write_bytes(b"HELLO-")
            seen_headers: list[dict[str, str]] = []
            dl_mgr = HFDownloadManager()

            class _FakeStreamResp:
                def __init__(self, status_code: int, body: bytes, slow_event: threading.Event | None = None):
                    self.status_code = status_code
                    self._body = body
                    self._slow_event = slow_event
                    self.headers = {"content-length": str(len(body))}

                def raise_for_status(self) -> None:
                    return None

                def iter_bytes(self, chunk_size: int = 1024):
                    if self._slow_event is not None:
                        yield self._body[:2]
                        self._slow_event.wait(timeout=2.0)
                        yield self._body[2:]
                    else:
                        yield self._body

            class _FakeHttpxClient:
                def __init__(self, *args, slow_event=None, **kwargs):
                    self._slow_event = slow_event

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                @contextmanager
                def stream(self, method: str, url: str, headers: dict[str, str] | None = None):
                    hdrs = dict(headers or {})
                    seen_headers.append(hdrs)
                    if self._slow_event is not None:
                        yield _FakeStreamResp(200, b"ABCDEF", slow_event=self._slow_event)
                    elif hdrs.get("Range") == "bytes=6-":
                        yield _FakeStreamResp(206, b"WORLD!")
                    else:
                        yield _FakeStreamResp(200, b"FRESH")

            with patch("rag_agent.model_hub.httpx.Client", _FakeHttpxClient):
                job = dl_mgr.start_model_download(
                    models_dir,
                    repo_id="org/tiny-gguf",
                    filename="tiny-q4.gguf",
                    token="hf_secret_123",
                )
                deadline = time.monotonic() + 3.0
                final_job = job
                while time.monotonic() < deadline:
                    final_job = dl_mgr.get_job(job["job_id"]) or final_job
                    if final_job["status"] == "completed":
                        break
                    time.sleep(0.02)

            self.assertEqual(final_job["status"], "completed")
            self.assertEqual((models_dir / "tiny-q4.gguf").read_bytes(), b"HELLO-WORLD!")
            self.assertEqual(seen_headers[0]["Authorization"], "Bearer hf_secret_123")
            self.assertEqual(seen_headers[0]["Range"], "bytes=6-")

            # Verify cancellation removes partial download
            gate = threading.Event()
            with patch(
                "rag_agent.model_hub.httpx.Client",
                lambda *a, **kw: _FakeHttpxClient(*a, slow_event=gate, **kw),
            ):
                cjob = dl_mgr.start_model_download(
                    models_dir,
                    repo_id="org/cancel-gguf",
                    filename="cancel-q4.gguf",
                )
                time.sleep(0.05)
                self.assertTrue(dl_mgr.cancel_job(cjob["job_id"]))
                gate.set()
                deadline = time.monotonic() + 3.0
                c_state = cjob
                while time.monotonic() < deadline:
                    c_state = dl_mgr.get_job(cjob["job_id"]) or c_state
                    if c_state["status"] == "cancelled":
                        break
                    time.sleep(0.02)
            self.assertEqual(c_state["status"], "cancelled")
            self.assertFalse((models_dir / "cancel-q4.gguf.part").exists())

    def test_hf_local_provider_and_llama_server_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models_dir = root / "models"
            rt_dir = root / "runtime"
            models_dir.mkdir()
            rt_dir.mkdir()
            exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
            (rt_dir / exe_name).write_bytes(b"")
            model_a = models_dir / "qwen3-4b.gguf"
            model_b = models_dir / "phi-4-mini.gguf"
            model_a.write_bytes(b"ggufA")
            model_b.write_bytes(b"ggufB")

            spawned: list[list[str]] = []

            class _FakeProc:
                returncode = 0

                def poll(self):
                    return None

                def terminate(self):
                    self.returncode = 0

                def wait(self, timeout=None):
                    return 0

                def kill(self):
                    self.returncode = -9

            def _fake_popen(cmd, **kwargs):
                spawned.append(list(cmd))
                return _FakeProc()

            fake_health_resp = MagicMock(status_code=200)
            fake_httpx_inst = MagicMock()
            fake_httpx_inst.__enter__.return_value = fake_httpx_inst
            fake_httpx_inst.__exit__.return_value = False
            fake_httpx_inst.get.return_value = fake_health_resp

            mgr = LlamaServerManager()
            with (
                patch("rag_agent.providers.hf_local.subprocess.Popen", side_effect=_fake_popen),
                patch("rag_agent.providers.hf_local.httpx.Client", return_value=fake_httpx_inst),
            ):
                url1 = mgr.ensure_running(model_a, num_ctx=4096, n_gpu_layers=32, runtime_dir=rt_dir)
                url2 = mgr.ensure_running(model_a, num_ctx=4096, n_gpu_layers=32, runtime_dir=rt_dir)
                self.assertEqual(url1, url2)
                self.assertEqual(len(spawned), 1)
                self.assertIn("--jinja", spawned[0])
                self.assertIn("-ngl", spawned[0])

                url3 = mgr.ensure_running(model_b, num_ctx=4096, n_gpu_layers=32, runtime_dir=rt_dir)
                self.assertNotEqual(url3, url1)
                self.assertEqual(len(spawned), 2)
                self.assertTrue(mgr.status(rt_dir)["running"])
                mgr.stop()
                self.assertFalse(mgr.status(rt_dir)["running"])

            # Verify HFLocalProvider factory + chat/stream delegation
            prov = create_provider(
                RagConfig(
                    provider="huggingface",
                    llm_model="qwen3-4b.gguf",
                    hf_models_dir=str(models_dir),
                    num_ctx=4096,
                )
            )
            self.assertIsInstance(prov, HFLocalProvider)
            prov.runtime_dir = rt_dir
            models = prov.list_models(include_capabilities=True)
            self.assertEqual(len(models), 2)
            qwen_info = next(m for m in models if m.name == "qwen3-4b.gguf")
            self.assertTrue(qwen_info.capabilities.tools)
            self.assertTrue(qwen_info.capabilities.thinking)

            fake_oai = MagicMock()
            fake_oai.chat.return_value = ChatResponse(content="HF answer")
            fake_oai.stream_chat.return_value = iter([StreamChunk(kind="token", text="HF ")])
            with (
                patch.object(prov.server_manager, "ensure_running", return_value="http://127.0.0.1:9999/v1"),
                patch("rag_agent.providers.hf_local.OpenAICompatibleProvider", return_value=fake_oai),
            ):
                res = prov.chat("qwen3-4b.gguf", [{"role": "user", "content": "hi"}])
                self.assertEqual(res.content, "HF answer")
                chunks = list(prov.stream_chat("qwen3-4b.gguf", [{"role": "user", "content": "hi"}]))
                self.assertEqual(chunks[0].text, "HF ")

    def test_hf_endpoints_policy_and_ui_wiring(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models_dir = root / "hf_models"
            models_dir.mkdir()
            (models_dir / "qwen3-4b.gguf").write_bytes(b"gguf-bytes")
            (models_dir / "extra.gguf").write_bytes(b"gguf-extra")

            rt_dir = root / "hf_runtime"
            rt_dir.mkdir()
            exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
            (rt_dir / exe_name).write_bytes(b"")

            fake_mgr = MagicMock()
            fake_mgr.status.return_value = {
                "binary_found": True,
                "binary_path": str(rt_dir / exe_name),
                "running": False,
                "port": None,
                "loaded_model": None,
                "loaded_model_path": None,
            }
            fake_mgr.ensure_running.return_value = "http://127.0.0.1:19999/v1"

            fake_dl = MagicMock()
            fake_dl.list_jobs.return_value = []
            fake_dl.start_model_download.return_value = {
                "job_id": "hf_test123",
                "kind": "model",
                "status": "queued",
                "repo_id": "Qwen/Qwen3-4B-GGUF",
                "filename": "Qwen3-4B-Q4_K_M.gguf",
            }
            fake_dl.get_job.return_value = None
            fake_dl.cancel_job.return_value = True

            with (
                patch.dict(
                    os.environ,
                    {
                        "RAG_INDEX_DIR": str(root / "index"),
                        "RAG_LOGS_DIR": str(root / "logs"),
                        "RAG_CONFIG_FILE": str(root / "config.json"),
                        "RAG_HF_MODELS_DIR": str(models_dir),
                        "NULLIS_DISABLE_PRO_PLUGIN": "1",
                    },
                    clear=False,
                ),
                patch("rag_agent.server.app.resolve_hf_runtime_dir", return_value=rt_dir),
                patch("rag_agent.server.app.get_llama_server_manager", return_value=fake_mgr),
                patch("rag_agent.server.app.get_hf_download_manager", return_value=fake_dl),
            ):
                rt = ServerRuntime(
                    config_path=root / "config.json",
                    embedder_factory=FakeEmbedder,
                    reranker_factory=FakeReranker,
                    provider_factory=FakeProvider,
                )
                app = create_app(runtime=rt, enable_watcher=False)
                with TestClient(app) as client:
                    # Masking & settings validation
                    p_res = client.patch(
                        "/api/settings",
                        json={"hf_token": "hf_abc_secret", "hf_n_gpu_layers": 20},
                    )
                    self.assertEqual(p_res.status_code, 200)
                    self.assertEqual(p_res.json()["effective"]["hf_token"], "***set***")
                    self.assertEqual(p_res.json()["effective"]["hf_n_gpu_layers"], 20)

                    # Catalog & installed list
                    cat = client.get("/api/hf/catalog")
                    self.assertEqual(cat.status_code, 200)
                    self.assertEqual(len(cat.json()["installed_models"]), 2)

                    # Download validation & curated trigger
                    self.assertEqual(
                        client.post("/api/hf/download", json={}).status_code,
                        400,
                    )
                    dl_ok = client.post("/api/hf/download", json={"model_id": "qwen3-4b"})
                    self.assertEqual(dl_ok.status_code, 200)
                    self.assertEqual(dl_ok.json()["job_id"], "hf_test123")
                    self.assertEqual(client.get("/api/hf/jobs/missing").status_code, 404)
                    self.assertEqual(client.delete("/api/hf/jobs/hf_test123").status_code, 200)

                    # Activate downloaded model
                    act = client.post(
                        "/api/hf/activate",
                        json={"filename": "qwen3-4b.gguf", "start_server": True},
                    )
                    self.assertEqual(act.status_code, 200)
                    self.assertTrue(act.json()["server_started"])
                    self.assertEqual(rt.load_config().provider, "huggingface")
                    self.assertEqual(rt.load_config().llm_model, "qwen3-4b.gguf")

                    # Path traversal & delete model
                    self.assertEqual(
                        client.delete("/api/hf/models/..%2F..%2Fevil.gguf").status_code,
                        400,
                    )
                    self.assertEqual(
                        client.delete("/api/hf/models/does-not-exist.gguf").status_code,
                        404,
                    )
                    del_ok = client.delete("/api/hf/models/extra.gguf")
                    self.assertEqual(del_ok.status_code, 200)
                    self.assertFalse((models_dir / "extra.gguf").exists())

                    # IT Policy enforcement on /api/hf/activate
                    with patch(
                        "rag_agent.server.app.get_active_policy_overrides",
                        return_value={
                            "locked_settings": {},
                            "allowed_models": ["approved-only.gguf"],
                            "source": "policy.json",
                        },
                    ):
                        blocked = client.post(
                            "/api/hf/activate",
                            json={"filename": "qwen3-4b.gguf", "start_server": False},
                        )
                        self.assertEqual(blocked.status_code, 403)

        # UI wiring assertions
        ui_dir = ROOT / "src" / "rag_agent" / "ui"
        models_js = (ui_dir / "views" / "models.js").read_text(encoding="utf-8")
        self.assertIn("export function registerModelsView()", models_js)
        self.assertIn("/api/hf/catalog", models_js)
        self.assertIn("/api/hf/activate", models_js)
        self.assertIn("/api/hf/runtime/install", models_js)

        main_js = (ui_dir / "main.js").read_text(encoding="utf-8")
        self.assertIn("registerModelsView", main_js)
        self.assertIn("btn-banner-hf-fallback", main_js)

        chat_js = (ui_dir / "views" / "chat.js").read_text(encoding="utf-8")
        self.assertIn("btn-inline-hf", chat_js)

        settings_js = (ui_dir / "views" / "settings.js").read_text(encoding="utf-8")
        self.assertIn("btn-gen-hf-models", settings_js)
        self.assertIn('value="huggingface"', settings_js)
        self.assertIn('name="hf_token"', settings_js)

        self.assertIn("hf-search-form", models_js)
        self.assertIn("hf-quant-panel", models_js)
        self.assertIn("hf-runtime-backend", models_js)
        self.assertIn("hf-token-input", models_js)
        self.assertIn("hf-active-jobs", models_js)
        self.assertIn("/api/hf/search", models_js)
        self.assertIn("/api/hf/repo-files", models_js)
        self.assertIn("/api/hf/token", models_js)

    def test_phase2_search_quant_selector_gated_token_and_cuda_backend(self) -> None:
        self.assertEqual(extract_quant_label("Qwen3-4B-Q4_K_M.gguf"), "Q4_K_M")
        self.assertEqual(extract_quant_label("llama-3.2-3b-IQ4_XS.gguf"), "IQ4_XS")
        self.assertEqual(extract_quant_label("model-F16.gguf"), "F16")
        self.assertEqual(extract_quant_label("plain-weights.gguf"), "GGUF")

        sample_assets = [
            {"name": "llama-b5000-bin-win-cpu-x64.zip", "size": 100, "browser_download_url": "https://github.com/ggml-org/llama.cpp/releases/download/b5000/cpu.zip"},
            {"name": "llama-b5000-bin-win-vulkan-x64.zip", "size": 200, "browser_download_url": "https://github.com/ggml-org/llama.cpp/releases/download/b5000/vulkan.zip"},
            {"name": "llama-b5000-bin-win-cuda-12.4-x64.zip", "size": 300, "browser_download_url": "https://github.com/ggml-org/llama.cpp/releases/download/b5000/cuda.zip"},
            {"name": "cudart-llama-bin-win-cuda-12.4-x64.zip", "size": 50, "browser_download_url": "https://github.com/ggml-org/llama.cpp/releases/download/b5000/cudart.zip"},
        ]
        with patch("rag_agent.model_hub.os.name", "nt"):
            be_cuda, picked_cuda = _select_llama_release_assets(
                sample_assets,
                backend="auto",
                has_nvidia_gpu=True,
            )
            self.assertEqual(be_cuda, "cuda")
            self.assertEqual(
                [a["name"] for a in picked_cuda],
                ["llama-b5000-bin-win-cuda-12.4-x64.zip", "cudart-llama-bin-win-cuda-12.4-x64.zip"],
            )
            be_vulkan, picked_vulkan = _select_llama_release_assets(
                sample_assets,
                backend="vulkan",
                has_nvidia_gpu=True,
            )
            self.assertEqual(be_vulkan, "vulkan")
            self.assertEqual([a["name"] for a in picked_vulkan], ["llama-b5000-bin-win-vulkan-x64.zip"])

            be_cpu, picked_cpu = _select_llama_release_assets(
                sample_assets,
                backend="auto",
                has_nvidia_gpu=False,
            )
            self.assertEqual(be_cpu, "cpu")
            self.assertEqual([a["name"] for a in picked_cpu], ["llama-b5000-bin-win-cpu-x64.zip"])

        # Runtime installer downloads + extracts both CUDA main zip and companion cudart DLL zip
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rt_dir = root / "rt_cuda"
            dl_mgr = HFDownloadManager()

            exe_name = "llama-server.exe"
            main_zip_bytes = root / "main.zip"
            cudart_zip_bytes = root / "cudart.zip"
            with zipfile.ZipFile(main_zip_bytes, "w") as zf:
                zf.writestr(f"bin/{exe_name}", b"EXE")
            with zipfile.ZipFile(cudart_zip_bytes, "w") as zf:
                zf.writestr("cudart64_12.dll", b"CUDART")

            class _FakeResp:
                def __init__(self, *, json_data=None, raw_bytes=b"", status_code=200):
                    self._json = json_data
                    self._raw = raw_bytes
                    self.status_code = status_code
                    self.headers = {"content-length": str(len(raw_bytes))}

                def raise_for_status(self):
                    if self.status_code >= 400:
                        raise httpx.HTTPStatusError("err", request=MagicMock(), response=self)

                def json(self):
                    return self._json

                def iter_bytes(self, chunk_size=1024):
                    if self._raw:
                        yield self._raw

            class _FakeRtClient:
                def __init__(self, *args, **kwargs):
                    pass

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def get(self, url, headers=None):
                    return _FakeResp(json_data={"tag_name": "b5000", "assets": sample_assets})

                @contextmanager
                def stream(self, method, url, headers=None):
                    if url.endswith("/cudart.zip"):
                        yield _FakeResp(raw_bytes=cudart_zip_bytes.read_bytes())
                    else:
                        yield _FakeResp(raw_bytes=main_zip_bytes.read_bytes())

            with (
                patch("rag_agent.model_hub.os.name", "nt"),
                patch("rag_agent.model_hub.httpx.Client", _FakeRtClient),
            ):
                job = dl_mgr.start_runtime_install(rt_dir, has_gpu=True, backend="cuda", force=True)
                deadline = time.monotonic() + 3.0
                st = job
                while time.monotonic() < deadline:
                    st = dl_mgr.get_job(job["job_id"]) or st
                    if st["status"] in {"completed", "failed"}:
                        break
                    time.sleep(0.02)

            self.assertEqual(st["status"], "completed")
            self.assertEqual(st["backend"], "cuda")
            self.assertTrue((rt_dir / exe_name).is_file())
            self.assertTrue((rt_dir / "cudart64_12.dll").is_file())
            rt_status = LlamaServerManager().status(rt_dir)
            self.assertEqual(rt_status["backend"], "cuda")
            self.assertEqual(rt_status["release_tag"], "b5000")

            # Gated repo 401 raises clear HF token + license URL message
            gated_dl = HFDownloadManager()
            models_dir = root / "models_gated"
            models_dir.mkdir()

            class _GatedResp:
                status_code = 403
                headers = {}

                def raise_for_status(self):
                    pass

            class _GatedClient:
                def __init__(self, *args, **kwargs):
                    pass

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                @contextmanager
                def stream(self, method, url, headers=None):
                    yield _GatedResp()

            with patch("rag_agent.model_hub.httpx.Client", _GatedClient):
                gjob = gated_dl.start_model_download(
                    models_dir,
                    repo_id="meta-llama/Llama-3.2-3B-GGUF",
                    filename="model-q4.gguf",
                )
                deadline = time.monotonic() + 3.0
                gst = gjob
                while time.monotonic() < deadline:
                    gst = gated_dl.get_job(gjob["job_id"]) or gst
                    if gst["status"] == "failed":
                        break
                    time.sleep(0.02)
            self.assertEqual(gst["status"], "failed")
            self.assertIn("gated", gst["error"].lower())
            self.assertIn("https://huggingface.co/meta-llama/Llama-3.2-3B-GGUF", gst["error"])

        # API endpoints: search, repo-files, token, runtime backend switching
        with tempfile.TemporaryDirectory() as tmp2:
            root2 = Path(tmp2)
            models_dir2 = root2 / "models"
            models_dir2.mkdir()
            (models_dir2 / "Qwen3-4B-Q4_K_M.gguf").write_bytes(b"q4")
            rt_dir2 = root2 / "rt2"
            rt_dir2.mkdir()
            (rt_dir2 / ("llama-server.exe" if os.name == "nt" else "llama-server")).write_bytes(b"")

            fake_mgr = MagicMock()
            fake_mgr.status.return_value = {
                "binary_found": True,
                "binary_path": str(rt_dir2 / "llama-server"),
                "backend": "cuda",
                "release_tag": "b5000",
                "running": True,
                "port": 18080,
                "loaded_model": "Qwen3-4B-Q4_K_M.gguf",
                "loaded_model_path": str(models_dir2 / "Qwen3-4B-Q4_K_M.gguf"),
            }
            fake_dl = MagicMock()
            fake_dl.list_jobs.return_value = []
            fake_dl.start_runtime_install.return_value = {
                "job_id": "rt_cuda_1",
                "kind": "runtime",
                "status": "queued",
                "backend": "cuda",
            }

            fake_search = [
                {
                    "repo_id": "Qwen/Qwen3-4B-GGUF",
                    "author": "Qwen",
                    "downloads": 50000,
                    "likes": 900,
                    "gated": False,
                    "gated_mode": None,
                    "last_modified": None,
                    "tags": ["gguf"],
                }
            ]
            fake_repo_files = {
                "repo_id": "Qwen/Qwen3-4B-GGUF",
                "gated": False,
                "gated_mode": None,
                "downloads": 50000,
                "likes": 900,
                "files": [
                    {
                        "filename": "Qwen3-4B-Q4_K_M.gguf",
                        "quant": "Q4_K_M",
                        "size_bytes": 2500000000,
                        "size_gb": 2.33,
                        "installed": True,
                        "active": False,
                        "is_split": False,
                        "fit": "recommended",
                        "fit_label": "Recommended",
                    },
                    {
                        "filename": "Qwen3-4B-Q8_0.gguf",
                        "quant": "Q8_0",
                        "size_bytes": 4500000000,
                        "size_gb": 4.19,
                        "installed": False,
                        "active": False,
                        "is_split": False,
                        "fit": "fits",
                        "fit_label": "Fits GPU",
                    },
                ],
            }

            with (
                patch.dict(
                    os.environ,
                    {
                        "RAG_INDEX_DIR": str(root2 / "index"),
                        "RAG_LOGS_DIR": str(root2 / "logs"),
                        "RAG_CONFIG_FILE": str(root2 / "config.json"),
                        "RAG_HF_MODELS_DIR": str(models_dir2),
                        "NULLIS_DISABLE_PRO_PLUGIN": "1",
                    },
                    clear=False,
                ),
                patch("rag_agent.server.app.resolve_hf_runtime_dir", return_value=rt_dir2),
                patch("rag_agent.server.app.get_llama_server_manager", return_value=fake_mgr),
                patch("rag_agent.server.app.get_hf_download_manager", return_value=fake_dl),
                patch("rag_agent.server.app.search_hf_gguf_models", return_value=fake_search),
                patch("rag_agent.server.app.list_repo_gguf_files", return_value=fake_repo_files),
                patch(
                    "rag_agent.server.app.verify_hf_token",
                    return_value={"ok": True, "username": "alice", "fullname": "Alice", "error": None},
                ),
            ):
                rt2 = ServerRuntime(
                    config_path=root2 / "config.json",
                    embedder_factory=FakeEmbedder,
                    reranker_factory=FakeReranker,
                    provider_factory=FakeProvider,
                )
                app2 = create_app(runtime=rt2, enable_watcher=False)
                with TestClient(app2) as client:
                    sr = client.get("/api/hf/search?q=qwen3")
                    self.assertEqual(sr.status_code, 200)
                    self.assertEqual(sr.json()["results"][0]["repo_id"], "Qwen/Qwen3-4B-GGUF")

                    rf = client.get("/api/hf/repo-files?repo_id=Qwen/Qwen3-4B-GGUF")
                    self.assertEqual(rf.status_code, 200)
                    self.assertEqual(rf.json()["files"][0]["quant"], "Q4_K_M")

                    tk = client.post("/api/hf/token", json={"token": "hf_valid_tok", "verify": True})
                    self.assertEqual(tk.status_code, 200)
                    self.assertTrue(tk.json()["has_hf_token"])
                    self.assertEqual(tk.json()["username"], "alice")

                    cat2 = client.get("/api/hf/catalog")
                    self.assertTrue(cat2.json()["has_hf_token"])
                    self.assertIn(cat2.json()["recommended_backend"], {"cuda", "cpu", "metal"})

                    del_tk = client.delete("/api/hf/token")
                    self.assertEqual(del_tk.status_code, 200)
                    self.assertFalse(client.get("/api/hf/catalog").json()["has_hf_token"])

                    bad_be = client.post("/api/hf/runtime/install", json={"backend": "tpu", "force": False})
                    self.assertEqual(bad_be.status_code, 400)

                    sw_rt = client.post("/api/hf/runtime/install", json={"backend": "cuda", "force": True})
                    self.assertEqual(sw_rt.status_code, 200)
                    self.assertFalse(sw_rt.json()["already_installed"])
                    fake_mgr.stop.assert_called()

    def test_msix_packaged_bundled_runtime_and_store_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            app_root = root / "msix_app"
            bundled_dir = app_root / "runtime" / "llama-server"
            bundled_dir.mkdir(parents=True)
            exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
            (bundled_dir / exe_name).write_bytes(b"MZ")
            (bundled_dir / "runtime_meta.json").write_text(
                json.dumps({"backend": "vulkan", "release_tag": "b5100", "bundled": True}),
                encoding="utf-8",
            )
            fake_dl = MagicMock()
            fake_dl.list_jobs.return_value = []
            fake_dl.start_model_download.return_value = {
                "job_id": "hf_gguf_store",
                "kind": "model",
                "status": "queued",
            }

            with (
                patch.dict(
                    os.environ,
                    {
                        "NULLIS_PACKAGED": "1",
                        "RAG_INDEX_DIR": str(root / "index"),
                        "RAG_LOGS_DIR": str(root / "logs"),
                        "RAG_CONFIG_FILE": str(root / "config.json"),
                        "RAG_HF_MODELS_DIR": str(root / "models"),
                        "NULLIS_DISABLE_PRO_PLUGIN": "1",
                    },
                    clear=False,
                ),
                patch("rag_agent.config.sys.executable", str(app_root / "Nullis.exe")),
                patch("rag_agent.server.app.get_hf_download_manager", return_value=fake_dl),
            ):
                found = find_llama_server_binary(runtime_dir=root / "unused_rt")
                self.assertEqual(found.resolve(), (bundled_dir / exe_name).resolve())
                st = LlamaServerManager().status(runtime_dir=root / "unused_rt")
                self.assertTrue(st["binary_found"])
                self.assertTrue(st["bundled"])
                self.assertEqual(st["backend"], "vulkan")
                self.assertEqual(st["release_tag"], "b5100")
                self.assertFalse(st["runtime_download_allowed"])

                rt = ServerRuntime(
                    config_path=root / "config.json",
                    embedder_factory=FakeEmbedder,
                    reranker_factory=FakeReranker,
                    provider_factory=FakeProvider,
                )
                app = create_app(runtime=rt, enable_watcher=False)
                with TestClient(app) as client:
                    # Packaged Microsoft Store mode blocks downloading executable binaries
                    blocked_rt = client.post(
                        "/api/hf/runtime/install",
                        json={"backend": "vulkan", "force": False},
                    )
                    self.assertEqual(blocked_rt.status_code, 403)
                    self.assertIn("10.2.3", blocked_rt.json()["detail"])

                    # Downloading .gguf data weights inside the app remains enabled
                    ok_gguf = client.post("/api/hf/download", json={"model_id": "qwen2.5-1.5b"})
                    self.assertEqual(ok_gguf.status_code, 200)
                    self.assertEqual(ok_gguf.json()["job_id"], "hf_gguf_store")

        models_js = (ROOT / "src" / "rag_agent" / "ui" / "views" / "models.js").read_text(encoding="utf-8")
        self.assertIn("runtime_download_allowed", models_js)
        self.assertIn("rt.bundled", models_js)
        msix_ps1 = (ROOT / "scripts" / "build_msix.ps1").read_text(encoding="utf-8")
        self.assertIn("FetchVulkanLlamaServer", msix_ps1)
        self.assertIn(r"runtime\llama-server", msix_ps1)

    def test_batch_b_hf_server_and_download_fixes(self) -> None:
        from rag_agent.providers.base import ToolUnsupportedError
        from rag_agent.providers.ollama_provider import OllamaProvider

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rt_dir = root / "rt"
            rt_dir.mkdir()
            exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
            (rt_dir / exe_name).write_bytes(b"")
            models_dir = root / "models"
            models_dir.mkdir()
            gguf = models_dir / "Qwen3-4B-Q4_K_M.gguf"
            gguf.write_bytes(b"GGUF")

            # 1) LlamaServerManager restarts on num_ctx / n_gpu_layers changes
            mgr = LlamaServerManager()
            procs: list[MagicMock] = []

            def _fake_popen(*args, **kwargs):
                p = MagicMock()
                p.poll.return_value = None
                procs.append(p)
                return p

            class _HealthResp:
                status_code = 200

            class _HealthClient:
                def __init__(self, *args, **kwargs):
                    pass

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def get(self, url):
                    return _HealthResp()

            with (
                patch("rag_agent.providers.hf_local.find_llama_server_binary", return_value=rt_dir / exe_name),
                patch("rag_agent.providers.hf_local.subprocess.Popen", side_effect=_fake_popen),
                patch("rag_agent.providers.hf_local.httpx.Client", _HealthClient),
            ):
                url1 = mgr.ensure_running(gguf, num_ctx=4096, n_gpu_layers=-1)
                self.assertTrue(url1.startswith("http://127.0.0.1:") and url1.endswith("/v1"))
                self.assertEqual(len(procs), 1)

                # Same params -> reuses process
                mgr.ensure_running(gguf, num_ctx=4096, n_gpu_layers=-1)
                self.assertEqual(len(procs), 1)

                # Different num_ctx -> restarts
                mgr.ensure_running(gguf, num_ctx=8192, n_gpu_layers=-1)
                self.assertEqual(len(procs), 2)

                # Different n_gpu_layers -> restarts
                mgr.ensure_running(gguf, num_ctx=8192, n_gpu_layers=16)
                self.assertEqual(len(procs), 3)
            mgr.stop()

            # 2) HFLocalProvider explicit missing .gguf error
            empty_dir = root / "empty_models"
            empty_dir.mkdir()
            bad_provider = HFLocalProvider(models_dir=empty_dir, runtime_dir=rt_dir, active_model="missing.gguf")
            with self.assertRaises(RuntimeError):
                bad_provider.chat("missing.gguf", [{"role": "user", "content": "hi"}])

            # 3) HFLocalProvider chat_template_kwargs + ToolUnsupportedError caching
            captured_payloads: list[dict] = []

            class _Resp:
                def __init__(self, code: int, data: dict):
                    self.status_code = code
                    self._data = data
                    self.text = json.dumps(data)

                def json(self):
                    return self._data

                def raise_for_status(self):
                    if self.status_code >= 400:
                        req = httpx.Request("POST", "http://127.0.0.1:18080/v1/chat/completions")
                        resp = httpx.Response(self.status_code, request=req, json=self._data)
                        raise httpx.HTTPStatusError("err", request=req, response=resp)

            class _FakeClient:
                def __init__(self, *args, **kwargs):
                    pass

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def post(self, url, json=None, headers=None):
                    captured_payloads.append(dict(json or {}))
                    if "tools" in (json or {}):
                        return _Resp(500, {"error": {"message": "tools not supported by jinja template"}})
                    return _Resp(200, {"choices": [{"message": {"content": "ok"}}]})

            hf_prov = HFLocalProvider(models_dir=models_dir, runtime_dir=rt_dir, active_model=gguf.name)
            with (
                patch.object(hf_prov.server_manager, "ensure_running", return_value="http://127.0.0.1:18080/v1"),
                patch("rag_agent.providers.openai_compat.httpx.Client", _FakeClient),
            ):
                self.assertTrue(hf_prov.get_capabilities(gguf.name).tools)
                with self.assertRaises(ToolUnsupportedError):
                    hf_prov.chat(
                        gguf.name,
                        [{"role": "user", "content": "hello"}],
                        tools=[{"type": "function", "function": {"name": "search_documents"}}],
                        think=False,
                    )
                self.assertEqual(len(captured_payloads), 1)
                self.assertIn("tools", captured_payloads[0])
                self.assertEqual(
                    captured_payloads[0].get("chat_template_kwargs"),
                    {"enable_thinking": False},
                )
                self.assertFalse(hf_prov.get_capabilities(gguf.name).tools)

                r2 = hf_prov.chat(
                    gguf.name,
                    [{"role": "user", "content": "next"}],
                    tools=None,
                    think=True,
                )
                self.assertEqual(r2.content, "ok")
                self.assertEqual(len(captured_payloads), 2)
                self.assertNotIn("tools", captured_payloads[1])
                self.assertEqual(
                    captured_payloads[1].get("chat_template_kwargs"),
                    {"enable_thinking": True},
                )

            # 4) HFDownloadManager duplicate download deduplication + HTTP 416 recovery
            dedup_mgr = HFDownloadManager()
            gate = threading.Event()
            with patch.object(dedup_mgr, "_run_model_download", side_effect=lambda *a, **kw: gate.wait(2.0)):
                j1 = dedup_mgr.start_model_download(
                    models_dir,
                    repo_id="Qwen/Qwen3-4B-GGUF",
                    filename="Qwen3-4B-Q4_K_M.gguf",
                )
                j2 = dedup_mgr.start_model_download(
                    models_dir,
                    repo_id="Qwen/Qwen3-4B-GGUF",
                    filename="Qwen3-4B-Q4_K_M.gguf",
                )
                gate.set()
            self.assertEqual(j1["job_id"], j2["job_id"])

            # 4a) HTTP 416 where local .part matches remote total -> completes directly
            dl_complete = HFDownloadManager()
            part_complete = models_dir / "complete-model.gguf.part"
            part_complete.write_bytes(b"12345")

            class _Resp416Same:
                status_code = 416
                headers = httpx.Headers({"Content-Range": "bytes */5"})

                def iter_bytes(self, chunk_size=0):
                    return iter(())

            class _Client416Same:
                def __init__(self, *args, **kwargs):
                    pass

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                @contextmanager
                def stream(self, method, url, headers=None):
                    yield _Resp416Same()

            with patch("rag_agent.model_hub.httpx.Client", _Client416Same):
                jc = dl_complete.start_model_download(
                    models_dir,
                    repo_id="Qwen/Qwen3-4B-GGUF",
                    filename="complete-model.gguf",
                )
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    jc = dl_complete.get_job(jc["job_id"]) or jc
                    if jc["status"] in {"completed", "failed"}:
                        break
                    time.sleep(0.02)
            self.assertEqual(jc["status"], "completed")
            self.assertEqual((models_dir / "complete-model.gguf").read_bytes(), b"12345")

            # 4b) HTTP 416 where local .part size mismatches remote total -> unlinks & restarts cleanly
            dl_stale = HFDownloadManager()
            part_stale = models_dir / "stale-model.gguf.part"
            part_stale.write_bytes(b"stale-extra-bytes")
            attempts = {"count": 0}

            class _Resp416Stale:
                status_code = 416
                headers = httpx.Headers({"Content-Range": "bytes */4"})

                def iter_bytes(self, chunk_size=0):
                    return iter(())

            class _Resp200Fresh:
                status_code = 200
                headers = httpx.Headers({"Content-Length": "4"})

                def raise_for_status(self):
                    return None

                def iter_bytes(self, chunk_size=0):
                    yield b"good"

            class _Client416Stale:
                def __init__(self, *args, **kwargs):
                    pass

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                @contextmanager
                def stream(self, method, url, headers=None):
                    attempts["count"] += 1
                    if attempts["count"] == 1:
                        yield _Resp416Stale()
                    else:
                        yield _Resp200Fresh()

            with patch("rag_agent.model_hub.httpx.Client", _Client416Stale):
                js = dl_stale.start_model_download(
                    models_dir,
                    repo_id="Qwen/Qwen3-4B-GGUF",
                    filename="stale-model.gguf",
                )
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    js = dl_stale.get_job(js["job_id"]) or js
                    if js["status"] in {"completed", "failed"}:
                        break
                    time.sleep(0.02)
            self.assertEqual(js["status"], "completed")
            self.assertEqual(attempts["count"], 2)
            self.assertEqual((models_dir / "stale-model.gguf").read_bytes(), b"good")

            # 5) /api/onboarding checks Ollama embedder availability even when active provider is huggingface
            cfg_file = root / "ob_cfg.json"
            cfg_file.write_text(
                json.dumps(
                    {
                        "provider": "huggingface",
                        "llm_model": gguf.name,
                        "embed_provider": "ollama",
                        "embed_model": "nomic-embed-text",
                        "hf_models_dir": str(models_dir),
                    }
                ),
                encoding="utf-8",
            )
            rt = ServerRuntime(
                config_path=cfg_file,
                embedder_factory=FakeEmbedder,
                reranker_factory=FakeReranker,
                provider_factory=FakeProvider,
            )
            app = create_app(runtime=rt, enable_watcher=False)
            with (
                patch.dict(os.environ, {"NULLIS_DISABLE_PRO_PLUGIN": "1"}, clear=False),
                patch.object(OllamaProvider, "list_models", side_effect=ConnectionError("offline")),
                TestClient(app) as client,
            ):
                ob = client.get("/api/onboarding")
                self.assertEqual(ob.status_code, 200)
                ob_json = ob.json()
                self.assertFalse(ob_json["has_embed_model"])


if __name__ == "__main__":
    unittest.main()
