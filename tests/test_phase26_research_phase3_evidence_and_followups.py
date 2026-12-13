"""Tests for Phase 3 of Deep Research: Evidence Locker Re-synthesis, Auto Charts, and Follow-Up Chips."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from rag_agent.agent import RagAgent  # noqa: E402
from rag_agent.config import RagConfig  # noqa: E402
from rag_agent.providers.base import ChatResponse, ModelCapabilities, StreamChunk  # noqa: E402
from rag_agent.research import (  # noqa: E402
    ResearchPlan,
    generate_research_followups,
    run_research_stream,
)
from rag_agent.server import ServerRuntime, create_app  # noqa: E402
from rag_agent.store import HybridStore  # noqa: E402
from test_phase1 import FakeReranker  # noqa: E402
from test_phase9 import FakeEmbedder  # noqa: E402


class _Phase26Provider:
    name = "fake-phase26"

    def __init__(self, reply: str = "## Summary\n\nResult.") -> None:
        self.reply = reply
        self.seen_streams: list[list[dict]] = []

    def get_capabilities(self, model: str) -> ModelCapabilities:
        return ModelCapabilities(tools=False, thinking=False, vision=False, context_length=8192)

    def chat(self, model: str, messages: list[dict], **kwargs) -> ChatResponse:
        return ChatResponse(content=self.reply, thinking="")

    def stream_chat(self, model: str, messages: list[dict], **kwargs):
        self.seen_streams.append([dict(m) for m in messages])
        yield StreamChunk(kind="token", text=self.reply)


class Phase26ResearchPhase3EvidenceAndFollowupsTests(unittest.TestCase):
    def test_followups_pruning_recompression_and_chart_prompt(self) -> None:
        plan = ResearchPlan.from_dict(
            {
                "topic": "Compare local LLMs",
                "uses_web": True,
                "uses_local_docs": True,
                "sub_questions": [{"id": "sq_1", "question": "Benchmarks", "source_type": "web"}],
            }
        )
        hybrid_fups = generate_research_followups("Compare local LLMs", plan, [], has_both_tracks=True)
        self.assertEqual(len(hybrid_fups), 3)
        self.assertEqual(hybrid_fups[0]["label"], "Audit file vs. web risks")
        self.assertTrue(all(f["reuse_evidence"] for f in hybrid_fups))

        web_fups = generate_research_followups("Compare local LLMs", plan, [], has_both_tracks=False)
        self.assertEqual(web_fups[0]["label"], "1-page executive brief")
        self.assertEqual(web_fups[1]["label"], "Compare options in a chart")

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            idx_dir = root / "index"
            idx_dir.mkdir(parents=True, exist_ok=True)
            store = HybridStore(idx_dir / "default.db")
            try:
                cfg = RagConfig(
                    config_file=root / "config.json",
                    index_dir=idx_dir,
                    logs_dir=root / "logs",
                    enable_web_search=True,
                )
                provider = _Phase26Provider()
                agent = RagAgent(cfg, store, FakeEmbedder(), FakeReranker(), provider)

                kept_hit = {
                    "title": "Trusted Benchmark",
                    "url": "https://trusted.example/bench",
                    "domain": "trusted.example",
                    "snippet": "Verified 120 tok/s.",
                }
                pruned_findings = [
                    {
                        "sub_id": "sq_1",
                        "question": "Benchmarks",
                        "source_type": "web",
                        "summary_text": "Old noisy summary referencing https://noisy.example/bad and OldBadNumber999",
                        "web_hits": [kept_hit],
                        "doc_hits": [],
                        "recompress": True,
                    }
                ]

                with patch("rag_agent.research.search_web") as mock_search:
                    events = list(
                        run_research_stream(
                            agent,
                            "Compare local LLMs",
                            plan,
                            prefilled_findings=pruned_findings,
                            custom_instruction="Generate a ```chart block comparing models.",
                            run_id="run_recomp_1",
                        )
                    )
                mock_search.assert_not_called()
                done_ev = [e for e in events if e["type"] == "done"][-1]
                res = done_ev["result"]
                self.assertEqual([w["url"] for w in res.web_sources], ["https://trusted.example/bench"])
                synth_sys = provider.seen_streams[0][0]["content"]
                synth_usr = provider.seen_streams[0][-1]["content"]
                self.assertIn("```chart", synth_sys)
                self.assertIn("Additional user focus for this synthesis: Generate a ```chart block comparing models.", synth_usr)
                self.assertIn("https://trusted.example/bench", synth_usr)
                self.assertNotIn("https://noisy.example/bad", synth_usr)
                self.assertNotIn("OldBadNumber999", synth_usr)
                self.assertEqual(len(done_ev["followups"]), 3)
            finally:
                store.close()

    def test_http_research_done_payload_and_ui_evidence_locker_markers(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            cfg_file = root / "config.json"
            idx_dir = root / "index"
            idx_dir.mkdir(parents=True, exist_ok=True)
            cfg_file.write_text("{}", encoding="utf-8")

            provider = _Phase26Provider()
            with patch.dict(
                os.environ,
                {
                    "RAG_DISABLE_WATCHER": "1",
                    "RAG_CONFIG_FILE": str(cfg_file),
                    "RAG_INDEX_DIR": str(idx_dir),
                    "RAG_LOGS_DIR": str(root / "logs"),
                },
                clear=False,
            ):
                rt = ServerRuntime(
                    config_path=cfg_file,
                    embedder_factory=lambda _c: FakeEmbedder(),
                    reranker_factory=lambda _c: FakeReranker(),
                    provider_factory=lambda _c: provider,
                )
                app = create_app(runtime=rt, enable_watcher=False)
                with TestClient(app) as client:
                    hits = [
                        {
                            "title": "Bench Source",
                            "url": "https://example.org/b1",
                            "domain": "example.org",
                            "snippet": "Speed 88 tok/s.",
                        }
                    ]
                    plan_dict = {
                        "topic": "Model comparison",
                        "depth": "standard",
                        "uses_web": True,
                        "uses_local_docs": False,
                        "sub_questions": [{"id": "sq_1", "question": "Compare speed", "source_type": "web"}],
                    }
                    with patch("rag_agent.research.search_web", return_value=hits):
                        r_stream = client.post(
                            "/api/research/stream",
                            json={
                                "question": "Compare speed",
                                "plan": plan_dict,
                                "web_search": True,
                                "custom_instruction": "Focus on latency",
                            },
                        )
                    self.assertEqual(r_stream.status_code, 200, r_stream.text)
                    done_data = {}
                    for line in r_stream.text.splitlines():
                        if line.startswith("data:") and '"followups"' in line:
                            done_data = json.loads(line[5:].strip())
                    self.assertTrue(done_data.get("findings"))
                    self.assertEqual(len(done_data.get("followups") or []), 3)
                    self.assertEqual((done_data.get("plan") or {}).get("topic"), "Model comparison")

        chat_js = (ROOT / "src" / "rag_agent" / "ui" / "views" / "chat.js").read_text(encoding="utf-8")
        css = (ROOT / "src" / "rag_agent" / "ui" / "app.css").read_text(encoding="utf-8")

        for marker in (
            'data-drawer-tab="evidence"',
            "evidence-panel",
            "evidence-count-badge",
            "renderEvidenceLocker",
            "btn-evidence-resynth",
            "renderResearchFollowups",
            "research-followup-chip",
            "btn-open-evidence",
            "custom_instruction",
        ):
            self.assertIn(marker, chat_js)

        for css_marker in (
            "grid-template-columns: repeat(3, 1fr);",
            ".evidence-panel",
            ".evidence-group",
            ".evidence-item",
            ".research-followups",
            ".research-followup-chip",
        ):
            self.assertIn(css_marker, css)
        for forbidden_blue in ("#38bdf8", "#0284c7", "#6366f1", "#4f46e5"):
            self.assertNotIn(forbidden_blue, css.lower())


if __name__ == "__main__":
    unittest.main()
