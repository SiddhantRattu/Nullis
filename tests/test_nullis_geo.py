"""Tests for Instant Nullis Geo Mode: SQLite FTS5 reference DB, tier routing, QA/QC validator, API, and citations."""

from __future__ import annotations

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

from rag_agent.agent import (  # noqa: E402
    RagAgent,
    _select_geo_provider,
    matches_geo_intent,
)
from rag_agent.config import RagConfig  # noqa: E402
from rag_agent.geo_reference import (  # noqa: E402
    GeoReferenceStore,
    create_reference_db,
    format_lookup_block,
    validate_geo_output,
)
from rag_agent.ingestion import ChunkRecord, DocumentMeta  # noqa: E402
from rag_agent.model_hub import CURATED_HF_MODELS, load_models_catalog_payload  # noqa: E402
from rag_agent.providers.base import ChatResponse, ModelCapabilities, StreamChunk  # noqa: E402
from rag_agent.server import ServerRuntime, create_app  # noqa: E402
from rag_agent.settings import load_user_settings, update_user_settings  # noqa: E402
from rag_agent.store import HybridStore  # noqa: E402
from test_phase1 import FakeEmbedder, FakeReranker  # noqa: E402


_SAMPLE_ENTRIES: list[dict[str, str]] = [
    {
        "domain": "EPSG",
        "code": "EPSG:32643",
        "title": "WGS 84 / UTM zone 43N",
        "summary": "Projected CRS covering 72E to 78E Northern Hemisphere.",
        "details": "Unit: metre. Datum: WGS 84.",
    },
    {
        "domain": "CF-1.8",
        "code": "sea_surface_temperature",
        "title": "Sea Surface Temperature",
        "summary": "Temperature of sea water near the surface (canonical SI unit: K).",
        "details": "Alias units: degree_C.",
    },
    {
        "domain": "STAC",
        "code": "STAC_Item",
        "title": "STAC Item v1.0.0",
        "summary": "Required fields: type, stac_version, id, geometry, bbox, properties, links, assets.",
        "details": "properties.datetime is required unless start_datetime and end_datetime are set.",
    },
    {
        "domain": "WHO",
        "code": "WHO_NITRATE",
        "title": "WHO Nitrate Drinking Water Guideline",
        "summary": "WHO guideline value for nitrate (as NO3-) in drinking water is 50 mg/L (EPA MCL: 10 mg/L as N).",
        "details": "Short-term exposure protection against methemoglobinemia.",
    },
    {
        "domain": "DwC",
        "code": "dwc:eventDate",
        "title": "Darwin Core eventDate",
        "summary": "ISO-8601 date-time or interval during which an Occurrence Event occurred.",
        "details": "Example: 2026-06-14T10:30:00Z.",
    },
    {
        "domain": "EPSG",
        "code": "EPSG:4326",
        "title": "WGS 84 Geographic 2D",
        "summary": "Geographic latitude/longitude coordinate reference system in degrees.",
        "details": "Axis order: lat, lon.",
    },
]


class _CapturingGeoProvider:
    name = "fake-geo"

    def __init__(self, reply: str = "EPSG:32643 uses WGS 84 UTM zone 43N [watershed.pdf, p.1].") -> None:
        self.reply = reply
        self.calls: list[dict] = []

    def get_capabilities(self, model: str) -> ModelCapabilities:
        return ModelCapabilities(tools=False, thinking=False, vision=False, context_length=8192)

    def chat(self, model: str, messages: list[dict], **kwargs) -> ChatResponse:
        self.calls.append({"model": model, "messages": list(messages), "kwargs": dict(kwargs)})
        return ChatResponse(content=self.reply, thinking="")

    def stream_chat(self, model: str, messages: list[dict], **kwargs):
        self.calls.append({"model": model, "messages": list(messages), "kwargs": dict(kwargs)})
        yield StreamChunk(kind="token", text=self.reply)


class NullisGeoModeTests(unittest.TestCase):
    def test_exact_and_fts5_lookup_under_10ms_and_compact_formatting(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            db_path = create_reference_db(Path(tmp) / "geo" / "reference_db.sqlite", _SAMPLE_ENTRIES)
            store = GeoReferenceStore(db_path)
            try:
                self.assertTrue(store.is_ready())
                self.assertEqual(store.row_count(), len(_SAMPLE_ENTRIES))

                cases = [
                    ("Reproject raster to EPSG:32643", "EPSG:32643", "exact"),
                    ("What units does sea_surface_temperature use?", "sea_surface_temperature", "exact"),
                    ("STAC_Item required", "STAC_Item", "exact"),
                    ("WHO nitrate drinking water limit", "WHO_NITRATE", "fts5"),
                ]
                for query, expected_code, expected_type in cases:
                    res = store.lookup_with_timing(query, limit=3)
                    self.assertLess(res["latency_ms"], 10.0, f"Lookup too slow for {query}: {res}")
                    self.assertTrue(res["hits"], f"No hits returned for {query}")
                    self.assertEqual(res["hits"][0]["code"], expected_code)
                    self.assertEqual(res["hits"][0]["match_type"], expected_type)

                block = format_lookup_block(store.lookup("WHO nitrate EPA MCL", limit=3), max_chars=900)
                self.assertTrue(block.startswith("Nullis Reference Lookup:"))
                self.assertIn("WHO_NITRATE", block)
                self.assertLessEqual(len(block), 900)

                long_trunc = format_lookup_block(
                    [{"domain": "WHO", "code": "WHO_LONG", "title": "Long Entry", "summary": "x" * 200}],
                    max_chars=90,
                )
                self.assertTrue(long_trunc.endswith("..."))
                self.assertNotIn("\n\n", long_trunc)
            finally:
                store.close()

    def test_smart_geo_router_tiers_and_graceful_fallback(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            models_dir = Path(tmp) / "models"
            models_dir.mkdir(parents=True, exist_ok=True)
            cfg = RagConfig(
                config_file=Path(tmp) / "config.json",
                index_dir=Path(tmp) / "index",
                logs_dir=Path(tmp) / "logs",
                hf_models_dir=str(models_dir),
                enable_nullis_geo=True,
                geo_engine_mode="auto",
                think=False,
            )

            # Single-turn CRS lookup routes to Tier-1 Apex-135M
            r_fast = _select_geo_provider(
                cfg,
                "What is EPSG:32643?",
                history=[],
                has_multi_doc_ctx=False,
                apex_available=True,
                geo_4b_available=True,
            )
            self.assertEqual(r_fast["tier"], "apex_135m")
            self.assertFalse(r_fast["fallback"])

            # Multi-PDF RAG + think=True routes to Tier-2 Nullis-Geo-4B when installed
            r_pro = _select_geo_provider(
                cfg,
                "Synthesize nitrate trends across 3 watershed PDFs",
                history=[],
                has_multi_doc_ctx=True,
                think=True,
                apex_available=True,
                geo_4b_available=True,
            )
            self.assertEqual(r_pro["tier"], "geo_4b")
            self.assertFalse(r_pro["fallback"])

            # Graceful fallback to Apex-135M when Geo-4B GGUF is absent
            r_fallback = _select_geo_provider(
                cfg,
                "Synthesize nitrate trends across 3 watershed PDFs",
                history=[{"role": "user", "content": "hi"}] * 10,
                has_multi_doc_ctx=True,
                think=True,
                apex_available=True,
                geo_4b_available=False,
            )
            self.assertEqual(r_fallback["tier"], "apex_135m")
            self.assertTrue(r_fallback["fallback"])

            # Explicit mode overrides
            cfg.geo_engine_mode = "apex_instant"
            r_forced_1 = _select_geo_provider(
                cfg, "Multi doc", has_multi_doc_ctx=True, think=True, apex_available=True, geo_4b_available=True
            )
            self.assertEqual(r_forced_1["tier"], "apex_135m")

            cfg.geo_engine_mode = "geo_4b_pro"
            r_forced_4b_missing = _select_geo_provider(
                cfg, "Short check", apex_available=True, geo_4b_available=False
            )
            self.assertEqual(r_forced_4b_missing["tier"], "apex_135m")
            self.assertTrue(r_forced_4b_missing["fallback"])

    def test_deterministic_geo_qaqc_validator(self) -> None:
        bad_text = (
            "Station coords: lat = 95.4, lon = -191.2. "
            "Water pH = 17.2 and NDVI = 1.45.\n"
            "```json\n{\"id\": \"bad-stac\", \"bbox\": }\n```"
        )
        warnings = validate_geo_output("Check station", bad_text)
        joined = "\n".join(warnings)
        self.assertIn("latitude", joined.lower())
        self.assertIn("longitude", joined.lower())
        self.assertIn("pH", joined)
        self.assertIn("NDVI", joined)
        self.assertIn("Invalid JSON", joined)

        good_text = (
            "Station coords: lat = 44.2, lon = -121.7. Water pH = 7.4 and NDVI = 0.62.\n"
            '```json\n{"type": "Feature", "id": "ok-1", "bbox": [-122.0, 44.0, -121.5, 44.5]}\n```'
        )
        self.assertEqual(validate_geo_output("Check station", good_text), [])

    def test_settings_persistence_live_geo_endpoints_and_ui_markers(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            cfg_file = root / "config.json"
            db_path = create_reference_db(root / "geo" / "reference_db.sqlite", _SAMPLE_ENTRIES)

            update_user_settings(
                {
                    "enable_nullis_geo": True,
                    "geo_engine_mode": "geo_4b_pro",
                    "geo_reference_db_path": str(db_path),
                    "apex_sidecar_url": "http://127.0.0.1:8088/v1",
                    "geo_enable_apex_background": False,
                },
                path=cfg_file,
            )
            loaded = load_user_settings(cfg_file)
            self.assertTrue(loaded["enable_nullis_geo"])
            self.assertEqual(loaded["geo_engine_mode"], "geo_4b_pro")
            self.assertEqual(loaded["geo_reference_db_path"], str(db_path))
            self.assertFalse(loaded["geo_enable_apex_background"])

            with patch.dict(
                os.environ,
                {
                    "RAG_DISABLE_WATCHER": "1",
                    "RAG_CONFIG_FILE": str(cfg_file),
                    "RAG_INDEX_DIR": str(root / "index"),
                    "RAG_LOGS_DIR": str(root / "logs"),
                    "RAG_HF_MODELS_DIR": str(root / "models"),
                },
                clear=False,
            ):
                rt = ServerRuntime(
                    config_path=cfg_file,
                    embedder_factory=lambda _c: FakeEmbedder(),
                    reranker_factory=lambda _c: FakeReranker(),
                    provider_factory=lambda _c: _CapturingGeoProvider(),
                )
                app = create_app(runtime=rt, enable_watcher=False)
                try:
                    with TestClient(app) as client:
                        # Live toggle OFF -> ON without restarting app
                        client.patch("/api/settings", json={"enable_nullis_geo": False})
                        r0 = client.get("/api/geo/status")
                        self.assertEqual(r0.status_code, 200)
                        self.assertFalse(r0.json()["enabled"])

                        r_patch = client.patch(
                            "/api/settings",
                            json={"enable_nullis_geo": True, "geo_engine_mode": "auto"},
                        )
                        self.assertEqual(r_patch.status_code, 200)

                        r_status = client.get("/api/geo/status")
                        self.assertEqual(r_status.status_code, 200)
                        st = r_status.json()
                        self.assertTrue(st["enabled"])
                        self.assertEqual(st["engine_mode"], "auto")
                        self.assertTrue(st["reference_db"]["ready"])
                        self.assertEqual(st["reference_db"]["row_count"], len(_SAMPLE_ENTRIES))
                        self.assertEqual(st["geo_4b"]["filename"], "Nullis-Geo-4B-Q4_K_M.gguf")
                        self.assertEqual(st["apex_135m"]["status"], "in_training")
                        self.assertEqual(st["geo_4b"]["status"], "available")

                        r_lkp = client.get("/api/geo/lookup", params={"q": "EPSG:32643", "limit": 3})
                        self.assertEqual(r_lkp.status_code, 200)
                        lkp = r_lkp.json()
                        self.assertTrue(lkp["ready"])
                        self.assertLess(lkp["latency_ms"], 10.0)
                        self.assertEqual(lkp["hits"][0]["code"], "EPSG:32643")

                        r_dl_blocked = client.post("/api/hf/download", json={"model_id": "nullis-apex-geo-135m"})
                        self.assertEqual(r_dl_blocked.status_code, 400)
                        self.assertIn("in training", r_dl_blocked.json()["detail"].lower())
                finally:
                    rt.close()

        # Catalog + NOTICE + UI markers check
        curated_ids = [m["id"] for m in CURATED_HF_MODELS[:2]]
        self.assertEqual(curated_ids, ["nullis-apex-geo-135m", "nullis-geo-4b"])
        geo4b_hub = CURATED_HF_MODELS[1]
        self.assertEqual(geo4b_hub["name"], "Nullis Geo 4B")
        self.assertAlmostEqual(float(geo4b_hub["size_gb"]), 2.33, places=2)
        self.assertEqual(geo4b_hub["status"], "ready")
        self.assertTrue(geo4b_hub["downloadable"])
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            cat_payload = load_models_catalog_payload(Path(tmp))
            self.assertEqual([m["id"] for m in cat_payload["models"][:2]], ["nullis-apex-geo-135m", "nullis-geo-4b"])
            geo4b_cat = cat_payload["models"][1]
            self.assertEqual(geo4b_cat["name"], "Nullis Geo 4B")
            self.assertAlmostEqual(float(geo4b_cat["size_gb"]), 2.33, places=2)
            self.assertEqual(geo4b_cat["status"], "ready")
            self.assertTrue(geo4b_cat["downloadable"])

        notice_txt = (ROOT / "NOTICE").read_text(encoding="utf-8")
        self.assertIn("Qwen/Qwen3-4B", notice_txt)
        self.assertIn("Apache License, Version 2.0", notice_txt)

        chat_js = (ROOT / "src" / "rag_agent" / "ui" / "views" / "chat.js").read_text(encoding="utf-8")
        geo_js = (ROOT / "src" / "rag_agent" / "ui" / "views" / "geo.js").read_text(encoding="utf-8")
        models_js = (ROOT / "src" / "rag_agent" / "ui" / "views" / "models.js").read_text(encoding="utf-8")
        main_js = (ROOT / "src" / "rag_agent" / "ui" / "main.js").read_text(encoding="utf-8")
        self.assertNotIn("geo-control-drawer", chat_js)
        self.assertNotIn("btn-chat-geo-toggle", chat_js)
        self.assertIn("btn-geo-install-4b", geo_js)
        self.assertIn("btn-geo-cancel-4b", geo_js)
        self.assertIn("btn-geo-activate-4b", geo_js)
        self.assertIn("geo-4b-progress", geo_js)
        self.assertIn("/api/hf/jobs", geo_js)
        self.assertIn("const syncGeoChatChrome = () => {", chat_js)
        self.assertIn("Reference Lookup Used", chat_js)
        self.assertIn("In Training · Coming Soon", models_js)
        for js_name, js_src in (
            ("chat.js", chat_js),
            ("geo.js", geo_js),
            ("models.js", models_js),
            ("main.js", main_js),
        ):
            self.assertGreater(len(js_src), 100, js_name)
        self.assertIn("apex_sidecar_url", geo_js)
        self.assertLess(geo_js.index("/api/providers/test"), geo_js.index("llm_model: modelId"))
        for marker in (
            "geo-workbench-panel",
            "data-geo-engine-mode",
            "geo-badge-refdb",
            "geo-badge-apex",
            "In Training",
            "Check WHO/EPA Limits",
            "GDAL / PostGIS Command",
            "Validate STAC / CF-1.8 / DwC",
            "Query Sensor CSV (DuckDB)",
        ):
            self.assertIn(marker, geo_js)

    def test_grounded_geo_rag_preserves_citations_and_refusal_rules(self) -> None:
        self.assertTrue(matches_geo_intent("Check WHO nitrate guidelines for watershed.pdf"))
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            db_path = create_reference_db(root / "geo" / "reference_db.sqlite", _SAMPLE_ENTRIES)
            idx_dir = root / "index"
            idx_dir.mkdir(parents=True, exist_ok=True)
            store = HybridStore(idx_dir / "default.db")
            try:
                chunk = ChunkRecord(
                    doc_id="doc_ws_1",
                    filename="watershed.pdf",
                    page=1,
                    section="Station CRS",
                    chunk_index=0,
                    text="All gauges in the upper basin use EPSG:32643 with dissolved nitrate baseline 4.2 mg/L.",
                    contextual_text="All gauges in the upper basin use EPSG:32643 with dissolved nitrate baseline 4.2 mg/L.",
                )
                meta = DocumentMeta(
                    doc_id=chunk.doc_id,
                    filename=chunk.filename,
                    path=str(root / "watershed.pdf"),
                    sha256="abc123",
                    page_count=1,
                    chunk_count=1,
                    indexed_at="2026-12-14T00:00:00Z",
                )
                embedder = FakeEmbedder()
                vecs = embedder.embed_documents([chunk.text])
                store.upsert_document(meta, [chunk], vecs)

                cfg = RagConfig(
                    config_file=root / "config.json",
                    index_dir=idx_dir,
                    logs_dir=root / "logs",
                    enable_nullis_geo=True,
                    geo_engine_mode="auto",
                    geo_reference_db_path=str(db_path),
                    rag_mode="direct",
                    min_rerank_score=0.1,
                )
                prov = _CapturingGeoProvider(
                    reply="Upper basin gauges use EPSG:32643 (lat = 92.5 outside bounds) [watershed.pdf, p.1]."
                )
                ref_store = GeoReferenceStore(db_path)
                try:
                    agent = RagAgent(
                        cfg,
                        store,
                        embedder,
                        FakeReranker(),
                        prov,
                        geo_reference_store=ref_store,
                    )
                    res = agent.ask(
                        "Which CRS and nitrate limit apply to EPSG:32643 in watershed.pdf?",
                        assistant_mode="rag",
                        log_trace=False,
                    )
                    self.assertIn("[watershed.pdf, p.1]", res.answer)
                    self.assertTrue(res.geo_reference_hits)
                    self.assertEqual(res.geo_reference_hits[0]["code"], "EPSG:32643")
                    self.assertLess(res.geo_reference_latency_ms, 10.0)
                    self.assertTrue(any("latitude" in w.lower() for w in res.geo_qa_warnings))

                    prompt_sent = "\n".join(str(m.get("content") or "") for m in prov.calls[-1]["messages"])
                    self.assertIn("Nullis Reference Lookup:", prompt_sent)
                    self.assertIn("Not present in the provided context.", prompt_sent)
                finally:
                    ref_store.close()
            finally:
                store.close()

    def test_multi_contaminant_fts5_query_retrieves_both_standards(self) -> None:
        """Multi-contaminant measurement prompts skip numeric/unit tokens and retrieve all target limits."""
        entries = list(_SAMPLE_ENTRIES) + [
            {
                "domain": "EPA",
                "code": "EPA_PFOA",
                "title": "US EPA 2024 PFOA Drinking Water MCL",
                "summary": "2024 US EPA final MCL for PFOA in drinking water is 4.0 ng/L.",
                "details": "WHO provisional guideline is not finalized; EPA MCLG is 0 ng/L.",
            },
            {
                "domain": "WHO",
                "code": "WHO_ARSENIC",
                "title": "WHO / EPA Arsenic Drinking Water Limit",
                "summary": "WHO provisional guideline and US EPA MCL for arsenic in drinking water are 10 ug/L.",
                "details": "0.01 mg/L (10 ug/L) maximum contaminant level.",
            },
        ]
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            db_path = create_reference_db(Path(tmp) / "geo" / "reference_db.sqlite", entries)
            store = GeoReferenceStore(db_path)
            try:
                res = store.lookup_with_timing(
                    "Well GW-12 measured 6.2 ng/L PFOA and 14 ug/L arsenic. Which WHO / 2024 US EPA limits are exceeded and by how much?",
                    limit=3,
                )
                codes = {hit["code"] for hit in res["hits"]}
                self.assertIn("EPA_PFOA", codes)
                self.assertIn("WHO_ARSENIC", codes)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
