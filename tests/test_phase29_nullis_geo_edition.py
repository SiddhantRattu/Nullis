"""Phase 29 tests: Clean separation of Nullis and toggleable Nullis Geo section, Geo backend & Apex bridge."""

from __future__ import annotations

import importlib.util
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

from rag_agent.agent import (  # noqa: E402
    GENERAL_SYSTEM_PROMPT,
    GEO_SYSTEM_PROMPT_ADDENDUM,
    RagAgent,
    classify_general_intent,
)
from rag_agent.config import RagConfig  # noqa: E402
from rag_agent.duckdb_tool import TABULAR_EXTENSIONS, execute_table_query  # noqa: E402
from rag_agent.enterprise import list_templates  # noqa: E402
from rag_agent.ingestion import SUPPORTED_EXTENSIONS, extract_pages, sync_paths  # noqa: E402
from rag_agent.model_hub import load_models_catalog_payload  # noqa: E402
from rag_agent.providers.base import ChatResponse, ModelCapabilities, StreamChunk  # noqa: E402
from rag_agent.server.app import ServerRuntime, create_app  # noqa: E402
from rag_agent.store import HybridStore  # noqa: E402
from test_phase9 import FakeEmbedder, FakeReranker  # noqa: E402


class _GeoFakeProvider:
    name = "fake-geo"

    def __init__(self, reply: str = "Geo reply ready.") -> None:
        self.reply = reply
        self.chat_calls: list[dict] = []

    def get_capabilities(self, model: str) -> ModelCapabilities:
        return ModelCapabilities(tools=False, thinking=False, vision=False, context_length=8192)

    def chat(self, model: str, messages: list[dict], **kwargs) -> ChatResponse:
        self.chat_calls.append({"messages": [dict(m) for m in messages], "kwargs": dict(kwargs)})
        return ChatResponse(content=self.reply, thinking="")

    def stream_chat(self, model: str, messages: list[dict], **kwargs):
        yield StreamChunk(kind="token", text=self.reply)


class Phase29NullisGeoSeparationTests(unittest.TestCase):
    def test_geo_toggle_gates_prompts_and_intent_routing(self) -> None:
        # Base GENERAL_SYSTEM_PROMPT stays clean of Geo-only prompt instructions
        self.assertNotIn("Geo Edition", GENERAL_SYSTEM_PROMPT)
        self.assertIn("Do not use emojis", GENERAL_SYSTEM_PROMPT)
        self.assertIn("Based on live web search", GENERAL_SYSTEM_PROMPT)
        self.assertNotIn("fabricate", GENERAL_SYSTEM_PROMPT.lower())
        self.assertIn("CF-Conventions", GEO_SYSTEM_PROMPT_ADDENDUM)

        # Default (enable_geo=False): standard Nullis intent routing applies
        self.assertNotEqual(
            classify_general_intent("Normalize this STAC and CF-1.8 NetCDF metadata header", enable_geo=False)[0],
            "metadata_norm",
        )
        self.assertNotEqual(
            classify_general_intent("Write a GeoPandas + Rasterio script to reproject a GeoTIFF to EPSG:32610", enable_geo=False)[0],
            "geo_script",
        )

        # Geo ON (enable_geo=True): dedicated Geo intents activate
        self.assertEqual(
            classify_general_intent("Normalize this STAC and CF-1.8 NetCDF metadata header", enable_geo=True)[0],
            "metadata_norm",
        )
        self.assertEqual(
            classify_general_intent("Clean USGS streamflow CSV with -9999 sentinel values and QA/QC flags", enable_geo=True)[0],
            "sensor_qaqc",
        )
        self.assertEqual(
            classify_general_intent("Write a GeoPandas + Rasterio script to reproject a GeoTIFF to EPSG:32610", enable_geo=True)[0],
            "geo_script",
        )
        self.assertEqual(
            classify_general_intent("Explain EPSG:4326 vs UTM zones for a student step by step", enable_geo=True)[0],
            "student_explain",
        )
        self.assertNotEqual(
            classify_general_intent("Analyze PM2.5 ug/m3 and groundwater nitrate vs WHO guideline", enable_geo=False)[0],
            "env_health",
        )
        self.assertEqual(
            classify_general_intent("Analyze PM2.5 ug/m3 and groundwater nitrate vs WHO guideline", enable_geo=True)[0],
            "env_health",
        )

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            idx_dir = root / "index"
            idx_dir.mkdir(parents=True, exist_ok=True)
            store = HybridStore(idx_dir / "default.db")
            try:
                cfg_off = RagConfig(
                    config_file=root / "config.json",
                    index_dir=idx_dir,
                    logs_dir=root / "logs",
                    temperature=0.15,
                    enable_nullis_geo=False,
                )
                self.assertFalse(RagConfig(config_file=root / "missing.json").enable_nullis_geo)
                prov_off = _GeoFakeProvider()
                agent_off = RagAgent(cfg_off, store, FakeEmbedder(), FakeReranker(), prov_off)
                agent_off.ask("Normalize CF-1.8 units and Darwin Core dwc:eventDate", assistant_mode="general", log_trace=False)
                self.assertNotIn("Nullis Geo Mode is active", prov_off.chat_calls[-1]["messages"][0]["content"])

                cfg_on = RagConfig(
                    config_file=root / "config.json",
                    index_dir=idx_dir,
                    logs_dir=root / "logs",
                    temperature=0.15,
                    enable_nullis_geo=True,
                )
                prov_on = _GeoFakeProvider()
                agent_on = RagAgent(cfg_on, store, FakeEmbedder(), FakeReranker(), prov_on)
                agent_on.ask("Normalize CF-1.8 units and Darwin Core dwc:eventDate", assistant_mode="general", log_trace=False)
                self.assertAlmostEqual(prov_on.chat_calls[-1]["kwargs"]["temperature"], 0.1, places=2)
                self.assertIn("Nullis Geo Mode is active", prov_on.chat_calls[-1]["messages"][0]["content"])

                agent_on.ask("Explain NDVI vs NDWI for an undergrad lab report", assistant_mode="general", log_trace=False)
                self.assertAlmostEqual(prov_on.chat_calls[-1]["kwargs"]["temperature"], 0.25, places=2)

                agent_on.ask("Check PM2.5 and arsenic EPA limit units", assistant_mode="general", log_trace=False)
                self.assertAlmostEqual(prov_on.chat_calls[-1]["kwargs"]["temperature"], 0.15, places=2)
            finally:
                store.close()

    def test_geospatial_file_ingestion_formats(self) -> None:
        for ext in (".geojson", ".json", ".tsv", ".xml", ".cdl", ".r"):
            self.assertIn(ext, SUPPORTED_EXTENSIONS)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            geojson_file = root / "basins.geojson"
            geojson_file.write_text(
                json.dumps(
                    {
                        "type": "FeatureCollection",
                        "bbox": [-122.1, 44.0, -121.5, 44.5],
                        "features": [
                            {
                                "type": "Feature",
                                "properties": {"station_id": "WSH-101", "biome": "Subalpine"},
                                "geometry": {"type": "Point", "coordinates": [-121.7, 44.2]},
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            geo_pages = extract_pages(geojson_file)
            self.assertEqual(len(geo_pages), 1)
            self.assertIn("FeatureCollection", geo_pages[0][1])
            self.assertIn("WSH-101", geo_pages[0][1])

            tsv_file = root / "noaa_buoy.tsv"
            tsv_file.write_text("station_id\twind_ms\nBUOY-1\t4.5\n", encoding="utf-8")
            tsv_pages = extract_pages(tsv_file)
            self.assertEqual(len(tsv_pages), 1)
            self.assertIn("BUOY-1", tsv_pages[0][1])

            cdl_file = root / "temp_grid.cdl"
            cdl_file.write_text('netcdf temp {\n  variables:\n    float tas(time, lat, lon) ;\n      tas:units = "K" ;\n}', encoding="utf-8")
            cdl_pages = extract_pages(cdl_file)
            self.assertEqual(len(cdl_pages), 1)
            self.assertIn("tas:units", cdl_pages[0][1])

    def test_duckdb_sensor_sentinel_nulls_and_tsv(self) -> None:
        self.assertIn(".tsv", TABULAR_EXTENSIONS)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            idx_dir = root / "index"
            idx_dir.mkdir(parents=True, exist_ok=True)
            csv_file = root / "gauge_stream.csv"
            csv_file.write_text(
                "station_id,discharge_m3s\nS1,4.0\nS1,-9999\nS1,6.0\n",
                encoding="utf-8",
            )
            tsv_file = root / "rain_log.tsv"
            tsv_file.write_text(
                "station_id\train_mm\nS1\t10.0\nS1\t-999\nS1\t20.0\n",
                encoding="utf-8",
            )

            store = HybridStore(idx_dir / "default.db")
            try:
                cfg = RagConfig(config_file=root / "config.json", index_dir=idx_dir, logs_dir=root / "logs")
                sync_paths([csv_file, tsv_file], store, FakeEmbedder(), cfg)
                out_csv = json.loads(
                    execute_table_query(
                        store,
                        "SELECT COUNT(discharge_m3s) AS valid_n, AVG(discharge_m3s) AS mean_q FROM gauge_stream",
                    )
                )
                self.assertEqual(out_csv["rows"][0]["valid_n"], 2)
                self.assertAlmostEqual(float(out_csv["rows"][0]["mean_q"]), 5.0, places=4)

                out_tsv = json.loads(
                    execute_table_query(
                        store,
                        "SELECT COUNT(rain_mm) AS valid_n, AVG(rain_mm) AS mean_r FROM rain_log",
                    )
                )
                self.assertEqual(out_tsv["rows"][0]["valid_n"], 2)
                self.assertAlmostEqual(float(out_tsv["rows"][0]["mean_r"]), 15.0, places=4)
            finally:
                store.close()

    def test_community_templates_clean_and_apex_catalog_presets(self) -> None:
        with patch("rag_agent.enterprise.get_pro_plugin", return_value=None):
            templates = list_templates()
        ids = {t["id"] for t in templates}
        self.assertEqual(ids, {"general", "engineering"})
        gen = next(t for t in templates if t["id"] == "general")
        self.assertEqual(gen["name"], "General Technical Assistant")

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            payload = load_models_catalog_payload(Path(tmp))
            self.assertIn("apex_presets", payload)
            preset_ids = {p["id"] for p in payload["apex_presets"]}
            self.assertEqual(
                preset_ids,
                {
                    "nullis-apex-geo-135m",
                    "nullis-apex-geo-500m",
                    "nullis-apex-geo-1.5b",
                    "nullis-apex-geo-4b",
                },
            )
            self.assertGreaterEqual(len(payload["models"]), 12)

    def test_dedicated_geo_section_ui_separation_and_settings_toggle(self) -> None:
        ui_dir = ROOT / "src" / "rag_agent" / "ui"
        index_html = (ui_dir / "index.html").read_text(encoding="utf-8")
        self.assertIn('class="brand-geo-badge hidden"', index_html)
        self.assertIn("<title>Nullis</title>", index_html)

        main_js = (ui_dir / "main.js").read_text(encoding="utf-8")
        self.assertIn('import { registerGeoView } from "./views/geo.js";', main_js)
        self.assertIn("registerGeoView();", main_js)
        self.assertIn("applyNullisGeoState", main_js)
        self.assertIn('"General Mode"', main_js)

        geo_js = (ui_dir / "views" / "geo.js").read_text(encoding="utf-8")
        for expected in (
            'id: "geo"',
            'label: "Nullis Geo"',
            'id="geo-enable-toggle"',
            "Nullis Geo Instructions &amp; Five-Pillar Reference",
            "minimal-details",
            "btn-apex-connect",
            "btn-geo-load-samples",
            "Normalize Metadata",
            "Sensor Stream QA/QC",
            "Generate Geo Script",
            "Student Step-by-Step",
        ):
            self.assertIn(expected, geo_js)
        self.assertNotIn("#3b82f6", geo_js.lower())

        # Base Models and Settings stay completely free of Apex Geo bridge UI
        models_js = (ui_dir / "views" / "models.js").read_text(encoding="utf-8")
        self.assertNotIn("apex-bridge-card", models_js)
        self.assertNotIn("btn-apex-connect", models_js)
        self.assertNotIn("#3b82f6", models_js.lower())

        # Pure open-source check: zero Pro upsells or Pro plugin references in Core UI/docs/spec
        extract_js = (ui_dir / "views" / "extract.js").read_text(encoding="utf-8")
        guide_js = (ui_dir / "views" / "guide.js").read_text(encoding="utf-8")
        readme_md = (ROOT / "README.md").read_text(encoding="utf-8")
        user_guide_md = (ROOT / "docs" / "USER_GUIDE.md").read_text(encoding="utf-8")
        spec_py = (ROOT / "packaging" / "windows" / "nullis.spec").read_text(encoding="utf-8")
        self.assertIn('"nullis_pro"', spec_py)
        for text_blob in (extract_js, guide_js, geo_js, readme_md, user_guide_md):
            self.assertNotIn("Nullis Pro", text_blob)
            self.assertNotIn("pro-hub", text_blob)
            self.assertNotIn("Unlock unlimited in Pro", text_blob)

        settings_js = (ui_dir / "views" / "settings.js").read_text(encoding="utf-8")
        self.assertIn("General Mode (Default)", settings_js)
        self.assertNotIn("btn-dev-apex-preset", settings_js)

        chat_js = (ui_dir / "views" / "chat.js").read_text(encoding="utf-8")
        self.assertIn("How can Nullis help today?", chat_js)
        self.assertIn("Nullis Geo Assistant", chat_js)
        self.assertIn("GEO_FOLLOWUP_ACTIONS", chat_js)
        self.assertIn("geo:mode-changed", chat_js)
        self.assertIn("geo:launch-prompt", chat_js)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            cfg_file = root / "config.json"
            with patch.dict(
                os.environ,
                {
                    "RAG_DISABLE_WATCHER": "1",
                    "RAG_CONFIG_FILE": str(cfg_file),
                    "RAG_INDEX_DIR": str(root / "index"),
                    "RAG_LOGS_DIR": str(root / "logs"),
                },
                clear=False,
            ):
                rt = ServerRuntime(
                    config_path=cfg_file,
                    embedder_factory=lambda _c: FakeEmbedder(),
                    reranker_factory=lambda _c: FakeReranker(),
                    provider_factory=lambda _c: _GeoFakeProvider(),
                )
                app = create_app(runtime=rt, enable_watcher=False)
                with TestClient(app) as client:
                    r_h0 = client.get("/api/health")
                    self.assertEqual(r_h0.status_code, 200)
                    self.assertFalse(r_h0.json()["enable_nullis_geo"])

                    r_on = client.patch("/api/settings", json={"enable_nullis_geo": True})
                    self.assertEqual(r_on.status_code, 200)
                    r_h1 = client.get("/api/health")
                    self.assertTrue(r_h1.json()["enable_nullis_geo"])

                    r_off = client.patch("/api/settings", json={"enable_nullis_geo": False})
                    self.assertEqual(r_off.status_code, 200)
                    r_h2 = client.get("/api/health")
                    self.assertFalse(r_h2.json()["enable_nullis_geo"])

                    r_geo_js = client.get("/static/views/geo.js")
                    self.assertEqual(r_geo_js.status_code, 200)
                    self.assertIn("export function registerGeoView()", r_geo_js.text)

                    r_cat = client.get("/api/hf/catalog")
                    self.assertEqual(r_cat.status_code, 200)
                    self.assertTrue(len(r_cat.json().get("apex_presets", [])) >= 3)

                    r_geo = client.post("/api/onboarding/geo-samples")
                    self.assertEqual(r_geo.status_code, 200, r_geo.text)
                    names = {Path(p).name for p in r_geo.json()["files"]}
                    self.assertEqual(
                        names,
                        {"watershed_field_report.pdf", "usgs_sensor_stream.csv", "study_sites.geojson"},
                    )

    def test_serve_apex_bridge_prompt_formatting(self) -> None:
        bridge_path = ROOT.parent / "LLM Model Planning" / "scripts" / "serve_apex.py"
        if not bridge_path.is_file():
            self.skipTest("Sibling 'LLM Model Planning/scripts/serve_apex.py' not present.")
        spec = importlib.util.spec_from_file_location("serve_apex_bridge", bridge_path)
        self.assertIsNotNone(spec)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        prompt = mod.format_chat_prompt(
            [
                {"role": "system", "content": "You are Nullis Apex Geo."},
                {"role": "user", "content": "Convert -9999 to NaN in CSV."},
            ]
        )
        self.assertIn("System:\nYou are Nullis Apex Geo.", prompt)
        self.assertIn("User:\nConvert -9999 to NaN in CSV.", prompt)
        self.assertTrue(prompt.endswith("Assistant:"))

        trimmed, hit = mod._trim_at_stop("Use df.replace(-9999, np.nan)\nUser: next", None)
        self.assertTrue(hit)
        self.assertEqual(trimmed, "Use df.replace(-9999, np.nan)")


if __name__ == "__main__":
    unittest.main()
