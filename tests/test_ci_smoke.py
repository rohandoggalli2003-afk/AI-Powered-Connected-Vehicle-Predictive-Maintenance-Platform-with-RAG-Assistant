"""
CI/CD Smoke & Integration Tests:
- Module imports across ML, reporting, dashboard, and RAG assistant
- Configuration & threshold profile validation
- Offline ML prediction & dashboard fleet data loading
- Offline RAG retrieval without live LLM calls
- Docker, Compose, and secret-hygiene verification
"""

import importlib
import json
import os
import re
import sys

import pytest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


@pytest.mark.parametrize(
    "module_name",
    [
        "ml_pipeline.data_cleaner",
        "ml_pipeline.predictor",
        "reports.report_generator",
        "dashboard.data_loader",
        "dashboard.data_loader_updated",
        "dashboard.threshold_monitor_ui",
        "dashboard.ai_assistant_ui",
        "rag_assistant.config",
        "rag_assistant.document_loader",
        "rag_assistant.vector_store",
        "rag_assistant.telemetry_context",
        "rag_assistant.chatbot",
    ],
)
def test_core_module_imports(module_name):
    mod = importlib.import_module(module_name)
    assert mod is not None


def test_threshold_configs_and_rag_config_defaults(monkeypatch, tmp_path):
    with open(os.path.join(PROJECT_ROOT, "config", "vehicle_thresholds.json"), "r", encoding="utf-8") as f:
        vt = json.load(f)
    assert set(vt.get("profiles", {}).keys()) == {"A", "B", "C", "D"}
    assert len(vt.get("vehicles", [])) == 50

    with open(os.path.join(PROJECT_ROOT, "config", "safety_thresholds.json"), "r", encoding="utf-8") as f:
        st = json.load(f)
    assert {"engine", "brake", "battery"}.issubset(set(st.get("subsystems", {}).keys()))

    # Verify RagConfig gracefully handles missing .env and blank GROQ_API_KEY
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    from rag_assistant.config import get_config

    cfg = get_config(env_path=str(tmp_path / "nonexistent.env"))
    assert cfg.groq_api_key == ""
    assert cfg.groq_model
    assert os.path.isdir(cfg.knowledge_dir)
    assert os.path.isdir(cfg.config_dir)


def test_predictor_and_dashboard_data_loader():
    from ml_pipeline.predictor import UnifiedVehiclePredictor
    from dashboard.data_loader_updated import load_fleet_data
    from dashboard.threshold_monitor_ui import live_threshold_state

    predictor = UnifiedVehiclePredictor()
    healthy = predictor.predict_record(
        {
            "vehicle_id": "VH-1001",
            "engine_temp_c": 88.0,
            "oil_pressure_psi": 45.0,
            "brake_pad_wear_mm": 8.0,
            "battery_voltage_v": 13.8,
        }
    )
    assert healthy["prediction_valid"] is True
    assert healthy["status"] == "HEALTHY"

    unknown_cfg = predictor.predict_record(
        {
            "vehicle_id": "VH-CI-UNK",
            "electrical_system": "48V",
            "brake_configuration": "Hydraulic Disc",
            "engine_temp_c": 88.0,
            "oil_pressure_psi": 45.0,
            "brake_pad_wear_mm": 8.0,
            "battery_voltage_v": 11.2,
        }
    )
    assert unknown_cfg["configuration_status"] == "UNKNOWN_CONFIGURATION"

    df_fleet, total_pings, _ = load_fleet_data()
    assert not df_fleet.empty
    assert len(df_fleet) == 50
    assert total_pings > 0
    assert {"vehicle_id", "status", "failure_probability", "engine_risk_score", "brake_risk_score", "battery_risk_score"}.issubset(
        set(df_fleet.columns)
    )

    assert live_threshold_state("battery_voltage_v", 23.0, "24V") == "CRITICAL"
    assert live_threshold_state("battery_voltage_v", 13.8, "12V") == "NORMAL"
    assert live_threshold_state("engine_temp_c", 112.0, "12V") == "CRITICAL"


def test_offline_rag_retrieval_over_repo_knowledge_base(tmp_path):
    from rag_assistant.vector_store import DeterministicHashEmbedder, FaissVectorStore

    store = FaissVectorStore(embedder=DeterministicHashEmbedder())
    chunk_count = store.load_or_build(
        knowledge_dir=os.path.join(PROJECT_ROOT, "knowledge_base"),
        index_dir=str(tmp_path / "faiss_idx"),
    )
    assert chunk_count > 0
    results = store.search("Engine overheat coolant temperature 112C thermostat", top_k=3)
    assert len(results) > 0
    assert all(r.score > -1.0 for r in results)


def test_docker_and_secret_hygiene():
    dockerfile_path = os.path.join(PROJECT_ROOT, "Dockerfile")
    compose_path = os.path.join(PROJECT_ROOT, "docker-compose.yml")
    gitignore_path = os.path.join(PROJECT_ROOT, ".gitignore")
    dockerignore_path = os.path.join(PROJECT_ROOT, ".dockerignore")
    env_example_path = os.path.join(PROJECT_ROOT, ".env.example")

    for path in (dockerfile_path, compose_path, gitignore_path, dockerignore_path, env_example_path):
        assert os.path.isfile(path), f"Missing required file: {path}"

    gitignore_txt = open(gitignore_path, "r", encoding="utf-8").read()
    dockerignore_txt = open(dockerignore_path, "r", encoding="utf-8").read()
    assert ".env" in gitignore_txt.splitlines()
    assert ".env" in dockerignore_txt.splitlines()

    # Verify every COPY source in Dockerfile exists in repo
    dockerfile_txt = open(dockerfile_path, "r", encoding="utf-8").read()
    assert "gsk_" not in dockerfile_txt
    for line in dockerfile_txt.splitlines():
        m = re.match(r"^\s*COPY\s+(\S+)\s+\S+", line)
        if m:
            src = m.group(1)
            assert os.path.exists(os.path.join(PROJECT_ROOT, src)), f"Dockerfile COPY target missing: {src}"

    # Verify no hardcoded API keys in compose or env.example
    compose_txt = open(compose_path, "r", encoding="utf-8").read()
    env_ex_txt = open(env_example_path, "r", encoding="utf-8").read()
    assert "gsk_" not in compose_txt
    assert "gsk_" not in env_ex_txt
    assert "GROQ_API_KEY" in compose_txt
    assert "GROQ_API_KEY" in env_ex_txt

