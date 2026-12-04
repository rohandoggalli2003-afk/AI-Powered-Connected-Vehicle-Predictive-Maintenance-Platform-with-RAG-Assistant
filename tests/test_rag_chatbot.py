"""
Tests for the RAG-powered AI Vehicle Health Assistant:
- Document loading & chunking (.pdf, .txt, .md)
- FAISS vector store build, persistence, reload, and retrieval
- Grounded telemetry & threshold context integration (selected vehicle + fleet-wide)
- Chatbot prompt grounding, streaming, diagnostic report generation, and error handling
"""

import os
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from rag_assistant.config import RagConfig, get_config
from rag_assistant.document_loader import (
    DocumentChunk,
    load_and_chunk_documents,
    split_text_into_chunks,
)
from rag_assistant.vector_store import DeterministicHashEmbedder, FaissVectorStore
from rag_assistant.telemetry_context import build_grounded_context, load_threshold_catalog
from rag_assistant.chatbot import VehicleHealthAssistant


def _sample_fleet_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "vehicle_id": "VH-1001",
                "brand": "Tata",
                "model": "Nexon",
                "vehicle_year": 2022,
                "fuel_type": "Diesel",
                "base_hub": "Bengaluru Hub",
                "profile": "A",
                "electrical_system": "12V",
                "brake_configuration": "Hydraulic Disc",
                "configuration_status": "VALID",
                "configuration_flags": [],
                "status": "CRITICAL",
                "failure_probability": 0.94,
                "predicted_failure_type": "Engine_Overheat",
                "engine_risk_score": 94.0,
                "brake_risk_score": 8.0,
                "battery_risk_score": 4.0,
                "ml_status": "AVAILABLE",
                "prediction_valid": True,
                "safety_alerts": ["Engine Overheating (114.8 deg C)"],
                "data_quality_status": "HIGH",
                "imputed_sensors": [],
                "sensor_errors": [],
                "engine_temp_c": 114.8,
                "coolant_temp_c": 110.2,
                "oil_pressure_psi": 38.5,
                "engine_rpm": 2650,
                "engine_load_percent": 78.0,
                "engine_vibration": 1.6,
                "exhaust_gas_temp_c": 560.0,
                "brake_pad_wear_mm": 7.2,
                "brake_temp_c": 95.0,
                "brake_fluid_level": 91.0,
                "abs_fault_indicator": 0,
                "battery_voltage_v": 13.7,
                "alternator_output_v": 14.1,
                "battery_health_percent": 92.0,
                "battery_charge_percent": 89.0,
                "battery_temp_c": 31.0,
                "vehicle_speed_kph": 64.0,
                "odometer_km": 48200,
                "engine_hours": 1240.0,
                "fuel_level_percent": 58.0,
                "ambient_temp_c": 32.0,
                "latitude": 12.9716,
                "longitude": 77.5946,
                "timestamp": "2026-12-04 06:30:00",
            },
            {
                "vehicle_id": "VH-1006",
                "brand": "Volvo",
                "model": "FH16",
                "vehicle_year": 2021,
                "fuel_type": "Diesel",
                "base_hub": "Chicago Hub",
                "profile": "D",
                "electrical_system": "24V",
                "brake_configuration": "Pneumatic S-Cam/Disc",
                "configuration_status": "VALID",
                "configuration_flags": [],
                "status": "WARNING",
                "failure_probability": 0.50,
                "predicted_failure_type": "Battery_Degraded",
                "engine_risk_score": 5.0,
                "brake_risk_score": 10.0,
                "battery_risk_score": 50.0,
                "ml_status": "AVAILABLE",
                "prediction_valid": True,
                "safety_alerts": ["Battery Voltage Warning (23.10V)"],
                "data_quality_status": "DEGRADED",
                "imputed_sensors": ["coolant_temp_c"],
                "sensor_errors": [],
                "engine_temp_c": 89.0,
                "coolant_temp_c": 85.0,
                "oil_pressure_psi": 48.0,
                "engine_rpm": 1400,
                "engine_load_percent": 45.0,
                "engine_vibration": 1.1,
                "exhaust_gas_temp_c": 410.0,
                "brake_pad_wear_mm": 12.4,
                "brake_temp_c": 88.0,
                "brake_fluid_level": 95.0,
                "abs_fault_indicator": 0,
                "battery_voltage_v": 23.10,
                "alternator_output_v": 26.8,
                "battery_health_percent": 58.0,
                "battery_charge_percent": 65.0,
                "battery_temp_c": 27.0,
                "vehicle_speed_kph": 72.0,
                "odometer_km": 195000,
                "engine_hours": 4800.0,
                "fuel_level_percent": 74.0,
                "ambient_temp_c": 12.0,
                "latitude": 41.8781,
                "longitude": -87.6298,
                "timestamp": "2026-12-04 06:30:00",
            },
            {
                "vehicle_id": "VH-1010",
                "brand": "Toyota",
                "model": "Camry",
                "vehicle_year": 2023,
                "fuel_type": "Hybrid",
                "base_hub": "San Francisco Bay",
                "profile": "A",
                "electrical_system": "12V",
                "brake_configuration": "Hydraulic Disc",
                "configuration_status": "VALID",
                "configuration_flags": [],
                "status": "HEALTHY",
                "failure_probability": 0.04,
                "predicted_failure_type": "Healthy",
                "engine_risk_score": 4.0,
                "brake_risk_score": 2.0,
                "battery_risk_score": 1.0,
                "ml_status": "AVAILABLE",
                "prediction_valid": True,
                "safety_alerts": [],
                "data_quality_status": "HIGH",
                "imputed_sensors": [],
                "sensor_errors": [],
                "engine_temp_c": 88.2,
                "coolant_temp_c": 84.0,
                "oil_pressure_psi": 44.0,
                "engine_rpm": 1200,
                "engine_load_percent": 25.0,
                "engine_vibration": 0.8,
                "exhaust_gas_temp_c": 380.0,
                "brake_pad_wear_mm": 9.1,
                "brake_temp_c": 65.0,
                "brake_fluid_level": 96.0,
                "abs_fault_indicator": 0,
                "battery_voltage_v": 13.9,
                "alternator_output_v": 14.2,
                "battery_health_percent": 96.0,
                "battery_charge_percent": 94.0,
                "battery_temp_c": 24.0,
                "vehicle_speed_kph": 55.0,
                "odometer_km": 22000,
                "engine_hours": 580.0,
                "fuel_level_percent": 80.0,
                "ambient_temp_c": 19.0,
                "latitude": 37.7749,
                "longitude": -122.4194,
                "timestamp": "2026-12-04 06:30:00",
            },
        ]
    )


def test_chunking_and_multi_format_document_loading(tmp_path):
    from fpdf import FPDF

    kb_dir = tmp_path / "kb"
    kb_dir.mkdir()

    # Create .md, .txt, and .pdf files
    (kb_dir / "engine.md").write_text(
        "# Engine Cooling\nThermostat failure causes engine_temp_c above 112 deg C.",
        encoding="utf-8",
    )
    (kb_dir / "brakes.txt").write_text(
        "DOT-4 brake fluid boils near 260 deg C causing hydraulic pedal fade.",
        encoding="utf-8",
    )

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)
    pdf.multi_cell(0, 6, "24V heavy truck battery warning voltage is 23.6V and critical is 22.0V.")
    pdf.output(str(kb_dir / "electrical.pdf"))

    # Empty/corrupt file should not crash loader
    (kb_dir / "broken.pdf").write_bytes(b"not-a-valid-pdf")

    chunks = load_and_chunk_documents(str(kb_dir), chunk_size=200, chunk_overlap=30)
    file_types = {c.file_type for c in chunks}
    assert {"md", "txt", "pdf"}.issubset(file_types)
    assert any("23.6V" in c.text and c.page == 1 for c in chunks)
    assert split_text_into_chunks("   ") == []


def test_faiss_vector_store_build_persist_and_search(tmp_path):
    kb_dir = os.path.join(PROJECT_ROOT, "knowledge_base")
    index_dir = str(tmp_path / "rag_index")

    store = FaissVectorStore(embedder=DeterministicHashEmbedder())
    count = store.load_or_build(knowledge_dir=kb_dir, index_dir=index_dir)
    assert count > 0
    assert os.path.exists(os.path.join(index_dir, "index.faiss"))
    assert os.path.exists(os.path.join(index_dir, "chunks.json"))
    assert os.path.exists(os.path.join(index_dir, "manifest.json"))

    # Reload from persisted disk cache
    reloaded = FaissVectorStore(embedder=DeterministicHashEmbedder())
    reloaded_count = reloaded.load_or_build(knowledge_dir=kb_dir, index_dir=index_dir)
    assert reloaded_count == count

    hits = reloaded.search("24V heavy commercial truck battery warning voltage 23.6V", top_k=3)
    assert len(hits) > 0
    assert any("24V" in h.text or "23.6" in h.text for h in hits)
    assert reloaded.search("", top_k=3) == []


def test_telemetry_context_selected_vehicle_and_fleet_grounding():
    df = _sample_fleet_df()
    catalog = load_threshold_catalog(os.path.join(PROJECT_ROOT, "config"))

    ctx, ref_ids, scope = build_grounded_context(
        query="Why is VH-1001 critical and what about VH-1006?",
        df_fleet=df,
        selected_vehicle_id="VH-1001",
        catalog=catalog,
    )
    assert "VH-1001" in ref_ids
    assert "VH-1006" in ref_ids
    assert "Total Monitored Vehicles: 3" in ctx
    assert "CRITICAL=1, WARNING=1, HEALTHY=1" in ctx
    assert "114.8 deg C" in ctx
    assert "23.10 V" in ctx
    assert "Engine Overheating (114.8 deg C)" in ctx
    assert "VH-9999" not in ctx


def test_chatbot_grounded_response_streaming_and_report_generation(tmp_path):
    kb_dir = os.path.join(PROJECT_ROOT, "knowledge_base")
    store = FaissVectorStore(embedder=DeterministicHashEmbedder())
    store.load_or_build(knowledge_dir=kb_dir, index_dir=str(tmp_path / "idx"))

    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="VH-1001 is CRITICAL (94.0% failure probability) due to Engine Overheating at 114.8 deg C."
                )
            )
        ]
    )

    cfg = RagConfig(
        groq_api_key="test-key",
        groq_model="llama-3.3-70b-versatile",
        embedding_model="deterministic-hash-256",
        top_k=3,
        knowledge_dir=kb_dir,
        index_dir=str(tmp_path / "idx"),
        config_dir=os.path.join(PROJECT_ROOT, "config"),
    )
    assistant = VehicleHealthAssistant(config=cfg, vector_store=store, groq_client=mock_client)
    df = _sample_fleet_df()

    resp = assistant.ask(
        query="What is wrong with VH-1001 and how should we fix it?",
        df_fleet=df,
        selected_vehicle_id="VH-1001",
        chat_history=[{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}],
    )
    assert resp.error is None
    assert "VH-1001" in resp.answer
    assert len(resp.sources) > 0
    assert "VH-1001" in resp.used_vehicle_ids

    # Verify prompt grounding passed to Groq
    sent_messages = mock_client.chat.completions.create.call_args.kwargs["messages"]
    assert sent_messages[0]["role"] == "system"
    assert "NEVER invent" in sent_messages[0]["content"]
    user_prompt = sent_messages[-1]["content"]
    assert "114.8 deg C" in user_prompt
    assert "RETRIEVED MAINTENANCE KNOWLEDGE (RAG)" in user_prompt

    # Streaming response
    mock_client.chat.completions.create.return_value = [
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Engine "))]),
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="overheat detected."))]),
    ]
    meta_out = {}
    streamed = "".join(
        assistant.stream_ask(
            query="Check VH-1001",
            df_fleet=df,
            selected_vehicle_id="VH-1001",
            meta_out=meta_out,
        )
    )
    assert streamed == "Engine overheat detected."
    assert meta_out["error"] is None
    assert len(meta_out["sources"]) > 0

    # Diagnostic report generation
    work_order = assistant.generate_diagnostic_report("VH-1001", df)
    assert "VH-1001" in work_order
    assert "RECOMMENDED WORKSHOP ACTION" in work_order
    assert "not found" in assistant.generate_diagnostic_report("VH-9999", df)


def test_chatbot_error_handling(tmp_path):
    store = FaissVectorStore(embedder=DeterministicHashEmbedder())
    store.build_from_chunks([DocumentChunk("c1", "Coolant check.", "doc.md", "md")])

    cfg_no_key = RagConfig(
        groq_api_key="",
        groq_model="llama-3.3-70b-versatile",
        embedding_model="deterministic-hash-256",
        top_k=2,
        knowledge_dir=str(tmp_path),
        index_dir=str(tmp_path),
        config_dir=os.path.join(PROJECT_ROOT, "config"),
    )
    assistant_no_key = VehicleHealthAssistant(config=cfg_no_key, vector_store=store)
    df = _sample_fleet_df()

    empty_resp = assistant_no_key.ask("   ", df_fleet=df)
    assert empty_resp.error == "EMPTY_QUERY"

    missing_key_resp = assistant_no_key.ask("Fleet status?", df_fleet=df)
    assert missing_key_resp.error is not None
    assert "GROQ_API_KEY" in missing_key_resp.answer

    # Simulated Groq 401 and 429 API failures
    failing_client = MagicMock()
    failing_client.chat.completions.create.side_effect = RuntimeError("401 Invalid API key")
    cfg_with_key = RagConfig(
        groq_api_key="bad-key",
        groq_model="llama-3.3-70b-versatile",
        embedding_model="deterministic-hash-256",
        top_k=2,
        knowledge_dir=str(tmp_path),
        index_dir=str(tmp_path),
        config_dir=os.path.join(PROJECT_ROOT, "config"),
    )
    assistant_err = VehicleHealthAssistant(config=cfg_with_key, vector_store=store, groq_client=failing_client)
    err_resp = assistant_err.ask("Which vehicles are critical?", df_fleet=df)
    assert err_resp.error is not None
    assert "Authentication Failed" in err_resp.answer

    failing_client.chat.completions.create.side_effect = RuntimeError("429 Rate limit exceeded")
    rate_resp = assistant_err.ask("Which vehicles are critical?", df_fleet=df)
    assert "Rate Limit" in rate_resp.answer

    failing_client.chat.completions.create.side_effect = RuntimeError("404 model_not_found")
    model_resp = assistant_err.ask("Which vehicles are critical?", df_fleet=df)
    assert "Model Unavailable" in model_resp.answer
