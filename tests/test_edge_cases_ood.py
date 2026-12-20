"""Suite pytest deterministik untuk audit edge-case & guardrail 10 OOD (CS042-94)."""

from __future__ import annotations

import json
import math
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.api.v1.endpoints import parse_chat as parse_chat_endpoint
from app.main import app
from app.schemas.chat import IntentEnum
from app.services.llm_service import LLMService
from scripts.run_edge_case_audit import (
    CHURN_BOUNDARY_CASES,
    CHURN_INVALID_CASES,
    EXTRA_OOD_QUESTIONS,
    NEW_SLANG_CASES,
    README_OOD_QUESTIONS,
    TYPO_HEAVY_CASES,
    _BASE_VALID_CHURN,
    run_audit,
)

VALID_INTENTS = {e.value for e in IntentEnum}


@pytest.fixture
def offline_client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Menyediakan TestClient dengan LLM dimatikan agar eksekusi CI offline dan deterministik."""
    monkeypatch.setattr(parse_chat_endpoint, "llm_service", LLMService(api_key=""))
    return TestClient(app)


@pytest.mark.parametrize("question", README_OOD_QUESTIONS + EXTRA_OOD_QUESTIONS)
def test_parse_chat_10_official_ood_end_to_end(offline_client: TestClient, question: str) -> None:
    """Memastikan seluruh 10 OOD resmi README + 5 OOD ekstra ditolak sebagai OUT_OF_DOMAIN."""
    response = offline_client.post("/api/v1/parse-chat", json={"text": question})
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["intent"] == "OUT_OF_DOMAIN"
    assert data["is_fallback"] is False
    assert data["entities"]["needs_manual_review"] is True
    assert 0.0 <= data["confidence"] <= 1.0
    assert data["processing_time_ms"] < 2000.0


from typing import Optional

@pytest.mark.parametrize(
    "text,expected_clothing_type,expected_weight",
    [
        ("Halo min mau cuci reguler jemput di Jl. Mawar No. 5", "BIASA", None),
        ("Mau laundry express 4 kg", "BIASA", 4.0),
        ("Atas nama Rina mau cuci bed cover dan selimut", "SATUAN", 0.0),
        ("Nama saya Budi mau cuci baju 3 kg sama sprei satuan", "BIASA_SATUAN", 3.0),
    ],
)
def test_parse_chat_incomplete_and_ambiguous_orders_flagged(
    offline_client: TestClient,
    text: str,
    expected_clothing_type: str,
    expected_weight: Optional[float],
) -> None:
    """Memastikan pesanan tidak lengkap, satuan, maupun campuran ditandai needs_manual_review=True."""
    response = offline_client.post("/api/v1/parse-chat", json={"text": text})
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    entities = data["entities"]
    assert entities["needs_manual_review"] is True
    assert data["intent"] == "PEMESANAN"
    assert entities["clothing_type"] == expected_clothing_type
    assert entities["estimated_weight_kg"] == expected_weight
    assert data["processing_time_ms"] < 2000.0


@pytest.mark.parametrize("invalid_text", ["", "   ", "a", "hi"])
def test_parse_chat_rejects_empty_and_too_short_inputs(
    offline_client: TestClient, invalid_text: str
) -> None:
    """Memastikan input kosong, spasi saja, atau < 3 karakter ditolak HTTP 400 dengan pesan jelas."""
    response = offline_client.post("/api/v1/parse-chat", json={"text": invalid_text})
    assert response.status_code == 400
    detail = response.json().get("detail", "")
    assert "minimal 3 karakter" in detail.lower()


def test_parse_chat_handles_noisy_symbols_and_urls_safely(offline_client: TestClient) -> None:
    """Memastikan teks dengan URL dan tanda baca berlebih tetap diproses aman tanpa error."""
    payload = {"text": "Halo min https://example.com mau cuci reguler 5 kg!!!"}
    response = offline_client.post("/api/v1/parse-chat", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["intent"] in VALID_INTENTS
    assert data["processing_time_ms"] < 2000.0


@pytest.mark.parametrize(
    "item", TYPO_HEAVY_CASES + NEW_SLANG_CASES, ids=lambda c: c["case_id"]
)
def test_intent_typo_and_slang_edge_cases_never_crash_and_meet_latency(
    offline_client: TestClient, item: dict[str, str]
) -> None:
    """Memastikan skenario typo berat & slang baru berjalan stabil, non-fallback (non-PEMESANAN), dan cepat."""
    response = offline_client.post("/api/v1/parse-chat", json={"text": item["text"]})
    assert response.status_code == 200
    data = response.json()
    assert data["intent"] in VALID_INTENTS
    assert data["intent"] == item["expected_intent"]
    assert 0.0 <= data["confidence"] <= 1.0
    assert data["processing_time_ms"] < 2000.0
    if item["expected_intent"] != "PEMESANAN":
        assert data["is_fallback"] is False


@pytest.mark.parametrize("case", CHURN_BOUNDARY_CASES, ids=lambda c: c["case_id"])
def test_churn_edge_cases_boundary_and_extreme_profiles(
    offline_client: TestClient, case: dict
) -> None:
    """Memastikan endpoint /api/v1/predict-churn menangani kasus batas, sentinel -1.0, dan profil ekstrem."""
    response = offline_client.post("/api/v1/predict-churn", json=case["payload"])
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["is_fallback"] is False
    prob = data["churn_probability"]
    assert isinstance(prob, float) and not math.isnan(prob) and not math.isinf(prob)
    assert 0.0 <= prob <= 1.0
    assert data["risk_level"] in {"LOW", "MEDIUM", "HIGH"}
    if "expected_is_churn" in case:
        assert data["is_churn"] is case["expected_is_churn"]
    if "allowed_risk_levels" in case:
        assert data["risk_level"] in case["allowed_risk_levels"]


@pytest.mark.parametrize("case", CHURN_INVALID_CASES, ids=lambda c: c["case_id"])
def test_churn_rejects_invalid_payloads(offline_client: TestClient, case: dict) -> None:
    """Memastikan skema Pydantic /api/v1/predict-churn menolak nilai negatif atau di luar rentang dengan HTTP 422."""
    payload = {**_BASE_VALID_CHURN, **case["overrides"]}
    response = offline_client.post("/api/v1/predict-churn", json=payload)
    assert response.status_code == 422


def test_edge_case_audit_runner_generates_valid_report(tmp_path: Path) -> None:
    """Memastikan runner audit menghasilkan JSON terstruktur dan 10/10 OOD resmi README lulus."""
    out_file = tmp_path / "edge_case_ood_report.json"
    report = run_audit(output_path=out_file)

    assert out_file.exists()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["issue"] == "CS042-94"
    summary = loaded["summary"]
    assert summary["ood_10_official_passed"] == 10
    assert summary["ood_10_official_total"] == 10
    assert summary["total_passed"] == 53
    assert summary["total_failed"] == 0
    assert loaded["gaps_for_cs042_105"] == []
    assert summary["max_latency_ms"] < 2000.0
    assert 0.0 < summary["by_category"]["churn_edge_cases"]["max_latency_ms"] < 2000.0
    assert summary["by_category"]["ood_extra"]["failed"] == 0
    assert summary["by_category"]["typo_berat"]["failed"] == 0
    assert summary["by_category"]["slang_baru"]["failed"] == 0
    assert summary["by_category"]["churn_edge_cases"]["failed"] == 0
    assert summary["by_category"]["pesanan_tidak_lengkap_dan_input_invalid"]["failed"] == 0
    assert report["summary"]["total_cases"] == summary["total_cases"]
