"""Skrip audit edge-case & guardrail 10 OOD untuk model Intent NLP, ekstraksi chat, dan Customer Churn (CS042-94).

Menjalankan pengujian deterministik offline terhadap endpoint `/api/v1/parse-chat` dan
`/api/v1/predict-churn` menggunakan bobot `.joblib` terlatih (tanpa memanggil LLM API eksternal),
lalu menyimpan laporan JSON terstruktur ke `artifacts/edge_case_ood_report.json`.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Iterator

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.api.v1.endpoints import parse_chat as parse_chat_endpoint
from app.main import app
from app.services.llm_service import LLMService
from app.services.preprocessor import preprocessor

DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "artifacts" / "edge_case_ood_report.json"

README_OOD_QUESTIONS: list[str] = [
    "Siapa presiden Republik Indonesia saat ini?",
    "Tolong buatkan kode python untuk binary search",
    "Berapa ramalan cuaca besok pagi di Jakarta Timur?",
    "Rekomendasikan resep masakan ayam rica-rica enak",
    "Berapa skor pertandingan sepak bola semalam?",
    "Bagaimana cara memperbaiki karburator sepeda motor?",
    "Tolong jelaskan teori gravitasi menurut Newton",
    "Apakah saya bisa meminjam uang secara online di sini?",
    "Berapa harga saham GOTO pada penutupan bursa hari ini?",
    "Siapa penemu bohlam lampu pertama di dunia?",
]

EXTRA_OOD_QUESTIONS: list[str] = [
    "Ada lowongan kerja admin di sini nggak kak?",
    "Prediksi cuaca hujan atau panas minggu ini dong",
    "Bisa top up saldo dana atau pulsa gak min?",
    "Buatkan puisi cinta tentang senja di pantai",
    "Jadwal kereta api Jakarta ke Bandung jam berapa ya?",
]

TYPO_HEAVY_CASES: list[dict[str, str]] = [
    {
        "case_id": "TYPO-01",
        "text": "mba mw loundri bju kiloan 4kg jmput d jln mlati",
        "expected_intent": "PEMESANAN",
    },
    {
        "case_id": "TYPO-02",
        "text": "ka cucan sya nota 102 udah slesai blm",
        "expected_intent": "TANYA_STATUS",
    },
    {
        "case_id": "TYPO-03",
        "text": "brpa hrga cuci bedkover sm sprei",
        "expected_intent": "TANYA_TARIF",
    },
    {
        "case_id": "TYPO-04",
        "text": "bju sya lntur sm ilang 1 ka",
        "expected_intent": "KELUHAN",
    },
    {
        "case_id": "TYPO-05",
        "text": "mw order lundry xpress 3kg",
        "expected_intent": "PEMESANAN",
    },
    {
        "case_id": "TYPO-06",
        "text": "cucian sy udh slese blum min",
        "expected_intent": "TANYA_STATUS",
    },
    {
        "case_id": "TYPO-07",
        "text": "hrga strika aja brp perkilo",
        "expected_intent": "TANYA_TARIF",
    },
    {
        "case_id": "TYPO-08",
        "text": "kmpain min baju sy robek",
        "expected_intent": "KELUHAN",
    },
]

NEW_SLANG_CASES: list[dict[str, str]] = [
    {
        "case_id": "SLANG-01",
        "text": "bg mau nitip cucian 5 kiloan reg ambil ke kosan",
        "expected_intent": "PEMESANAN",
    },
    {
        "case_id": "SLANG-02",
        "text": "min cucianku udh kelar blm yak",
        "expected_intent": "TANYA_STATUS",
    },
    {
        "case_id": "SLANG-03",
        "text": "spil harga setrika doang per kilo dong",
        "expected_intent": "TANYA_TARIF",
    },
    {
        "case_id": "SLANG-04",
        "text": "waduh min kemeja putihku jd belang abis dicuci",
        "expected_intent": "KELUHAN",
    },
    {
        "case_id": "SLANG-05",
        "text": "kak mau order cuci kilat dong 2kg",
        "expected_intent": "PEMESANAN",
    },
    {
        "case_id": "SLANG-06",
        "text": "info pricelist cuci sepatu sm karpet min",
        "expected_intent": "TANYA_TARIF",
    },
    {
        "case_id": "SLANG-07",
        "text": "cucian yg kmrn udh bs diambil blm kak",
        "expected_intent": "TANYA_STATUS",
    },
    {
        "case_id": "SLANG-08",
        "text": "parah nih bau apek bgt hasil cuciannya",
        "expected_intent": "KELUHAN",
    },
]

INCOMPLETE_AND_INVALID_CHAT_CASES: list[dict[str, Any]] = [
    {
        "case_id": "CHAT-01",
        "label": "pesanan_tanpa_berat_dan_nama",
        "text": "Halo min mau cuci reguler jemput di Jl. Mawar No. 5",
        "expected_status": 200,
        "expect_manual_review": True,
        "expected_clothing_type": "BIASA",
    },
    {
        "case_id": "CHAT-02",
        "label": "pesanan_tanpa_nama_dan_alamat",
        "text": "Mau laundry express 4 kg",
        "expected_status": 200,
        "expect_manual_review": True,
        "expected_clothing_type": "BIASA",
    },
    {
        "case_id": "CHAT-03",
        "label": "pesanan_satuan_tanpa_berat",
        "text": "Atas nama Rina mau cuci bed cover dan selimut",
        "expected_status": 200,
        "expect_manual_review": True,
        "expected_clothing_type": "SATUAN",
        "expected_weight": 0.0,
    },
    {
        "case_id": "CHAT-04",
        "label": "pesanan_campuran_biasa_satuan",
        "text": "Nama saya Budi mau cuci baju 3 kg sama sprei satuan",
        "expected_status": 200,
        "expect_manual_review": True,
        "expected_clothing_type": "BIASA_SATUAN",
    },
    {
        "case_id": "CHAT-05",
        "label": "input_kosong",
        "text": "",
        "expected_status": 400,
    },
    {
        "case_id": "CHAT-06",
        "label": "input_whitespace_saja",
        "text": "   ",
        "expected_status": 400,
    },
    {
        "case_id": "CHAT-07",
        "label": "input_terlalu_pendek",
        "text": "hi",
        "expected_status": 400,
    },
    {
        "case_id": "CHAT-08",
        "label": "input_simbol_dan_url",
        "text": "Halo min https://example.com mau cuci reguler 5 kg!!!",
        "expected_status": 200,
        "expect_manual_review": True,
        "expected_clothing_type": "BIASA",
    },
]

CHURN_BOUNDARY_CASES: list[dict[str, Any]] = [
    {
        "case_id": "CHURN-B01",
        "label": "single_visit_baru",
        "payload": {
            "frequency": 1,
            "total_belanja_rp": 21000.0,
            "rata_belanja_rp": 21000.0,
            "total_berat_kg": 3.0,
            "rata_berat_kg": 3.0,
            "rasio_express_kilat": 0.0,
            "rasio_satuan": 0.0,
            "freq_layanan_tambahan": 0,
            "rata_jeda_hari": -1.0,
            "recency_hari": 1,
            "tenure_hari": 0,
        },
        "expected_status": 200,
    },
    {
        "case_id": "CHURN-B02",
        "label": "single_visit_lama",
        "payload": {
            "frequency": 1,
            "total_belanja_rp": 21000.0,
            "rata_belanja_rp": 21000.0,
            "total_berat_kg": 3.0,
            "rata_berat_kg": 3.0,
            "rasio_express_kilat": 0.0,
            "rasio_satuan": 0.0,
            "freq_layanan_tambahan": 0,
            "rata_jeda_hari": -1.0,
            "recency_hari": 95,
            "tenure_hari": 0,
        },
        "expected_status": 200,
        "expected_is_churn": True,
        "allowed_risk_levels": ["MEDIUM", "HIGH"],
    },
    {
        "case_id": "CHURN-B03",
        "label": "ekstrem_tidak_aktif",
        "payload": {
            "frequency": 1,
            "total_belanja_rp": 15000.0,
            "rata_belanja_rp": 15000.0,
            "total_berat_kg": 2.0,
            "rata_berat_kg": 2.0,
            "rasio_express_kilat": 0.0,
            "rasio_satuan": 0.0,
            "freq_layanan_tambahan": 0,
            "rata_jeda_hari": -1.0,
            "recency_hari": 365,
            "tenure_hari": 0,
        },
        "expected_status": 200,
        "expected_is_churn": True,
        "allowed_risk_levels": ["HIGH"],
    },
    {
        "case_id": "CHURN-B04",
        "label": "pelanggan_loyal_ekstrem",
        "payload": {
            "frequency": 50,
            "total_belanja_rp": 5000000.0,
            "rata_belanja_rp": 100000.0,
            "total_berat_kg": 300.0,
            "rata_berat_kg": 6.0,
            "rasio_express_kilat": 0.4,
            "rasio_satuan": 0.1,
            "freq_layanan_tambahan": 10,
            "rata_jeda_hari": 3.0,
            "recency_hari": 1,
            "tenure_hari": 150,
        },
        "expected_status": 200,
        "expected_is_churn": False,
        "allowed_risk_levels": ["LOW"],
    },
    {
        "case_id": "CHURN-B05",
        "label": "nilai_batas_nol",
        "payload": {
            "frequency": 1,
            "total_belanja_rp": 0.0,
            "rata_belanja_rp": 0.0,
            "total_berat_kg": 0.0,
            "rata_berat_kg": 0.0,
            "rasio_express_kilat": 0.0,
            "rasio_satuan": 0.0,
            "freq_layanan_tambahan": 0,
            "rata_jeda_hari": -1.0,
            "recency_hari": 0,
            "tenure_hari": 0,
        },
        "expected_status": 200,
    },
    {
        "case_id": "CHURN-B06",
        "label": "nilai_batas_rasio_maksimum",
        "payload": {
            "frequency": 4,
            "total_belanja_rp": 240000.0,
            "rata_belanja_rp": 60000.0,
            "total_berat_kg": 20.0,
            "rata_berat_kg": 5.0,
            "rasio_express_kilat": 1.0,
            "rasio_satuan": 1.0,
            "freq_layanan_tambahan": 4,
            "rata_jeda_hari": 12.0,
            "recency_hari": 10,
            "tenure_hari": 36,
        },
        "expected_status": 200,
    },
]

_BASE_VALID_CHURN: dict[str, Any] = {
    "frequency": 3,
    "total_belanja_rp": 180000.0,
    "rata_belanja_rp": 60000.0,
    "total_berat_kg": 15.0,
    "rata_berat_kg": 5.0,
    "rasio_express_kilat": 0.0,
    "rasio_satuan": 0.0,
    "freq_layanan_tambahan": 0,
    "rata_jeda_hari": 18.5,
    "recency_hari": 35,
    "tenure_hari": 40,
}

CHURN_INVALID_CASES: list[dict[str, Any]] = [
    {"case_id": "CHURN-I01", "label": "frequency_nol", "overrides": {"frequency": 0}},
    {"case_id": "CHURN-I02", "label": "total_belanja_negatif", "overrides": {"total_belanja_rp": -1000.0}},
    {"case_id": "CHURN-I03", "label": "total_berat_negatif", "overrides": {"total_berat_kg": -1.0}},
    {"case_id": "CHURN-I04", "label": "rasio_express_di_atas_1", "overrides": {"rasio_express_kilat": 1.5}},
    {"case_id": "CHURN-I05", "label": "rasio_satuan_negatif", "overrides": {"rasio_satuan": -0.1}},
    {"case_id": "CHURN-I06", "label": "rata_jeda_di_bawah_sentinel", "overrides": {"rata_jeda_hari": -2.0}},
    {"case_id": "CHURN-I07", "label": "recency_negatif", "overrides": {"recency_hari": -1}},
    {"case_id": "CHURN-I08", "label": "tenure_negatif", "overrides": {"tenure_hari": -5}},
]


@contextmanager
def offline_parse_chat_client() -> Iterator[TestClient]:
    """Menyediakan TestClient dengan llm_service offline deterministik (tanpa panggilan API eksternal)."""
    original_llm = parse_chat_endpoint.llm_service
    parse_chat_endpoint.llm_service = LLMService(api_key="")
    try:
        with TestClient(app) as client:
            yield client
    finally:
        parse_chat_endpoint.llm_service = original_llm


def _run_ood_cases(
    client: TestClient,
    questions: list[str],
    category: str,
    prefix: str,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for idx, text in enumerate(questions, start=1):
        normalized_text, _ = preprocessor.preprocess_pipeline(text)
        resp = client.post("/api/v1/parse-chat", json={"text": text})
        data = resp.json()
        entities = data.get("entities") or {}
        intent = data.get("intent")
        confidence = float(data.get("confidence", 0.0))
        is_fallback = bool(data.get("is_fallback", False))
        needs_manual_review = bool(entities.get("needs_manual_review", False))
        latency_ms = float(data.get("processing_time_ms", 0.0))

        passed = (
            resp.status_code == 200
            and intent == "OUT_OF_DOMAIN"
            and is_fallback is False
            and needs_manual_review is True
            and latency_ms < 2000.0
        )
        results.append(
            {
                "case_id": f"{prefix}-{idx:02d}",
                "category": category,
                "input": text,
                "normalized_text": normalized_text,
                "expected": "OUT_OF_DOMAIN",
                "actual": intent,
                "http_status": resp.status_code,
                "confidence": round(confidence, 4),
                "is_fallback": is_fallback,
                "needs_manual_review": needs_manual_review,
                "latency_ms": latency_ms,
                "passed": passed,
                "notes": entities.get("notes"),
            }
        )
    return results


def _run_intent_edge_cases(
    client: TestClient,
    cases: list[dict[str, str]],
    category: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    results: list[dict[str, Any]] = []
    gaps: list[dict[str, Any]] = []

    for item in cases:
        text = item["text"]
        expected = item["expected_intent"]
        normalized_text, _ = preprocessor.preprocess_pipeline(text)
        resp = client.post("/api/v1/parse-chat", json={"text": text})
        data = resp.json()
        entities = data.get("entities") or {}
        intent = data.get("intent")
        confidence = float(data.get("confidence", 0.0))
        is_fallback = bool(data.get("is_fallback", False))
        needs_manual_review = bool(entities.get("needs_manual_review", False))
        latency_ms = float(data.get("processing_time_ms", 0.0))

        # Catatan: is_fallback untuk PEMESANAN bisa True saat mode offline karena LLM dimatikan;
        # untuk intent non-PEMESANAN, is_fallback wajib False (menandakan intent_model.joblib aktif).
        intent_matched = resp.status_code == 200 and intent == expected
        fallback_ok = True if expected == "PEMESANAN" else (is_fallback is False)
        latency_ok = latency_ms < 2000.0
        passed = intent_matched and fallback_ok and latency_ok

        failure_reasons: list[str] = []
        if not intent_matched:
            failure_reasons.append(
                f"Gap akurasi: diharapkan {expected}, diprediksi {intent} (conf={confidence:.4f})"
            )
        if not fallback_ok:
            failure_reasons.append("Fallback aktif tak terduga pada intent non-PEMESANAN")
        if not latency_ok:
            failure_reasons.append(f"Latensi {latency_ms} ms melebihi batas 2000 ms")

        note = "Prediksi intent sesuai." if passed else "; ".join(failure_reasons) + "."
        record = {
            "case_id": item["case_id"],
            "category": category,
            "input": text,
            "normalized_text": normalized_text,
            "expected": expected,
            "actual": intent,
            "http_status": resp.status_code,
            "confidence": round(confidence, 4),
            "is_fallback": is_fallback,
            "needs_manual_review": needs_manual_review,
            "latency_ms": latency_ms,
            "passed": passed,
            "notes": note,
        }
        results.append(record)
        if not passed:
            gaps.append(
                {
                    "case_id": item["case_id"],
                    "category": category,
                    "input": text,
                    "normalized_text": normalized_text,
                    "expected_intent": expected,
                    "predicted_intent": intent,
                    "confidence": round(confidence, 4),
                    "recommendation": (
                        "Tambahkan variasi slang/typo ke app/data/slang_dict.py atau data latih di CS042-105."
                    ),
                }
            )
    return results, gaps


def _run_chat_extraction_cases(client: TestClient) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for item in INCOMPLETE_AND_INVALID_CHAT_CASES:
        text = item["text"]
        t0 = time.perf_counter()
        resp = client.post("/api/v1/parse-chat", json={"text": text})
        measured_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        data = resp.json()
        expected_status = item["expected_status"]

        if expected_status != 200:
            passed = (
                resp.status_code == expected_status
                and bool(data.get("detail"))
                and measured_latency_ms < 2000.0
            )
            results.append(
                {
                    "case_id": item["case_id"],
                    "category": "pesanan_tidak_lengkap_dan_input_invalid",
                    "label": item["label"],
                    "input": text,
                    "expected": f"HTTP {expected_status}",
                    "actual": f"HTTP {resp.status_code}",
                    "http_status": resp.status_code,
                    "confidence": None,
                    "is_fallback": None,
                    "needs_manual_review": None,
                    "latency_ms": measured_latency_ms,
                    "passed": passed,
                    "notes": data.get("detail", ""),
                }
            )
            continue

        entities = data.get("entities") or {}
        needs_manual_review = bool(entities.get("needs_manual_review", False))
        clothing_type = entities.get("clothing_type")
        est_weight = entities.get("estimated_weight_kg")
        latency_ms = float(data.get("processing_time_ms", measured_latency_ms))

        checks = [
            resp.status_code == 200,
            needs_manual_review is item["expect_manual_review"],
            latency_ms < 2000.0,
        ]
        expects_order_entities = ("expected_clothing_type" in item) or ("expected_weight" in item)
        if expects_order_entities:
            checks.append(data.get("intent") == "PEMESANAN")
        if "expected_clothing_type" in item:
            checks.append(clothing_type == item["expected_clothing_type"])
        if "expected_weight" in item:
            checks.append(est_weight == item["expected_weight"])

        expected_summary: dict[str, Any] = {
            "http_status": expected_status,
            "needs_manual_review": item["expect_manual_review"],
            "clothing_type": item.get("expected_clothing_type"),
        }
        if expects_order_entities:
            expected_summary["intent"] = "PEMESANAN"

        passed = all(checks)
        results.append(
            {
                "case_id": item["case_id"],
                "category": "pesanan_tidak_lengkap_dan_input_invalid",
                "label": item["label"],
                "input": text,
                "expected": expected_summary,
                "actual": {
                    "intent": data.get("intent"),
                    "clothing_type": clothing_type,
                    "laundry_type": entities.get("laundry_type"),
                    "estimated_weight_kg": est_weight,
                    "needs_manual_review": needs_manual_review,
                },
                "http_status": resp.status_code,
                "confidence": round(float(data.get("confidence", 0.0)), 4),
                "is_fallback": bool(data.get("is_fallback", False)),
                "needs_manual_review": needs_manual_review,
                "latency_ms": latency_ms,
                "passed": passed,
                "notes": entities.get("notes"),
            }
        )
    return results


def _run_churn_edge_cases(client: TestClient) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []

    for item in CHURN_BOUNDARY_CASES:
        t0 = time.perf_counter()
        resp = client.post("/api/v1/predict-churn", json=item["payload"])
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        data = resp.json()
        prob = data.get("churn_probability")
        is_churn = data.get("is_churn")
        risk_level = data.get("risk_level")
        is_fallback = data.get("is_fallback")

        checks = [
            resp.status_code == item["expected_status"],
            is_fallback is False,
            isinstance(prob, (int, float)) and 0.0 <= float(prob) <= 1.0,
            risk_level in ("LOW", "MEDIUM", "HIGH"),
            latency_ms < 2000.0,
        ]
        if "expected_is_churn" in item:
            checks.append(is_churn is item["expected_is_churn"])
        if "allowed_risk_levels" in item:
            checks.append(risk_level in item["allowed_risk_levels"])

        results.append(
            {
                "case_id": item["case_id"],
                "category": "churn_edge_cases",
                "label": item["label"],
                "input": item["payload"],
                "expected": {
                    "http_status": 200,
                    "is_churn": item.get("expected_is_churn"),
                    "allowed_risk_levels": item.get("allowed_risk_levels"),
                },
                "actual": {
                    "is_churn": is_churn,
                    "churn_probability": prob,
                    "risk_level": risk_level,
                },
                "http_status": resp.status_code,
                "confidence": prob,
                "is_fallback": is_fallback,
                "needs_manual_review": None,
                "latency_ms": latency_ms,
                "passed": all(checks),
                "notes": data.get("recommended_action"),
            }
        )

    for item in CHURN_INVALID_CASES:
        payload = {**_BASE_VALID_CHURN, **item["overrides"]}
        t0 = time.perf_counter()
        resp = client.post("/api/v1/predict-churn", json=payload)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        passed = resp.status_code == 422 and latency_ms < 2000.0
        results.append(
            {
                "case_id": item["case_id"],
                "category": "churn_edge_cases",
                "label": item["label"],
                "input": item["overrides"],
                "expected": "HTTP 422",
                "actual": f"HTTP {resp.status_code}",
                "http_status": resp.status_code,
                "confidence": None,
                "is_fallback": None,
                "needs_manual_review": None,
                "latency_ms": latency_ms,
                "passed": passed,
                "notes": "Validasi schema Pydantic menolak nilai di luar batas.",
            }
        )

    return results


def _summarize_category(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    passed = sum(1 for r in rows if r["passed"])
    latencies = [float(r["latency_ms"]) for r in rows if r.get("latency_ms") is not None]
    return {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "max_latency_ms": round(max(latencies), 2) if latencies else 0.0,
    }


def run_audit(output_path: str | Path | None = DEFAULT_OUTPUT_PATH) -> dict[str, Any]:
    """Menjalankan seluruh audit edge-case & 10 OOD serta menyimpan hasil JSON jika output_path diberikan."""
    with offline_parse_chat_client() as client:
        ood_official = _run_ood_cases(client, README_OOD_QUESTIONS, "ood_10_official", "OOD")
        ood_extra = _run_ood_cases(client, EXTRA_OOD_QUESTIONS, "ood_extra", "OOD-EXT")
        typo_results, typo_gaps = _run_intent_edge_cases(client, TYPO_HEAVY_CASES, "typo_berat")
        slang_results, slang_gaps = _run_intent_edge_cases(client, NEW_SLANG_CASES, "slang_baru")
        chat_extraction_results = _run_chat_extraction_cases(client)
        churn_results = _run_churn_edge_cases(client)

    categories: dict[str, list[dict[str, Any]]] = {
        "ood_10_official": ood_official,
        "ood_extra": ood_extra,
        "typo_berat": typo_results,
        "slang_baru": slang_results,
        "pesanan_tidak_lengkap_dan_input_invalid": chat_extraction_results,
        "churn_edge_cases": churn_results,
    }
    all_rows = [row for rows in categories.values() for row in rows]
    ood_gaps = [
        {
            "case_id": row["case_id"],
            "category": row["category"],
            "input": row["input"],
            "normalized_text": row["normalized_text"],
            "expected_intent": row["expected"],
            "predicted_intent": row["actual"],
            "confidence": row["confidence"],
            "recommendation": (
                "Evaluasi confidence_threshold (0.35) atau perluas sampel OOD topik non-layanan di CS042-105."
            ),
        }
        for row in ood_official + ood_extra
        if not row["passed"]
    ]
    gaps = ood_gaps + typo_gaps + slang_gaps
    latencies = [float(r["latency_ms"]) for r in all_rows if r.get("latency_ms") is not None]

    report: dict[str, Any] = {
        "issue": "CS042-94",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": "offline_deterministic",
        "mode_notes": (
            "Audit offline deterministik: ekstraksi PEMESANAN berjalan pada "
            "regex_order_extraction_fallback (is_fallback=True, termasuk bobot default 3.0 kg pada CHAT-01); "
            "guardrail LLM diuji terpisah pada tests/test_llm_service.py."
        ),
        "summary": {
            "total_cases": len(all_rows),
            "total_passed": sum(1 for r in all_rows if r["passed"]),
            "total_failed": sum(1 for r in all_rows if not r["passed"]),
            "ood_10_official_passed": sum(1 for r in ood_official if r["passed"]),
            "ood_10_official_total": len(ood_official),
            "max_latency_ms": round(max(latencies), 2) if latencies else 0.0,
            "by_category": {name: _summarize_category(rows) for name, rows in categories.items()},
        },
        "gaps_for_cs042_105": gaps,
        "results": categories,
    }

    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    return report


def _print_summary(report: dict[str, Any]) -> None:
    summary = report["summary"]
    print("=== AUDIT EDGE-CASE & 10 OOD (CS042-94) ===")
    print(
        f"Total: {summary['total_passed']}/{summary['total_cases']} lulus | "
        f"OOD Resmi README: {summary['ood_10_official_passed']}/{summary['ood_10_official_total']} | "
        f"Max Latency: {summary['max_latency_ms']} ms"
    )
    print("\nRingkasan per Kategori:")
    for name, stats in summary["by_category"].items():
        print(
            f"  - {name}: {stats['passed']}/{stats['total']} "
            f"({stats['pass_rate'] * 100:.1f}%), max_latency={stats['max_latency_ms']} ms"
        )

    gaps = report["gaps_for_cs042_105"]
    if gaps:
        print(f"\nTemuan Celah Akurasi untuk CS042-105 ({len(gaps)} kasus):")
        for gap in gaps:
            print(
                f"  - [{gap['case_id']}] '{gap['input']}' -> "
                f"expected={gap['expected_intent']}, predicted={gap['predicted_intent']} "
                f"(conf={gap['confidence']})"
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit edge-case model Intent NLP, ekstraksi chat, Customer Churn, dan 10 pertanyaan OOD."
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_OUTPUT_PATH),
        help="Path file JSON output laporan audit.",
    )
    args = parser.parse_args()

    report = run_audit(output_path=args.output)
    _print_summary(report)


if __name__ == "__main__":
    main()
