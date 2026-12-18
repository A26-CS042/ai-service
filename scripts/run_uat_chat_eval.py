"""Skrip pengujian UAT baseline contoh chat asli pelanggan JB Laundry (CS042-100).

Menjalankan evaluasi ketepatan klasifikasi intent dan ekstraksi entitas terhadap
19 pesan pelanggan asli (teranonimisasi / Zero PII) dari 11 screenshot WhatsApp UAT,
baik secara offline deterministik (lokal `intent_model.joblib` + fallback) maupun
opsional terhadap endpoint produksi cloud (`/api/v1/parse-chat` dengan LLM aktif),
lalu menyimpan laporan JSON ke `artifacts/uat_chat_eval_report.json`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import statistics
import sys
import time
from typing import Any

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.data.slang_dict import SLANG_DICT
from app.services.intent_classifier import intent_service
from app.services.preprocessor import preprocessor
from scripts.run_edge_case_audit import offline_parse_chat_client

DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "artifacts" / "uat_chat_eval_report.json"

UAT_REAL_CHAT_CASES: list[dict[str, Any]] = [
    {
        "case_id": "UAT-01",
        "source_chat": "chat_01",
        "text": "Pagi pak boss, maaf laundry saya titip di pos ya, makasih",
        "expected_intent": "PEMESANAN",
        "expected_entities": {
            "customer_name": None,
            "pickup_address_hint": "pos",
            "clothing_type": "BIASA",
            "laundry_type": None,
            "estimated_weight_kg": None,
            "needs_manual_review": True,
            "notes_keywords": ["pos"],
        },
        "slang_observed": ["makasih"],
    },
    {
        "case_id": "UAT-02A",
        "source_chat": "chat_02",
        "text": (
            "pak ka Rina mw laundry lagi, nnti tolong sklian ambil ya pak, "
            "kantongnya ad di dpan pintu rumah.. minta yg ekspress pak trus bon nya "
            "foto kirim ke aku ya pak. dan itu udh di pisahin sma ka Rina baju warna "
            "gelap dan terang.. trus baju yang putih2 tolong di gantung semua termasuk kemeja ya pak"
        ),
        "expected_intent": "PEMESANAN",
        "expected_entities": {
            "customer_name": "Rina",
            "pickup_address_hint": "depan pintu rumah",
            "clothing_type": "BIASA",
            "laundry_type": "EXPRESS",
            "estimated_weight_kg": None,
            "needs_manual_review": True,
            "notes_keywords": ["pisah", "gantung", "kemeja", ("bon", "nota")],
        },
        "slang_observed": [
            "mw",
            "nnti",
            "sklian",
            "ad",
            "dpan",
            "yg",
            "ekspress",
            "trus",
            "bon",
            "udh",
            "sma",
            "putih2",
        ],
    },
    {
        "case_id": "UAT-02B",
        "source_chat": "chat_02",
        "text": "malam pak, udh di ambil pak?",
        "expected_intent": "TANYA_STATUS",
        "expected_entities": {"needs_manual_review": True},
        "slang_observed": ["udh"],
    },
    {
        "case_id": "UAT-03A",
        "source_chat": "chat_03",
        "text": (
            "Pak dengan Jb laundry? Saya Dina, mau laundry sore ini bisa ga yah Pak? "
            "Sama tempat nya dengan Sari"
        ),
        "expected_intent": "PEMESANAN",
        "expected_entities": {
            "customer_name": "Dina",
            "pickup_address_hint": None,
            "clothing_type": "BIASA",
            "laundry_type": None,
            "estimated_weight_kg": None,
            "needs_manual_review": True,
            "notes_keywords": ["sari"],
        },
        "slang_observed": ["ga", "yah"],
    },
    {
        "case_id": "UAT-03B",
        "source_chat": "chat_03",
        "text": (
            "Tas merah dan hijau : Dina. Tas hitam : Rudi. Tas kuning : Sari. "
            "Ini yah Pak detail nya, thank you"
        ),
        "expected_intent": "PEMESANAN",
        "expected_entities": {
            "customer_name": None,
            "pickup_address_hint": None,
            "clothing_type": "BIASA",
            "laundry_type": None,
            "estimated_weight_kg": None,
            "needs_manual_review": True,
            "notes_keywords": ["tas", "merah", "hitam", "kuning"],
        },
        "slang_observed": ["yah"],
    },
    {
        "case_id": "UAT-04",
        "source_chat": "chat_04",
        "text": (
            "Halo mas, saya mau laundry ya mas, ini tak titipin di pos satpam Komplek Melati 2 "
            "ya mas. Budi - Komplek Melati 2. yang tas ikea biru ya mas"
        ),
        "expected_intent": "PEMESANAN",
        "expected_entities": {
            "customer_name": "Budi",
            "pickup_address_hint": "pos satpam Komplek Melati 2",
            "clothing_type": "BIASA",
            "laundry_type": None,
            "estimated_weight_kg": None,
            "needs_manual_review": True,
            "notes_keywords": ["tas", "ikea", "biru"],
        },
        "slang_observed": ["tak", "titipin"],
    },
    {
        "case_id": "UAT-05A",
        "source_chat": "chat_05",
        "text": (
            "Punten pak baru transfer. Oiya pak sekalian mau info di cucian nanti ada "
            "baju putih di plastik mau dicuci terpisah ya pak"
        ),
        "expected_intent": "PEMESANAN",
        "expected_entities": {
            "customer_name": None,
            "pickup_address_hint": None,
            "clothing_type": "BIASA",
            "laundry_type": None,
            "estimated_weight_kg": None,
            "needs_manual_review": True,
            "notes_keywords": ["baju putih", "plastik", ("pisah", "terpisah")],
        },
        "slang_observed": ["punten", "oiya"],
    },
    {
        "case_id": "UAT-05B",
        "source_chat": "chat_05",
        "text": (
            "Ini kmrn ada cucian rok yang ada lipetan2nya gitu. Terus kmrn disetrikanya "
            "sampai lipetannya ilang. Nanti mah yg tipe kaya begini disetrikanya sesuai "
            "lipetannya ya pak. Atau kalau susah mah gausah disetrika pak"
        ),
        "expected_intent": "KELUHAN",
        "expected_entities": {"needs_manual_review": True},
        "slang_observed": ["kmrn", "lipetan2nya", "ilang", "mah", "yg", "kaya", "gausah"],
    },
    {
        "case_id": "UAT-06",
        "source_chat": "chat_06",
        "text": (
            "Pak izin ad loundry tas kecil coklat itu pnya sy dan tlg pak ad krudung 3 "
            "dlm plastik putih tlg cuci pisah ya pak jgn campur baju2. Trmksh pak"
        ),
        "expected_intent": "PEMESANAN",
        "expected_entities": {
            "customer_name": None,
            "pickup_address_hint": None,
            "clothing_type": "BIASA",
            "laundry_type": None,
            "estimated_weight_kg": None,
            "needs_manual_review": True,
            "notes_keywords": ["tas", ("coklat", "cokelat"), ("kerudung", "krudung"), "pisah"],
        },
        "slang_observed": ["ad", "loundry", "pnya", "sy", "tlg", "krudung", "dlm", "jgn", "baju2", "trmksh"],
    },
    {
        "case_id": "UAT-07",
        "source_chat": "chat_07",
        "text": "pak saya yg regular aja, sama ditasnya ada sprei + 2 sarung bantal + 1 sarung guling",
        "expected_intent": "PEMESANAN",
        "expected_entities": {
            "customer_name": None,
            "pickup_address_hint": None,
            "clothing_type": "BIASA_SATUAN",
            "laundry_type": "REGULER",
            "estimated_weight_kg": None,
            "needs_manual_review": True,
            "notes_keywords": ["sprei", "bantal", "guling"],
        },
        "slang_observed": ["yg", "regular", "ditasnya"],
    },
    {
        "case_id": "UAT-08A",
        "source_chat": "chat_08",
        "text": "Pagi pak, Saya ada taro 2 tas itu ya pak untuk di londry. Makasih",
        "expected_intent": "PEMESANAN",
        "expected_entities": {
            "customer_name": None,
            "pickup_address_hint": None,
            "clothing_type": "BIASA",
            "laundry_type": None,
            "estimated_weight_kg": None,
            "needs_manual_review": True,
            "notes_keywords": ["2 tas"],
        },
        "slang_observed": ["taro", "londry", "makasih"],
    },
    {
        "case_id": "UAT-08B",
        "source_chat": "chat_08",
        "text": "Pak yg tas bedcover ada juga kan ya?",
        "expected_intent": "TANYA_STATUS",
        "expected_entities": {"needs_manual_review": True},
        "slang_observed": ["yg"],
    },
    {
        "case_id": "UAT-09A",
        "source_chat": "chat_09",
        "text": "Pak bisa laundry hari ini?",
        "expected_intent": "PEMESANAN",
        "expected_entities": {
            "customer_name": None,
            "pickup_address_hint": None,
            "clothing_type": "BIASA",
            "laundry_type": None,
            "estimated_weight_kg": None,
            "needs_manual_review": True,
        },
        "slang_observed": [],
    },
    {
        "case_id": "UAT-09B",
        "source_chat": "chat_09",
        "text": "Jadi senin jam 6 pagi isa nda ya pak, soale saya mau ke luar kota",
        "expected_intent": "TANYA_STATUS",
        "expected_entities": {"needs_manual_review": True},
        "slang_observed": ["isa", "nda", "soale"],
    },
    {
        "case_id": "UAT-09C",
        "source_chat": "chat_09",
        "text": "Ekspress berapa pak",
        "expected_intent": "TANYA_TARIF",
        "expected_entities": {"needs_manual_review": True},
        "slang_observed": ["ekspress"],
    },
    {
        "case_id": "UAT-10A1",
        "source_chat": "chat_10",
        "text": 'Pagi Pak, mau tanya tagihan punya Andi sama Wati jadi berapa yah masing"?',
        "expected_intent": "TANYA_TARIF",
        "expected_entities": {"needs_manual_review": True},
        "slang_observed": ["yah"],
    },
    {
        "case_id": "UAT-10A2",
        "source_chat": "chat_10",
        "text": "Sama mau tanya Pak, bisa diantar kapan yah? Terima kasih",
        "expected_intent": "TANYA_STATUS",
        "expected_entities": {"needs_manual_review": True},
        "slang_observed": ["yah"],
    },
    {
        "case_id": "UAT-10B",
        "source_chat": "chat_10",
        "text": "Malam Pak, tagihan nya dibayar tf kemana yah? Makasi Pak",
        "expected_intent": "TANYA_TARIF",
        "expected_entities": {"needs_manual_review": True},
        "slang_observed": ["tf", "yah", "makasi"],
    },
    {
        "case_id": "UAT-11",
        "source_chat": "chat_11",
        "text": (
            "Sore pak, pak maaf dari kemaren saya tidak enak badan jadi lupa. "
            "Bapak bisa antar loundry jam berapa ya, terus apakah boleh sekalian nitip "
            "tarok kan bulan ini udah bukan bapak. Kalo gak bisa gpp pak"
        ),
        "expected_intent": "TANYA_STATUS",
        "expected_entities": {"needs_manual_review": True},
        "slang_observed": ["kemaren", "loundry", "nitip", "tarok", "udah", "kalo", "gak", "gpp"],
    },
]

_FALLBACK_NOTES_PLACEHOLDER = "dihasilkan oleh fallback parser darurat."


_GENERIC_ADDRESS_TOKENS = frozenset(
    {
        "pos",
        "satpam",
        "security",
        "komplek",
        "kompleks",
        "perum",
        "perumahan",
        "jl",
        "jalan",
        "gang",
        "gg",
        "blok",
        "no",
        "nomor",
        "rt",
        "rw",
        "depan",
        "belakang",
        "samping",
        "seberang",
        "dekat",
        "di",
    }
)


def _is_empty_value(value: Any) -> bool:
    """Cek apakah nilai field entitas kosong (None atau string kosong/spasi)."""
    return value is None or (isinstance(value, str) and not value.strip())


def _tokenize_address(text: str) -> list[str]:
    """Ekstrak token alfanumerik alamat (pertahankan angka satuan seperti nomor komplek)."""
    return [tok for tok in re.findall(r"[a-z0-9]+", text.lower()) if len(tok) >= 2 or tok.isdigit()]


def _matches_notes_group(actual_notes: str, group: str | tuple[str, ...] | list[str]) -> bool:
    """Cek kecocokan satu kelompok instruksi wajib (mendukung variasi ejaan di dalam kelompok)."""
    if isinstance(group, str):
        return group.lower() in actual_notes
    return any(alt.lower() in actual_notes for alt in group)


def _audit_entities(
    expected_entities: dict[str, Any],
    actual_entities: dict[str, Any],
    expected_intent: str,
    predicted_intent: str,
) -> dict[str, Any]:
    """Audit kesesuaian entitas hasil ekstraksi terhadap ekspektasi chat pelanggan asli."""
    needs_manual_review_ok = actual_entities.get("needs_manual_review") is True
    audit: dict[str, Any] = {
        "needs_manual_review_ok": needs_manual_review_ok,
        "order_extracted": None,
        "honest_null_weight_ok": None,
        "satuan_zero_weight_ok": None,
        "pickup_address_captured": None,
        "honest_null_pickup_address_ok": None,
        "laundry_type_ok": None,
        "honest_null_laundry_type_ok": None,
        "clothing_type_ok": None,
        "customer_name_ok": None,
        "honest_null_customer_name_ok": None,
        "notes_captured": None,
    }
    if expected_intent != "PEMESANAN":
        return audit

    order_extracted = predicted_intent == "PEMESANAN"
    audit["order_extracted"] = order_extracted
    if not order_extracted:
        return audit

    if "estimated_weight_kg" in expected_entities and expected_entities.get("estimated_weight_kg") is None:
        actual_weight = actual_entities.get("estimated_weight_kg")
        if actual_entities.get("clothing_type") == "SATUAN":
            audit["satuan_zero_weight_ok"] = (
                not isinstance(actual_weight, bool) and actual_weight == 0.0
            )
        else:
            audit["honest_null_weight_ok"] = actual_weight is None

    if "pickup_address_hint" in expected_entities:
        addr_hint = expected_entities.get("pickup_address_hint")
        if addr_hint is None:
            audit["honest_null_pickup_address_ok"] = _is_empty_value(
                actual_entities.get("pickup_address")
            )
        else:
            actual_addr_tokens = set(_tokenize_address(actual_entities.get("pickup_address") or ""))
            hint_tokens = _tokenize_address(addr_hint)
            specific_tokens = [tok for tok in hint_tokens if tok not in _GENERIC_ADDRESS_TOKENS]
            required_tokens = specific_tokens if specific_tokens else hint_tokens
            audit["pickup_address_captured"] = bool(required_tokens) and all(
                tok in actual_addr_tokens for tok in required_tokens
            )

    if "laundry_type" in expected_entities:
        expected_laundry_type = expected_entities.get("laundry_type")
        if expected_laundry_type is None:
            audit["honest_null_laundry_type_ok"] = _is_empty_value(
                actual_entities.get("laundry_type")
            )
        else:
            audit["laundry_type_ok"] = actual_entities.get("laundry_type") == expected_laundry_type

    expected_clothing_type = expected_entities.get("clothing_type")
    if expected_clothing_type:
        audit["clothing_type_ok"] = actual_entities.get("clothing_type") == expected_clothing_type

    if "customer_name" in expected_entities:
        expected_name = expected_entities.get("customer_name")
        if expected_name is None:
            audit["honest_null_customer_name_ok"] = _is_empty_value(
                actual_entities.get("customer_name")
            )
        else:
            actual_name = (actual_entities.get("customer_name") or "").lower()
            audit["customer_name_ok"] = expected_name.lower() in actual_name

    notes_keywords = expected_entities.get("notes_keywords")
    if notes_keywords:
        actual_notes = (actual_entities.get("notes") or "").strip().lower()
        is_placeholder = actual_notes == _FALLBACK_NOTES_PLACEHOLDER
        audit["notes_captured"] = (
            bool(actual_notes)
            and not is_placeholder
            and all(_matches_notes_group(actual_notes, group) for group in notes_keywords)
        )

    return audit


def _summarize_by_intent(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Hitung akurasi per kelas intent target."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["expected_intent"], []).append(row)

    summary: dict[str, Any] = {}
    for intent_name, items in grouped.items():
        correct = sum(1 for item in items if item["intent_correct"])
        total = len(items)
        summary[intent_name] = {
            "total": total,
            "correct": correct,
            "accuracy": round(correct / total, 4) if total else 0.0,
        }
    return summary


def _summarize_entities(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Ringkas metrik kualitas ekstraksi entitas pada seluruh kasus UAT."""
    order_rows = [r for r in rows if r["expected_intent"] == "PEMESANAN"]
    extracted_orders = [r for r in order_rows if r["entity_audit"]["order_extracted"]]

    def _ratio(field: str, subset: list[dict[str, Any]]) -> dict[str, Any]:
        applicable = [r for r in subset if r["entity_audit"].get(field) is not None]
        passed = sum(1 for r in applicable if r["entity_audit"][field] is True)
        total = len(applicable)
        return {
            "passed": passed,
            "total": total,
            "rate": round(passed / total, 4) if total else 0.0,
        }

    return {
        "needs_manual_review_all": {
            "passed": sum(1 for r in rows if r["entity_audit"]["needs_manual_review_ok"]),
            "total": len(rows),
        },
        "orders_triggered_extraction": {
            "passed": len(extracted_orders),
            "total": len(order_rows),
        },
        "honest_null_weight_on_extracted": _ratio("honest_null_weight_ok", extracted_orders),
        "satuan_zero_weight_on_extracted": _ratio("satuan_zero_weight_ok", extracted_orders),
        "pickup_address_captured_on_extracted": _ratio("pickup_address_captured", extracted_orders),
        "honest_null_pickup_address_on_extracted": _ratio(
            "honest_null_pickup_address_ok", extracted_orders
        ),
        "laundry_type_ok_on_extracted": _ratio("laundry_type_ok", extracted_orders),
        "honest_null_laundry_type_on_extracted": _ratio(
            "honest_null_laundry_type_ok", extracted_orders
        ),
        "clothing_type_ok_on_extracted": _ratio("clothing_type_ok", extracted_orders),
        "customer_name_ok_on_extracted": _ratio("customer_name_ok", extracted_orders),
        "honest_null_customer_name_on_extracted": _ratio(
            "honest_null_customer_name_ok", extracted_orders
        ),
        "notes_captured_on_extracted": _ratio("notes_captured", extracted_orders),
    }


def evaluate_offline() -> dict[str, Any]:
    """Jalankan evaluasi UAT baseline secara offline deterministik."""
    results: list[dict[str, Any]] = []
    with offline_parse_chat_client() as client:
        for case in UAT_REAL_CHAT_CASES:
            text = case["text"]
            expected_intent = case["expected_intent"]
            normalized_text, _ = preprocessor.preprocess_pipeline(text)
            unc = intent_service.predict_with_uncertainty(text)

            t0 = time.perf_counter()
            resp = client.post("/api/v1/parse-chat", json={"text": text})
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            data = resp.json()

            predicted_intent = data.get("intent")
            confidence = round(float(data.get("confidence", 0.0)), 4)
            entities = data.get("entities") or {}
            is_fallback = bool(data.get("is_fallback", False))
            latency_ms = float(data.get("processing_time_ms", wall_ms))

            raw_top_intent = unc.top_intent.value
            raw_top_confidence = round(float(unc.confidence), 4)
            ood_probability = round(float(unc.probabilities.get("OUT_OF_DOMAIN", 0.0)), 4)
            intent_correct = resp.status_code == 200 and predicted_intent == expected_intent
            killed_by_threshold = (
                raw_top_intent == expected_intent and predicted_intent == "OUT_OF_DOMAIN"
            )
            normalized_tokens = set(normalized_text.split())
            unmapped_slang_tokens = sorted(
                {
                    tok
                    for tok in case["slang_observed"]
                    if tok.lower() not in SLANG_DICT
                    and preprocessor.preprocess(tok) == tok.lower()
                    and tok.lower() in normalized_tokens
                }
            )
            entity_audit = _audit_entities(
                expected_entities=case["expected_entities"],
                actual_entities=entities,
                expected_intent=expected_intent,
                predicted_intent=str(predicted_intent),
            )

            results.append(
                {
                    "case_id": case["case_id"],
                    "source_chat": case["source_chat"],
                    "text": text,
                    "normalized_text": normalized_text,
                    "expected_intent": expected_intent,
                    "http_status": resp.status_code,
                    "predicted_intent": predicted_intent,
                    "confidence": confidence,
                    "intent_correct": intent_correct,
                    "raw_top_intent": raw_top_intent,
                    "raw_top_confidence": raw_top_confidence,
                    "ood_probability": ood_probability,
                    "udril_zone": unc.zone.value,
                    "probabilities": unc.probabilities,
                    "killed_by_threshold": killed_by_threshold,
                    "slang_observed": case["slang_observed"],
                    "unmapped_slang_tokens": unmapped_slang_tokens,
                    "is_fallback": is_fallback,
                    "entities": entities,
                    "entity_audit": entity_audit,
                    "processing_time_ms": latency_ms,
                    "wall_latency_ms": wall_ms,
                }
            )

    total = len(results)
    intent_correct_count = sum(1 for r in results if r["intent_correct"])
    raw_argmax_correct = sum(1 for r in results if r["raw_top_intent"] == r["expected_intent"])
    threshold_false_ood_count = sum(1 for r in results if r["killed_by_threshold"])
    latencies = [float(r["processing_time_ms"]) for r in results]

    return {
        "mode": "offline_deterministic",
        "summary": {
            "total_cases": total,
            "http_200_count": sum(1 for r in results if r["http_status"] == 200),
            "intent_correct": intent_correct_count,
            "intent_accuracy": round(intent_correct_count / total, 4) if total else 0.0,
            "raw_argmax_correct": raw_argmax_correct,
            "raw_argmax_accuracy": round(raw_argmax_correct / total, 4) if total else 0.0,
            "threshold_false_ood_count": threshold_false_ood_count,
            "by_intent_class": _summarize_by_intent(results),
            "entity_summary": _summarize_entities(results),
            "max_latency_ms": round(max(latencies), 2) if latencies else 0.0,
            "mean_latency_ms": round(statistics.mean(latencies), 2) if latencies else 0.0,
        },
        "results": results,
    }


def _warmup_health(client: httpx.Client, base_url: str, health_timeout_s: float) -> dict[str, Any]:
    """Pastikan layanan cloud aktif dan seluruh bobot model termuat sebelum uji UAT."""
    deadline = time.monotonic() + health_timeout_s
    last_error: str | None = None

    for attempt in range(1, 4):
        remaining = max(5.0, deadline - time.monotonic())
        try:
            resp = client.get(f"{base_url}/health", timeout=remaining)
            if resp.status_code == 200:
                payload = resp.json()
                return {
                    "health_ok": True,
                    "health_status_code": resp.status_code,
                    "models_loaded": payload.get("models") or {},
                    "attempts": attempt,
                }
            last_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
        except Exception as exc:
            last_error = str(exc)

        if attempt < 3 and time.monotonic() < deadline:
            time.sleep(2.0)

    return {
        "health_ok": False,
        "health_status_code": None,
        "models_loaded": {},
        "error": last_error or "Health check gagal",
    }


def evaluate_live_cloud(
    live_url: str,
    timeout_s: float = 30.0,
    health_timeout_s: float = 90.0,
) -> dict[str, Any]:
    """Jalankan evaluasi end-to-end UAT pada endpoint produksi Render dengan LLM aktif."""
    base_url = live_url.rstrip("/")
    results: list[dict[str, Any]] = []

    with httpx.Client(timeout=timeout_s) as client:
        health_info = _warmup_health(client, base_url, health_timeout_s=health_timeout_s)
        if not health_info["health_ok"]:
            raise RuntimeError(f"Layanan cloud tidak sehat di {base_url}: {health_info.get('error')}")

        for idx, case in enumerate(UAT_REAL_CHAT_CASES):
            text = case["text"]
            expected_intent = case["expected_intent"]
            data: dict[str, Any] = {}
            resp_status = 0
            wall_ms = 0.0
            last_err: str | None = None

            for attempt in range(2):
                t0 = time.perf_counter()
                try:
                    resp = client.post(
                        f"{base_url}/api/v1/parse-chat",
                        json={"text": text},
                        timeout=timeout_s,
                    )
                    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    resp_status = resp.status_code
                    if resp_status in (429, 502, 503) and attempt == 0:
                        time.sleep(2.0)
                        continue
                    data = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
                    break
                except Exception as exc:
                    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    last_err = str(exc)
                    if attempt == 0:
                        time.sleep(2.0)

            predicted_intent = data.get("intent")
            confidence = round(float(data.get("confidence", 0.0)), 4) if data else 0.0
            entities = data.get("entities") or {}
            is_fallback = bool(data.get("is_fallback", False)) if data else True
            latency_ms = float(data.get("processing_time_ms", wall_ms)) if data else wall_ms
            intent_correct = resp_status == 200 and predicted_intent == expected_intent
            entity_audit = _audit_entities(
                expected_entities=case["expected_entities"],
                actual_entities=entities,
                expected_intent=expected_intent,
                predicted_intent=str(predicted_intent),
            )

            record: dict[str, Any] = {
                "case_id": case["case_id"],
                "source_chat": case["source_chat"],
                "text": text,
                "expected_intent": expected_intent,
                "http_status": resp_status,
                "predicted_intent": predicted_intent,
                "confidence": confidence,
                "intent_correct": intent_correct,
                "is_fallback": is_fallback,
                "entities": entities,
                "entity_audit": entity_audit,
                "processing_time_ms": latency_ms,
                "wall_latency_ms": wall_ms,
            }
            if last_err and resp_status != 200:
                record["error"] = last_err
            results.append(record)

            if idx < len(UAT_REAL_CHAT_CASES) - 1:
                time.sleep(0.3)

    total = len(results)
    intent_correct_count = sum(1 for r in results if r["intent_correct"])
    predicted_orders = [r for r in results if r["predicted_intent"] == "PEMESANAN"]
    llm_non_fallback_orders = sum(1 for r in predicted_orders if r["is_fallback"] is False)
    latencies = [float(r["processing_time_ms"]) for r in results]
    wall_latencies = [float(r["wall_latency_ms"]) for r in results]

    return {
        "mode": "live_cloud",
        "base_url": base_url,
        "health": health_info,
        "summary": {
            "total_cases": total,
            "http_200_count": sum(1 for r in results if r["http_status"] == 200),
            "intent_correct": intent_correct_count,
            "intent_accuracy": round(intent_correct_count / total, 4) if total else 0.0,
            "predicted_orders_count": len(predicted_orders),
            "llm_non_fallback_orders": llm_non_fallback_orders,
            "by_intent_class": _summarize_by_intent(results),
            "entity_summary": _summarize_entities(results),
            "max_processing_time_ms": round(max(latencies), 2) if latencies else 0.0,
            "mean_processing_time_ms": round(statistics.mean(latencies), 2) if latencies else 0.0,
            "max_wall_latency_ms": round(max(wall_latencies), 2) if wall_latencies else 0.0,
        },
        "results": results,
    }


def build_gaps_summary(
    offline_eval: dict[str, Any],
    live_eval: dict[str, Any] | None,
) -> dict[str, Any]:
    """Rangkum seluruh celah akurasi UAT sebagai bahan tindak lanjut CS042-105."""
    offline_rows = offline_eval["results"]

    threshold_false_ood_cases = [
        {
            "case_id": r["case_id"],
            "expected_intent": r["expected_intent"],
            "predicted_intent": r["predicted_intent"],
            "raw_top_confidence": r["raw_top_confidence"],
            "ood_probability": r["ood_probability"],
            "text": r["text"],
        }
        for r in offline_rows
        if r["killed_by_threshold"]
    ]

    unmapped_slang_and_typos = sorted(
        {tok for r in offline_rows for tok in r["unmapped_slang_tokens"]}
    )

    intent_misclassifications = []
    for r in offline_rows:
        if r["intent_correct"]:
            continue
        reason = "threshold_false_ood" if r["killed_by_threshold"] else "domain_shift_or_slang"
        intent_misclassifications.append(
            {
                "case_id": r["case_id"],
                "expected_intent": r["expected_intent"],
                "predicted_intent": r["predicted_intent"],
                "raw_top_intent": r["raw_top_intent"],
                "raw_top_confidence": r["raw_top_confidence"],
                "ood_probability": r["ood_probability"],
                "reason": reason,
                "text": r["text"],
            }
        )

    offline_entity_gaps = [
        {
            "case_id": r["case_id"],
            "predicted_intent": r["predicted_intent"],
            "missed_fields": [
                k for k, v in r["entity_audit"].items() if v is False
            ],
            "entities": r["entities"],
        }
        for r in offline_rows
        if r["expected_intent"] == "PEMESANAN"
        and any(v is False for v in r["entity_audit"].values())
    ]

    live_entity_gaps = None
    if live_eval is not None:
        live_entity_gaps = [
            {
                "case_id": r["case_id"],
                "predicted_intent": r["predicted_intent"],
                "is_fallback": r["is_fallback"],
                "missed_fields": [
                    k for k, v in r["entity_audit"].items() if v is False
                ],
                "entities": r["entities"],
            }
            for r in live_eval["results"]
            if r["expected_intent"] == "PEMESANAN"
            and any(v is False for v in r["entity_audit"].values())
        ]

    return {
        "threshold_false_ood_cases": threshold_false_ood_cases,
        "unmapped_slang_and_typos": unmapped_slang_and_typos,
        "intent_misclassifications": intent_misclassifications,
        "entity_extraction_gaps": {
            "offline_regex_fallback": offline_entity_gaps,
            "live_cloud_llm": live_entity_gaps,
        },
    }


def _build_before_vs_after(
    baseline_report_path: str | Path,
    current_offline: dict[str, Any],
    current_gaps: dict[str, Any],
) -> dict[str, Any]:
    """Bandingkan metrik UAT sebelum (CS042-100) vs sesudah perbaikan (CS042-105)."""
    baseline_data = json.loads(Path(baseline_report_path).read_text(encoding="utf-8"))
    base_off = baseline_data["offline_baseline"]["summary"]
    base_gaps = baseline_data["gaps_for_cs042_105"]
    cur_off = current_offline["summary"]

    return {
        "baseline_issue": baseline_data.get("issue", "CS042-100"),
        "baseline_generated_at": baseline_data.get("generated_at"),
        "baseline_intent_correct": base_off["intent_correct"],
        "current_intent_correct": cur_off["intent_correct"],
        "baseline_intent_accuracy": base_off["intent_accuracy"],
        "current_intent_accuracy": cur_off["intent_accuracy"],
        "delta_intent_accuracy": round(
            cur_off["intent_accuracy"] - base_off["intent_accuracy"], 4
        ),
        "baseline_threshold_false_ood": base_off["threshold_false_ood_count"],
        "current_threshold_false_ood": cur_off["threshold_false_ood_count"],
        "baseline_unmapped_slang_count": len(base_gaps["unmapped_slang_and_typos"]),
        "current_unmapped_slang_count": len(current_gaps["unmapped_slang_and_typos"]),
        "baseline_offline_entity_summary": base_off["entity_summary"],
        "current_offline_entity_summary": cur_off["entity_summary"],
    }


def run_uat_evaluation(
    output_path: str | Path | None = DEFAULT_OUTPUT_PATH,
    live_url: str | None = None,
    baseline_report_path: str | Path | None = None,
) -> dict[str, Any]:
    """Jalankan evaluasi UAT lengkap (offline + live cloud opsional) dan simpan laporan JSON."""
    offline_eval = evaluate_offline()
    live_eval = evaluate_live_cloud(live_url) if live_url else None
    gaps = build_gaps_summary(offline_eval, live_eval)

    report: dict[str, Any] = {
        "issue": "CS042-105" if baseline_report_path else "CS042-100",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_screenshots_count": len({c["source_chat"] for c in UAT_REAL_CHAT_CASES}),
        "total_cases": len(UAT_REAL_CHAT_CASES),
        "anonymization_policy": "Zero PII (pseudonymized names and residential locations)",
        "offline_baseline": offline_eval,
        "live_cloud_baseline": live_eval,
        "gaps_for_cs042_105": gaps,
    }
    if baseline_report_path is not None:
        report["before_vs_after"] = _build_before_vs_after(
            baseline_report_path=baseline_report_path,
            current_offline=offline_eval,
            current_gaps=gaps,
        )

    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    return report


def _print_summary(report: dict[str, Any]) -> None:
    off = report["offline_baseline"]["summary"]
    gaps = report["gaps_for_cs042_105"]
    print("=== EVALUASI CHAT ASLI UAT JB LAUNDRY (CS042-100) ===")
    print(
        f"Offline Intent Accuracy : {off['intent_correct']}/{off['total_cases']} "
        f"({off['intent_accuracy'] * 100:.1f}%) | Raw Argmax: "
        f"{off['raw_argmax_correct']}/{off['total_cases']} ({off['raw_argmax_accuracy'] * 100:.1f}%) | "
        f"False OOD Threshold: {off['threshold_false_ood_count']}"
    )
    print(
        f"Offline Latency         : mean={off['mean_latency_ms']} ms, max={off['max_latency_ms']} ms"
    )
    print(f"Unmapped Slang/Typos    : {len(gaps['unmapped_slang_and_typos'])} token(s) -> {gaps['unmapped_slang_and_typos']}")

    bva = report.get("before_vs_after")
    if bva:
        print(
            f"Before vs After         : {bva['baseline_intent_correct']}/19 ({bva['baseline_intent_accuracy']*100:.1f}%) -> "
            f"{bva['current_intent_correct']}/19 ({bva['current_intent_accuracy']*100:.1f}%) | "
            f"False OOD: {bva['baseline_threshold_false_ood']} -> {bva['current_threshold_false_ood']} | "
            f"Unmapped Slang: {bva['baseline_unmapped_slang_count']} -> {bva['current_unmapped_slang_count']}"
        )

    live = report.get("live_cloud_baseline")
    if live:
        ls = live["summary"]
        print(
            f"Live Cloud ({live['base_url']}) : {ls['intent_correct']}/{ls['total_cases']} "
            f"({ls['intent_accuracy'] * 100:.1f}%) | LLM Non-Fallback Orders: "
            f"{ls['llm_non_fallback_orders']}/{ls['predicted_orders_count']} | "
            f"Max Latency: {ls['max_processing_time_ms']} ms (wall max {ls['max_wall_latency_ms']} ms)"
        )
        print("Live Cloud Entity Summary (on extracted PEMESANAN):")
        for k, v in ls["entity_summary"].items():
            print(f"  - {k}: {v}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluasi UAT contoh chat asli pelanggan JB Laundry (CS042-100)."
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_OUTPUT_PATH),
        help="Path file JSON laporan UAT.",
    )
    parser.add_argument(
        "--live-url",
        type=str,
        default="",
        help="Base URL endpoint Render untuk pengujian LLM live (opsional).",
    )
    parser.add_argument(
        "--baseline-report",
        type=str,
        default="",
        help="Path laporan baseline CS042-100 untuk menyusun ringkasan before_vs_after.",
    )
    args = parser.parse_args()

    report = run_uat_evaluation(
        output_path=args.output,
        live_url=args.live_url.strip() or None,
        baseline_report_path=args.baseline_report.strip() or None,
    )
    _print_summary(report)


if __name__ == "__main__":
    main()
