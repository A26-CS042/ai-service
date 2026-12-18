"""Unit tests deterministik untuk korpus & laporan uji UAT chat asli pelanggan JB Laundry (CS042-100)."""

from __future__ import annotations

import json
from pathlib import Path
import re

from scripts.run_uat_chat_eval import (
    DEFAULT_OUTPUT_PATH,
    UAT_REAL_CHAT_CASES,
    _audit_entities,
    run_uat_evaluation,
)

PHONE_RE = re.compile(r"(?:\+62|08)\d{7,}")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
REQUIRED_TOP_KEYS = {
    "issue",
    "generated_at",
    "source_screenshots_count",
    "total_cases",
    "anonymization_policy",
    "offline_baseline",
    "live_cloud_baseline",
    "gaps_for_cs042_105",
}


def test_uat_corpus_structure_and_zero_pii() -> None:
    """Pastikan 19 pesan UAT berasal dari 11 chat, mencakup 4 kelas in-domain, dan bebas PII."""
    assert len(UAT_REAL_CHAT_CASES) == 19

    case_ids = [item["case_id"] for item in UAT_REAL_CHAT_CASES]
    assert len(set(case_ids)) == 19

    source_chats = {item["source_chat"] for item in UAT_REAL_CHAT_CASES}
    assert source_chats == {f"chat_{i:02d}" for i in range(1, 12)}

    intents = {item["expected_intent"] for item in UAT_REAL_CHAT_CASES}
    assert {"PEMESANAN", "TANYA_STATUS", "TANYA_TARIF", "KELUHAN"}.issubset(intents)

    for item in UAT_REAL_CHAT_CASES:
        text = item["text"]
        assert isinstance(text, str) and len(text.strip()) >= 3
        assert PHONE_RE.search(text) is None, f"Ditemukan pola nomor telepon pada {item['case_id']}"
        assert EMAIL_RE.search(text) is None, f"Ditemukan pola email pada {item['case_id']}"


def test_run_uat_evaluation_offline_report(tmp_path: Path) -> None:
    """Pastikan evaluasi offline berjalan penuh, menghasilkan JSON valid, dan mencatat celah CS042-105."""
    out_file = tmp_path / "uat_report.json"
    report = run_uat_evaluation(output_path=out_file, live_url=None)

    assert out_file.exists()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert REQUIRED_TOP_KEYS.issubset(loaded.keys())
    assert loaded["issue"] == "CS042-100"
    assert loaded["source_screenshots_count"] == 11
    assert loaded["total_cases"] == 19
    assert loaded["live_cloud_baseline"] is None

    offline = loaded["offline_baseline"]
    assert offline["summary"]["total_cases"] == 19
    assert offline["summary"]["http_200_count"] == 19
    assert offline["summary"]["intent_correct"] == 19
    assert offline["summary"]["intent_accuracy"] == 1.0
    assert offline["summary"]["threshold_false_ood_count"] == 0
    assert len(offline["results"]) == 19

    for row in offline["results"]:
        assert row["http_status"] == 200
        assert row["intent_correct"] is True
        assert row["processing_time_ms"] < 2000.0
        assert row["entities"]["needs_manual_review"] is True

    gaps = loaded["gaps_for_cs042_105"]
    assert gaps["unmapped_slang_and_typos"] == []
    assert gaps["threshold_false_ood_cases"] == []
    assert gaps["intent_misclassifications"] == []


def test_committed_uat_artifact_report_schema() -> None:
    """Pastikan artefak laporan baseline UAT di artifacts/uat_chat_eval_report.json tetap utuh."""
    assert DEFAULT_OUTPUT_PATH.exists(), f"Artefak UAT belum dibuat: {DEFAULT_OUTPUT_PATH}"
    loaded = json.loads(DEFAULT_OUTPUT_PATH.read_text(encoding="utf-8"))
    assert REQUIRED_TOP_KEYS.issubset(loaded.keys())
    assert loaded["issue"] == "CS042-100"
    assert loaded["total_cases"] == 19
    assert loaded["source_screenshots_count"] == 11
    assert loaded["offline_baseline"]["summary"]["total_cases"] == 19
    assert loaded["offline_baseline"]["summary"]["intent_correct"] == 9


def test_audit_entities_pickup_address_requires_specific_tokens() -> None:
    """Pastikan audit alamat menolak kecocokan kata generik atau nomor komplek yang salah."""
    expected = {"pickup_address_hint": "pos satpam Komplek Melati 2", "needs_manual_review": True}

    ok_audit = _audit_entities(
        expected_entities=expected,
        actual_entities={"pickup_address": "Pos satpam Komplek Melati 2", "needs_manual_review": True},
        expected_intent="PEMESANAN",
        predicted_intent="PEMESANAN",
    )
    assert ok_audit["pickup_address_captured"] is True

    for wrong_addr in (
        "Pos satpam Komplek Mawar 1",
        "Pos satpam Komplek Melati 5",
        "Pos satpam Komplek Melati 20",
    ):
        wrong_audit = _audit_entities(
            expected_entities=expected,
            actual_entities={"pickup_address": wrong_addr, "needs_manual_review": True},
            expected_intent="PEMESANAN",
            predicted_intent="PEMESANAN",
        )
        assert wrong_audit["pickup_address_captured"] is False

    generic_only = _audit_entities(
        expected_entities={"pickup_address_hint": "pos", "needs_manual_review": True},
        actual_entities={"pickup_address": "Dititip di pos", "needs_manual_review": True},
        expected_intent="PEMESANAN",
        predicted_intent="PEMESANAN",
    )
    assert generic_only["pickup_address_captured"] is True

    door_hint = _audit_entities(
        expected_entities={"pickup_address_hint": "depan pintu rumah", "needs_manual_review": True},
        actual_entities={"pickup_address": "Di depan pintu rumah", "needs_manual_review": True},
        expected_intent="PEMESANAN",
        predicted_intent="PEMESANAN",
    )
    assert door_hint["pickup_address_captured"] is True


def test_audit_entities_notes_requires_all_instruction_groups() -> None:
    """Pastikan notes_captured memeriksa seluruh kelompok instruksi wajib dan alternatif ejaan."""
    expected_02a = {
        "notes_keywords": ["pisah", "gantung", "kemeja", ("bon", "nota")],
        "needs_manual_review": True,
    }

    receipt_only = _audit_entities(
        expected_entities=expected_02a,
        actual_entities={"notes": "Kirim foto bon ke WhatsApp", "needs_manual_review": True},
        expected_intent="PEMESANAN",
        predicted_intent="PEMESANAN",
    )
    assert receipt_only["notes_captured"] is False

    full_with_alt = _audit_entities(
        expected_entities=expected_02a,
        actual_entities={
            "notes": "Pisahkan baju gelap/terang, gantung baju putih dan kemeja, kirim foto nota",
            "needs_manual_review": True,
        },
        expected_intent="PEMESANAN",
        predicted_intent="PEMESANAN",
    )
    assert full_with_alt["notes_captured"] is True

    placeholder_audit = _audit_entities(
        expected_entities=expected_02a,
        actual_entities={
            "notes": "Dihasilkan oleh fallback parser darurat.",
            "needs_manual_review": True,
        },
        expected_intent="PEMESANAN",
        predicted_intent="PEMESANAN",
    )
    assert placeholder_audit["notes_captured"] is False

    expected_06 = {
        "notes_keywords": ["tas", ("coklat", "cokelat"), ("kerudung", "krudung"), "pisah"],
        "needs_manual_review": True,
    }
    for hijab_word in ("kerudung", "krudung"):
        spelling_audit = _audit_entities(
            expected_entities=expected_06,
            actual_entities={
                "notes": f"Tas kecil cokelat, 3 {hijab_word} dalam plastik putih dicuci pisah",
                "needs_manual_review": True,
            },
            expected_intent="PEMESANAN",
            predicted_intent="PEMESANAN",
        )
        assert spelling_audit["notes_captured"] is True


def test_audit_entities_scores_expected_none_fields_for_hallucination() -> None:
    """Pastikan field berekspektasi None tetap dinilai untuk mendeteksi halusinasi entitas."""
    expected_sparse = {
        "customer_name": None,
        "pickup_address_hint": None,
        "laundry_type": None,
        "needs_manual_review": True,
    }

    clean_audit = _audit_entities(
        expected_entities=expected_sparse,
        actual_entities={
            "customer_name": None,
            "pickup_address": "   ",
            "laundry_type": None,
            "needs_manual_review": True,
        },
        expected_intent="PEMESANAN",
        predicted_intent="PEMESANAN",
    )
    assert clean_audit["honest_null_customer_name_ok"] is True
    assert clean_audit["honest_null_pickup_address_ok"] is True
    assert clean_audit["honest_null_laundry_type_ok"] is True
    assert clean_audit["customer_name_ok"] is None
    assert clean_audit["pickup_address_captured"] is None
    assert clean_audit["laundry_type_ok"] is None

    hallucinated_audit = _audit_entities(
        expected_entities=expected_sparse,
        actual_entities={
            "customer_name": "Budi",
            "pickup_address": "Jl. Mawar No. 1",
            "laundry_type": "EXPRESS",
            "needs_manual_review": True,
        },
        expected_intent="PEMESANAN",
        predicted_intent="PEMESANAN",
    )
    assert hallucinated_audit["honest_null_customer_name_ok"] is False
    assert hallucinated_audit["honest_null_pickup_address_ok"] is False
    assert hallucinated_audit["honest_null_laundry_type_ok"] is False


def test_audit_entities_separates_satuan_zero_weight_from_null_weight() -> None:
    """Pastikan kontrak estimated_weight_kg=0.0 untuk SATUAN dinilai terpisah dari null weight."""
    expected_biasa_satuan = {
        "clothing_type": "BIASA_SATUAN",
        "estimated_weight_kg": None,
        "needs_manual_review": True,
    }

    satuan_zero = _audit_entities(
        expected_entities=expected_biasa_satuan,
        actual_entities={
            "clothing_type": "SATUAN",
            "estimated_weight_kg": 0.0,
            "needs_manual_review": True,
        },
        expected_intent="PEMESANAN",
        predicted_intent="PEMESANAN",
    )
    assert satuan_zero["satuan_zero_weight_ok"] is True
    assert satuan_zero["honest_null_weight_ok"] is None
    assert satuan_zero["clothing_type_ok"] is False

    for bad_weight in (2.0, None, False):
        satuan_bad = _audit_entities(
            expected_entities=expected_biasa_satuan,
            actual_entities={
                "clothing_type": "SATUAN",
                "estimated_weight_kg": bad_weight,
                "needs_manual_review": True,
            },
            expected_intent="PEMESANAN",
            predicted_intent="PEMESANAN",
        )
        assert satuan_bad["satuan_zero_weight_ok"] is False
        assert satuan_bad["honest_null_weight_ok"] is None

    biasa_satuan_null = _audit_entities(
        expected_entities=expected_biasa_satuan,
        actual_entities={
            "clothing_type": "BIASA_SATUAN",
            "estimated_weight_kg": None,
            "needs_manual_review": True,
        },
        expected_intent="PEMESANAN",
        predicted_intent="PEMESANAN",
    )
    assert biasa_satuan_null["honest_null_weight_ok"] is True
    assert biasa_satuan_null["satuan_zero_weight_ok"] is None

    biasa_invented_weight = _audit_entities(
        expected_entities={"clothing_type": "BIASA", "estimated_weight_kg": None},
        actual_entities={
            "clothing_type": "BIASA",
            "estimated_weight_kg": 3.0,
            "needs_manual_review": True,
        },
        expected_intent="PEMESANAN",
        predicted_intent="PEMESANAN",
    )
    assert biasa_invented_weight["honest_null_weight_ok"] is False
    assert biasa_invented_weight["satuan_zero_weight_ok"] is None


def test_committed_post_fix_uat_artifact_report_valid() -> None:
    """Pastikan laporan UAT pasca-perbaikan CS042-105 ada dan menunjukkan lonjakan akurasi."""
    post_fix_path = DEFAULT_OUTPUT_PATH.with_name("uat_chat_eval_post_fix_report.json")
    assert post_fix_path.exists(), f"Artefak post-fix UAT belum dibuat: {post_fix_path}"
    loaded = json.loads(post_fix_path.read_text(encoding="utf-8"))
    assert loaded["issue"] == "CS042-105"
    assert loaded["offline_baseline"]["summary"]["intent_correct"] == 19
    assert loaded["offline_baseline"]["summary"]["intent_accuracy"] == 1.0
    assert loaded["gaps_for_cs042_105"]["unmapped_slang_and_typos"] == []
    assert loaded["gaps_for_cs042_105"]["threshold_false_ood_cases"] == []
    bva = loaded["before_vs_after"]
    assert bva["baseline_intent_correct"] == 9
    assert bva["current_intent_correct"] == 19
    assert bva["delta_intent_accuracy"] > 0.5
