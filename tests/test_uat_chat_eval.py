"""Unit tests deterministik untuk korpus & laporan uji UAT chat asli pelanggan JB Laundry (CS042-100)."""

from __future__ import annotations

import json
from pathlib import Path
import re

from scripts.run_uat_chat_eval import (
    DEFAULT_OUTPUT_PATH,
    UAT_REAL_CHAT_CASES,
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
    assert len(offline["results"]) == 19

    for row in offline["results"]:
        assert row["http_status"] == 200
        assert row["processing_time_ms"] < 2000.0
        assert row["entities"]["needs_manual_review"] is True

    gaps = loaded["gaps_for_cs042_105"]
    assert isinstance(gaps["unmapped_slang_and_typos"], list)
    assert len(gaps["unmapped_slang_and_typos"]) > 0
    assert isinstance(gaps["threshold_false_ood_cases"], list)
    assert len(gaps["threshold_false_ood_cases"]) > 0


def test_committed_uat_artifact_report_schema() -> None:
    """Pastikan artefak laporan UAT di artifacts/uat_chat_eval_report.json ada dan sesuai schema."""
    assert DEFAULT_OUTPUT_PATH.exists(), f"Artefak UAT belum dibuat: {DEFAULT_OUTPUT_PATH}"
    loaded = json.loads(DEFAULT_OUTPUT_PATH.read_text(encoding="utf-8"))
    assert REQUIRED_TOP_KEYS.issubset(loaded.keys())
    assert loaded["issue"] == "CS042-100"
    assert loaded["total_cases"] == 19
    assert loaded["source_screenshots_count"] == 11
    assert loaded["offline_baseline"]["summary"]["total_cases"] == 19
