"""Unit test untuk skrip verifikasi pemuatan model dan benchmark latensi (CS042-88)."""

from __future__ import annotations

from scripts.verify_cloud_inference import run_verification


def test_local_cloud_verification_runner_passes_all_checks() -> None:
    """Memastikan runner verifikasi pada mode lokal lulus semua cek dan memenuhi SLA < 2 detik."""
    report = run_verification(base_url=None, iterations=3, sla_ms=2000.0)

    assert report["overall_passed"] is True
    assert report["checks"]["local_weights"]["warnings_count"] == 0
    assert report["checks"]["health"]["passed"] is True
    assert report["checks"]["intent_parse_chat"]["passed"] is True
    assert report["checks"]["churn_predict"]["passed"] is True
    assert report["checks"]["chatbot_ood"]["passed"] is True
    assert report["max_warm_latency_ms"] < 2000.0
