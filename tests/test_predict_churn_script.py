"""
Unit Test Skrip Inferensi Mandiri & Validasi Metrik Churn (CS042-43)
==================================================================
Memverifikasi acceptance criteria CS042-43 pada ``scripts/predict_churn.py``:
  - Normalisasi 11 fitur numerik DS maupun snake_case ke schema ChurnRequest.
  - Inferensi mandiri menggunakan bobot nyata app/models/weights/churn_model.joblib.
  - Validasi metrik held-out test set churn_test.csv (46 sampel, F1 >= 0.75).
  - Eksekusi CLI ``scripts/predict_churn.py --evaluate-test`` mengembalikan JSON valid.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from scripts.predict_churn import (
    DS_FEATURE_MAP,
    evaluate_on_test_csv,
    normalize_ds_features,
    predict_profiles,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestNormalizeDsFeatures:
    """Memastikan pemetaan 11 fitur numerik DS & snake_case berjalan konsisten."""

    def test_normalize_ds_keys(self):
        payload = {
            "Nama_Pelanggan": "Andi",
            "Frequency": 2.0,
            "Total_Belanja_Rp": 95000.0,
            "Rata_Belanja_Rp": 47500.0,
            "Total_Berat_kg": 10.0,
            "Rata_Berat_kg": 5.0,
            "Rasio_Express_Kilat": 0.5,
            "Rasio_Satuan": 0.0,
            "Freq_Layanan_Tambahan": 1.0,
            "Rata_Jeda_Hari": 14.0,
            "Recency_Hari": 20.0,
            "Tenure_Hari": 14.0,
        }
        normalized = normalize_ds_features(payload)

        assert set(normalized.keys()) == set(DS_FEATURE_MAP.values())
        assert isinstance(normalized["frequency"], int) and normalized["frequency"] == 2
        assert isinstance(normalized["freq_layanan_tambahan"], int)
        assert isinstance(normalized["recency_hari"], int)
        assert isinstance(normalized["tenure_hari"], int)
        assert "Nama_Pelanggan" not in normalized

    def test_normalize_snake_case_keys(self):
        payload = {
            "frequency": 1,
            "total_belanja_rp": 21000.0,
            "rata_belanja_rp": 21000.0,
            "total_berat_kg": 3.0,
            "rata_berat_kg": 3.0,
            "rasio_express_kilat": 0.0,
            "rasio_satuan": 0.0,
            "freq_layanan_tambahan": 0,
            "rata_jeda_hari": -1.0,
            "recency_hari": 90,
            "tenure_hari": 0,
        }
        normalized = normalize_ds_features(payload)

        assert normalized == payload


class TestPredictProfiles:
    """Memastikan inferensi mandiri memakai churn_model.joblib tanpa fallback."""

    def test_single_visit_high_recency_customer(self):
        profile = {
            "profile_name": "single_visit",
            "Frequency": 1,
            "Total_Belanja_Rp": 21000.0,
            "Rata_Belanja_Rp": 21000.0,
            "Total_Berat_kg": 3.0,
            "Rata_Berat_kg": 3.0,
            "Rasio_Express_Kilat": 0.0,
            "Rasio_Satuan": 0.0,
            "Freq_Layanan_Tambahan": 0,
            "Rata_Jeda_Hari": -1.0,
            "Recency_Hari": 95,
            "Tenure_Hari": 0,
        }
        results = predict_profiles([profile])

        assert len(results) == 1
        res = results[0]
        assert res["profile_name"] == "single_visit"
        assert res["is_fallback"] is False
        assert isinstance(res["is_churn"], bool)
        assert 0.0 <= res["churn_probability"] <= 1.0
        assert res["risk_level"] in {"LOW", "MEDIUM", "HIGH"}
        assert set(res["features"].keys()) == set(DS_FEATURE_MAP.keys())

    def test_loyal_active_customer(self):
        profile = {
            "Frequency": 12,
            "Total_Belanja_Rp": 720000.0,
            "Rata_Belanja_Rp": 60000.0,
            "Total_Berat_kg": 72.0,
            "Rata_Berat_kg": 6.0,
            "Rasio_Express_Kilat": 0.5,
            "Rasio_Satuan": 0.1,
            "Freq_Layanan_Tambahan": 3,
            "Rata_Jeda_Hari": 7.0,
            "Recency_Hari": 4,
            "Tenure_Hari": 84,
        }
        results = predict_profiles([profile])

        assert len(results) == 1
        res = results[0]
        assert res["is_fallback"] is False
        assert res["is_churn"] is False
        assert 0.0 <= res["churn_probability"] < 0.5


class TestEvaluateAndCli:
    """Memastikan validasi metrik pada churn_test.csv dan CLI berjalan end-to-end."""

    def test_evaluate_on_test_csv(self):
        summary = evaluate_on_test_csv()

        assert summary["n_samples"] == 46
        assert summary["any_fallback"] is False
        assert summary["target_met"] is True
        assert summary["f1_churn"] >= 0.75

    def test_cli_evaluate_test_subprocess(self):
        proc = subprocess.run(
            [sys.executable, "scripts/predict_churn.py", "--evaluate-test"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )

        assert proc.returncode == 0, f"stderr: {proc.stderr}"
        data = json.loads(proc.stdout)
        assert data["n_samples"] == 46
        assert data["target_met"] is True
        assert data["any_fallback"] is False
        assert data["f1_churn"] >= 0.75
