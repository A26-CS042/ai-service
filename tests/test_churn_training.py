"""
Unit Test Pelatihan, Evaluasi & Inferensi Model Klasifikasi Churn (CS042-42)
============================================================================
Memverifikasi acceptance criteria CS042-42:
  - Pipeline end-to-end (preprocessing + classifier) dapat di-fit dan predict.
  - Model terbaik mencapai F1-Score >= 0.75 pada held-out churn_test.csv.
  - File churn_model.joblib tersedia dan konsisten saat di-load ulang.
  - ChurnModelService menghasilkan inferensi yang valid dari ChurnRequest.
  - Fallback heuristik bekerja saat model belum tersedia.

Issue: CS042-42 (sub-issue CS042-14)
"""

from __future__ import annotations

import json
import os
import warnings

import joblib
import numpy as np
import pytest

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

from app.schemas.churn import ChurnRequest
from app.services.churn_model import ChurnModelService
from app.services.churn_preprocessor import (
    CHURN_FEATURE_COLUMNS,
    build_churn_preprocessing_pipeline,
    load_churn_csv,
)
from app.services.fallbacks.offline_fallback import static_churn_fallback

DATA_TRAIN_CSV = "data/raw/churn_train.csv"
DATA_TEST_CSV = "data/raw/churn_test.csv"
MODEL_JOBLIB = "app/models/weights/churn_model.joblib"
RESULTS_JSON = "artifacts/churn_evaluation_summary.json"


# ---------------------------------------------------------------------------
# 1. Tes ketersediaan artefak hasil training
# ---------------------------------------------------------------------------

class TestTrainingArtifacts:
    """Memverifikasi bahwa skrip train_churn_model.py menghasilkan artefak."""

    def test_model_joblib_exists(self):
        assert os.path.exists(MODEL_JOBLIB), (
            f"File model tidak ditemukan: {MODEL_JOBLIB}. "
            "Jalankan `python scripts/train_churn_model.py` terlebih dahulu."
        )

    def test_results_json_exists(self):
        assert os.path.exists(RESULTS_JSON), (
            f"File hasil training tidak ditemukan: {RESULTS_JSON}."
        )

    def test_results_json_structure(self):
        with open(RESULTS_JSON, "r", encoding="utf-8") as f:
            data = json.load(f)

        assert "best_model" in data
        assert "target_met" in data
        assert "models" in data
        assert len(data["models"]) >= 2, "Minimal 2 model harus dibandingkan"

        for model in data["models"]:
            assert "name" in model
            assert "test_f1_churn" in model
            assert "test_roc_auc" in model
            assert "best_params" in model


# ---------------------------------------------------------------------------
# 2. Tes target metrik F1 >= 0.75
# ---------------------------------------------------------------------------

class TestModelPerformance:
    """Memverifikasi target F1-Score >= 0.75 pada held-out test set."""

    def test_best_model_f1_target(self):
        with open(RESULTS_JSON, "r", encoding="utf-8") as f:
            data = json.load(f)

        assert data["target_met"] is True, (
            f"Target F1 >= 0.75 belum tercapai. "
            f"Model terbaik: {data['best_model']}"
        )

    def test_all_models_above_minimum(self):
        """Semua model harus mencapai F1 > 0.70 (threshold minimum wajar)."""
        with open(RESULTS_JSON, "r", encoding="utf-8") as f:
            data = json.load(f)

        for model in data["models"]:
            assert model["test_f1_churn"] > 0.70, (
                f"{model['name']}: F1 Churn = {model['test_f1_churn']:.4f} < 0.70"
            )


# ---------------------------------------------------------------------------
# 3. Tes konsistensi pipeline .joblib
# ---------------------------------------------------------------------------

class TestPipelineConsistency:
    """Memverifikasi pipeline .joblib menghasilkan prediksi konsisten."""

    @pytest.fixture
    def loaded_pipeline(self):
        return joblib.load(MODEL_JOBLIB)

    @pytest.fixture
    def test_data(self):
        X_test, y_test, _ = load_churn_csv(DATA_TEST_CSV)
        return X_test, y_test

    def test_pipeline_has_correct_steps(self, loaded_pipeline):
        step_names = [name for name, _ in loaded_pipeline.steps]
        assert "feature_prep" in step_names
        assert "scaler" in step_names
        assert "classifier" in step_names

    def test_pipeline_predict_shape(self, loaded_pipeline, test_data):
        X_test, _ = test_data
        y_pred = loaded_pipeline.predict(X_test)
        assert y_pred.shape == (46,)
        assert set(np.unique(y_pred)).issubset({0, 1})

    def test_pipeline_predict_proba_shape(self, loaded_pipeline, test_data):
        X_test, _ = test_data
        y_proba = loaded_pipeline.predict_proba(X_test)
        assert y_proba.shape == (46, 2)
        assert np.allclose(y_proba.sum(axis=1), 1.0, atol=1e-6)

    def test_pipeline_single_sample_api_format(self, loaded_pipeline):
        """Memverifikasi pipeline bisa menerima input 2D (1, 11) seperti dari API."""
        single_sample = np.array([[
            3, 180000.0, 60000.0, 15.0, 5.0,
            0.0, 0.0, 0, 18.5, 35, 40,
        ]], dtype=np.float64)
        y_pred = loaded_pipeline.predict(single_sample)
        y_proba = loaded_pipeline.predict_proba(single_sample)
        assert y_pred.shape == (1,)
        assert y_proba.shape == (1, 2)

    def test_pipeline_deterministic(self, loaded_pipeline, test_data):
        """Dua kali predict harus menghasilkan output identik."""
        X_test, _ = test_data
        pred1 = loaded_pipeline.predict(X_test)
        pred2 = loaded_pipeline.predict(X_test)
        assert np.array_equal(pred1, pred2)


# ---------------------------------------------------------------------------
# 4. Tes ChurnModelService (inferensi + fallback)
# ---------------------------------------------------------------------------

class TestChurnModelService:
    """Memverifikasi ChurnModelService bekerja dengan model dan fallback."""

    def test_service_loads_model(self):
        svc = ChurnModelService(model_path=MODEL_JOBLIB)
        assert svc.is_loaded is True

    def test_service_loads_default_path_from_subdirectory(self, monkeypatch):
        """Default ChurnModelService() harus berhasil resolve path saat dijalankan dari notebooks/."""
        monkeypatch.chdir("notebooks")
        svc = ChurnModelService()
        assert svc.is_loaded is True

    def test_service_risk_level_thresholds_and_rounding(self):
        """Threshold risk_level harus selaras dengan endpoint churn (0.70 / 0.40) & pembulatan 4 desimal."""
        assert ChurnModelService._risk_level(0.7000) == "HIGH"
        assert ChurnModelService._risk_level(0.7020) == "HIGH"
        assert ChurnModelService._risk_level(0.6999) == "MEDIUM"
        assert ChurnModelService._risk_level(0.4000) == "MEDIUM"
        assert ChurnModelService._risk_level(0.3999) == "LOW"

    def test_service_predict_returns_correct_tuple(self):
        svc = ChurnModelService(model_path=MODEL_JOBLIB)
        request = ChurnRequest(
            frequency=3,
            total_belanja_rp=180000.0,
            rata_belanja_rp=60000.0,
            total_berat_kg=15.0,
            rata_berat_kg=5.0,
            rasio_express_kilat=0.0,
            rasio_satuan=0.0,
            freq_layanan_tambahan=0,
            rata_jeda_hari=18.5,
            recency_hari=35,
            tenure_hari=40,
        )
        is_churn, prob, risk, action, is_fallback = svc.predict(request)

        assert isinstance(is_churn, bool)
        assert 0.0 <= prob <= 1.0
        assert round(prob, 4) == prob
        assert risk in ("LOW", "MEDIUM", "HIGH")
        assert isinstance(action, str) and len(action) > 0
        assert is_fallback is False

    def test_service_predict_high_risk_customer(self):
        """Pelanggan 1x transaksi, recency tinggi → harus terdeteksi churn HIGH risk."""
        svc = ChurnModelService(model_path=MODEL_JOBLIB)
        request = ChurnRequest(
            frequency=1,
            total_belanja_rp=25000.0,
            rata_belanja_rp=25000.0,
            total_berat_kg=3.0,
            rata_berat_kg=3.0,
            rasio_express_kilat=0.0,
            rasio_satuan=0.0,
            freq_layanan_tambahan=0,
            rata_jeda_hari=-1.0,
            recency_hari=65,
            tenure_hari=0,
        )
        is_churn, prob, risk, action, is_fallback = svc.predict(request)
        assert is_churn is True
        assert prob >= 0.70
        assert round(prob, 4) == prob
        assert risk == "HIGH"
        assert is_fallback is False

    def test_fallback_when_model_missing(self):
        """Heuristik fallback aktif dan identik dengan static_churn_fallback saat model tidak tersedia."""
        svc = ChurnModelService(model_path="nonexistent_model.joblib")
        assert svc.is_loaded is False

        request = ChurnRequest(
            frequency=1,
            total_belanja_rp=25000.0,
            rata_belanja_rp=25000.0,
            total_berat_kg=3.0,
            rata_berat_kg=3.0,
            rata_jeda_hari=-1.0,
            recency_hari=60,
            tenure_hari=0,
        )
        is_churn, prob, risk, action, is_fallback = svc.predict(request)
        expected = static_churn_fallback(
            request.recency_hari, request.frequency, request.total_belanja_rp
        )

        assert is_fallback is True
        assert (is_churn, prob, risk, action) == expected

    def test_fallback_low_risk_customer(self):
        """Pelanggan loyal → fallback harus mendeteksi sebagai rendah risiko dan selaras static_churn_fallback."""
        svc = ChurnModelService(model_path="nonexistent_model.joblib")
        request = ChurnRequest(
            frequency=10,
            total_belanja_rp=500000.0,
            rata_belanja_rp=50000.0,
            total_berat_kg=50.0,
            rata_berat_kg=5.0,
            rata_jeda_hari=7.0,
            recency_hari=5,
            tenure_hari=90,
        )
        is_churn, prob, risk, action, is_fallback = svc.predict(request)
        expected = static_churn_fallback(
            request.recency_hari, request.frequency, request.total_belanja_rp
        )

        assert is_fallback is True
        assert is_churn is False
        assert risk == "LOW"
        assert (is_churn, prob, risk, action) == expected
