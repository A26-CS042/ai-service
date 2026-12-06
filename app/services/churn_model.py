"""
Modul Service Inferensi Model Klasifikasi Customer Churn (CS042-42)
===================================================================
Memuat pipeline model churn terlatih (.joblib) dan menyediakan fungsi
inferensi untuk endpoint REST API ``POST /api/v1/predict-churn``.

Pipeline yang dimuat sudah mencakup:
  1. ChurnFeaturePreprocessor (sentinel handling + is_single_visit) [CS042-59]
  2. StandardScaler [CS042-59]
  3. Classifier terbaik hasil GridSearchCV [CS042-42]

Issue: CS042-42 (sub-issue CS042-14)
Author: Muhammad Ilham Fadly (AE)
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Tuple

import joblib
import numpy as np

from app.core.config import settings
from app.schemas.churn import ChurnRequest
from app.services.fallbacks.offline_fallback import static_churn_fallback

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _resolve_model_path(model_path: str | Path) -> Path:
    """Resolve model path safely whether imported from repo root or a subdirectory."""
    path = Path(model_path)
    if path.is_absolute() or path.exists():
        return path
    candidate = PROJECT_ROOT / path
    if candidate.exists():
        return candidate
    return path


def _display_path(path: Path) -> str:
    """Format path relative to repository root when possible to avoid local path leakage."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def _patch_sklearn_compat(pipeline: object) -> None:
    """Shim kompatibilitas saat model sklearn >=1.8 dimuat pada runtime sklearn <1.8."""
    steps = getattr(pipeline, "named_steps", None)
    candidates = list(steps.values()) if isinstance(steps, dict) else [pipeline]
    for estimator in candidates:
        if estimator.__class__.__name__ != "LogisticRegression":
            continue
        try:
            init_params = inspect.signature(estimator.__class__.__init__).parameters
        except (TypeError, ValueError):
            continue
        if "multi_class" in init_params and not hasattr(estimator, "multi_class"):
            setattr(estimator, "multi_class", "auto")


class ChurnModelService:
    """
    Layanan inferensi model klasifikasi churn pelanggan.
    Memuat bobot model hasil pelatihan (.joblib) dari app/models/weights/.
    """

    def __init__(self, model_path: str | Path | None = None) -> None:
        raw_path = settings.CHURN_MODEL_PATH if model_path is None else model_path
        self.model_path = _resolve_model_path(raw_path)
        self.pipeline = None
        self._load_model()

    def _load_model(self) -> None:
        """Memuat pipeline model dari file .joblib jika tersedia."""
        shown_path = _display_path(self.model_path)
        if self.model_path.exists():
            try:
                self.pipeline = joblib.load(self.model_path)
                _patch_sklearn_compat(self.pipeline)
                print(f"[ChurnModel] Pipeline berhasil dimuat dari: {shown_path}")
            except Exception as e:
                print(f"[ChurnModel Error] Gagal memuat model: {e}")
                self.pipeline = None
        else:
            print(
                f"[ChurnModel] Model belum tersedia di {shown_path}. "
                "Inferensi akan menggunakan fallback heuristik."
            )
            self.pipeline = None

    @property
    def is_loaded(self) -> bool:
        """Apakah model ML terlatih sudah dimuat."""
        return self.pipeline is not None

    def _request_to_array(self, request: ChurnRequest) -> np.ndarray:
        """Mengonversi payload ChurnRequest menjadi array 2D (1, 11).

        Urutan kolom HARUS sesuai dengan ``CHURN_FEATURE_COLUMNS`` di
        ``app/services/churn_preprocessor.py``.
        """
        return np.array(
            [[
                request.frequency,
                request.total_belanja_rp,
                request.rata_belanja_rp,
                request.total_berat_kg,
                request.rata_berat_kg,
                request.rasio_express_kilat,
                request.rasio_satuan,
                request.freq_layanan_tambahan,
                request.rata_jeda_hari,
                request.recency_hari,
                request.tenure_hari,
            ]],
            dtype=np.float64,
        )

    def predict(self, request: ChurnRequest) -> Tuple[bool, float, str, str, bool]:
        """
        Memprediksi risiko churn pelanggan.

        Returns:
            Tuple berisi:
              - is_churn: bool — apakah pelanggan diprediksi churn
              - churn_probability: float (0.0 - 1.0)
              - risk_level: str (LOW / MEDIUM / HIGH)
              - recommended_action: str — rekomendasi tindakan retensi
              - is_fallback: bool — True jika menggunakan heuristik
        """
        X = self._request_to_array(request)

        if self.pipeline is not None:
            try:
                if hasattr(self.pipeline, "predict_proba"):
                    raw_prob = float(self.pipeline.predict_proba(X)[0][1])
                else:
                    pred = int(self.pipeline.predict(X)[0])
                    raw_prob = 1.0 if pred == 1 else 0.0

                churn_prob = round(max(0.0, min(1.0, raw_prob)), 4)
                is_churn = churn_prob >= 0.5
                risk_level, recommended_action = self._build_retention_guidance(churn_prob)
                return is_churn, churn_prob, risk_level, recommended_action, False
            except Exception as err:
                print(f"[ChurnModel Error] Gagal inferensi: {err}. Mengaktifkan fallback.")

        # Fallback heuristik terpusat jika model belum tersedia atau gagal
        is_churn, churn_prob, risk_level, recommended_action = static_churn_fallback(
            request.recency_hari, request.frequency, request.total_belanja_rp
        )
        return is_churn, churn_prob, risk_level, recommended_action, True

    @staticmethod
    def _risk_level(churn_prob: float) -> str:
        """Menentukan tingkat risiko berdasarkan probabilitas churn."""
        if churn_prob >= 0.70:
            return "HIGH"
        if churn_prob >= 0.40:
            return "MEDIUM"
        return "LOW"

    @classmethod
    def _build_retention_guidance(cls, churn_prob: float) -> Tuple[str, str]:
        """Menghasilkan tingkat risiko dan rekomendasi retensi sesuai endpoint churn."""
        risk_level = cls._risk_level(churn_prob)
        if risk_level == "HIGH":
            return (
                "HIGH",
                "Kirim pesan promo atau voucher diskon khusus via WhatsApp untuk menarik transaksi ulang.",
            )
        if risk_level == "MEDIUM":
            return (
                "MEDIUM",
                "Kirim pengingat layanan berkala dan tawarkan opsi antar-jemput gratis.",
            )
        return (
            "LOW",
            "Pertahankan kualitas layanan dan ketepatan waktu pengerjaan cucian.",
        )


# Singleton instance — dimuat saat import modul
churn_model_service = ChurnModelService()
