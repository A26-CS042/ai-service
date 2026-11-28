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

import os
from typing import Tuple

import joblib
import numpy as np

from app.schemas.churn import ChurnRequest

MODEL_PATH = "app/models/weights/churn_model.joblib"


class ChurnModelService:
    """
    Layanan inferensi model klasifikasi churn pelanggan.
    Memuat bobot model hasil pelatihan (.joblib) dari app/models/weights/.
    """

    def __init__(self, model_path: str = MODEL_PATH) -> None:
        self.model_path = model_path
        self.pipeline = None
        self._load_model()

    def _load_model(self) -> None:
        """Memuat pipeline model dari file .joblib jika tersedia."""
        if os.path.exists(self.model_path):
            try:
                self.pipeline = joblib.load(self.model_path)
                print(f"[ChurnModel] Pipeline berhasil dimuat dari: {self.model_path}")
            except Exception as e:
                print(f"[ChurnModel Error] Gagal memuat model: {e}")
                self.pipeline = None
        else:
            print(
                f"[ChurnModel] Model belum tersedia di {self.model_path}. "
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
                prediction = int(self.pipeline.predict(X)[0])
                probabilities = self.pipeline.predict_proba(X)[0]
                churn_prob = float(probabilities[1])
                is_churn = prediction == 1
                return (
                    is_churn,
                    churn_prob,
                    self._risk_level(churn_prob),
                    self._recommendation(is_churn, churn_prob),
                    False,
                )
            except Exception as err:
                print(f"[ChurnModel Error] Gagal inferensi: {err}. Mengaktifkan fallback.")

        # Fallback heuristik jika model belum tersedia atau gagal
        return self._heuristic_fallback(request)

    @staticmethod
    def _risk_level(churn_prob: float) -> str:
        """Menentukan tingkat risiko berdasarkan probabilitas churn."""
        if churn_prob >= 0.75:
            return "HIGH"
        if churn_prob >= 0.45:
            return "MEDIUM"
        return "LOW"

    @staticmethod
    def _recommendation(is_churn: bool, churn_prob: float) -> str:
        """Menghasilkan rekomendasi tindakan retensi singkat."""
        if not is_churn:
            return (
                "Pelanggan aktif. Pertahankan kualitas layanan "
                "dan berikan promo loyalitas berkala."
            )
        if churn_prob >= 0.75:
            return (
                "Risiko churn TINGGI. Segera hubungi pelanggan secara personal, "
                "tawarkan diskon khusus atau paket langganan untuk "
                "mempertahankan loyalitas."
            )
        return (
            "Risiko churn SEDANG. Kirimkan pesan follow-up atau promo "
            "menarik untuk mendorong kunjungan ulang dalam waktu dekat."
        )

    @staticmethod
    def _heuristic_fallback(
        request: ChurnRequest,
    ) -> Tuple[bool, float, str, str, bool]:
        """Fallback rule-based sederhana saat model ML belum tersedia."""
        risk_score = 0.0
        if request.frequency == 1:
            risk_score += 0.35
        if request.recency_hari > 30:
            risk_score += 0.25
        if request.rata_jeda_hari == -1.0:
            risk_score += 0.15
        if request.total_belanja_rp < 50000:
            risk_score += 0.10
        if request.tenure_hari < 7:
            risk_score += 0.10

        churn_prob = min(risk_score, 1.0)
        is_churn = churn_prob >= 0.50

        if churn_prob >= 0.75:
            risk = "HIGH"
        elif churn_prob >= 0.45:
            risk = "MEDIUM"
        else:
            risk = "LOW"

        if is_churn:
            action = "Pelanggan berisiko churn (heuristik). Hubungi untuk follow-up."
        else:
            action = "Pelanggan cukup aktif (heuristik). Pertahankan layanan."

        return is_churn, churn_prob, risk, action, True


# Singleton instance — dimuat saat import modul
churn_model_service = ChurnModelService()
