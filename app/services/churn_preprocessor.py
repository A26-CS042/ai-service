"""
Modul Pipeline Preprocessing Data Customer Churn (DS Handover)
==============================================================
Pipeline scikit-learn terintegrasi untuk prapemrosesan 11 fitur numerik
perilaku pelanggan JB Laundry dari dataset kolaborasi Data Science (CS042-41).

Fitur yang ditangani:
  1. Membuang kolom non-fitur (Nama_Pelanggan, Transaksi_Pertama, Transaksi_Terakhir)
     saat menerima input tabular/DataFrame, serta mendukung input array 2D (11 fitur)
     secara konsisten saat inferensi REST API (POST /api/v1/predict-churn).
  2. Menangani nilai sentinel Rata_Jeda_Hari = -1.0 untuk pelanggan transaksi
     tunggal (Frequency == 1) atau transaksi pada hari yang sama (Tenure_Hari == 0)
     dengan indikator biner `is_single_visit` dan imputasi median khusus data latih.
  3. Menerapkan StandardScaler pada seluruh fitur numerik tanpa OneHotEncoder.

Issue: CS042-59
Author: Muhammad Ilham Fadly (AE)
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CHURN_NON_FEATURE_COLUMNS: tuple[str, ...] = (
    "Nama_Pelanggan",
    "Transaksi_Pertama",
    "Transaksi_Terakhir",
)

CHURN_FEATURE_COLUMNS: tuple[str, ...] = (
    "Frequency",
    "Total_Belanja_Rp",
    "Rata_Belanja_Rp",
    "Total_Berat_kg",
    "Rata_Berat_kg",
    "Rasio_Express_Kilat",
    "Rasio_Satuan",
    "Freq_Layanan_Tambahan",
    "Rata_Jeda_Hari",
    "Recency_Hari",
    "Tenure_Hari",
)

CHURN_TARGET_COLUMN: str = "Churn"
SENTINEL_RATA_JEDA_HARI: float = -1.0

_FREQUENCY_IDX = CHURN_FEATURE_COLUMNS.index("Frequency")
_RATA_JEDA_IDX = CHURN_FEATURE_COLUMNS.index("Rata_Jeda_Hari")
_VALID_SENTINEL_STRATEGIES = ("indicator_median", "indicator_keep", "raw")


def load_churn_csv(
    csv_path: str | Path,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, str]]]:
    """Memuat dataset churn CSV dengan membuang kolom non-fitur secara eksplisit.

    Args:
        csv_path: Path berkas CSV dataset churn dari tim DS.

    Returns:
        Tuple berisi:
          - X: Array float64 berukuran (n_samples, 11) sesuai urutan CHURN_FEATURE_COLUMNS.
          - y: Array int64 berukuran (n_samples,) berisi target biner Churn.
          - metadata: Daftar dict kolom non-fitur per baris untuk audit/verifikasi.
    """
    features: list[list[float]] = []
    targets: list[int] = []
    metadata: list[dict[str, str]] = []

    with open(csv_path, mode="r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Berkas CSV kosong atau tidak memiliki header: {csv_path}")

        missing = [
            col
            for col in (*CHURN_NON_FEATURE_COLUMNS, *CHURN_FEATURE_COLUMNS, CHURN_TARGET_COLUMN)
            if col not in reader.fieldnames
        ]
        if missing:
            raise ValueError(f"Kolom wajib tidak ditemukan pada {csv_path}: {missing}")

        for row in reader:
            metadata.append({col: row[col] for col in CHURN_NON_FEATURE_COLUMNS})
            features.append([float(row[col]) for col in CHURN_FEATURE_COLUMNS])
            targets.append(int(row[CHURN_TARGET_COLUMN]))

    return (
        np.asarray(features, dtype=np.float64),
        np.asarray(targets, dtype=np.int64),
        metadata,
    )


class ChurnFeaturePreprocessor(BaseEstimator, TransformerMixin):
    """Transformer scikit-learn untuk seleksi 11 fitur dan penanganan sentinel churn.

    Mendukung dua format input agar seragam antara pelatihan dan inferensi API:
      - DataFrame-like (memiliki atribut `.columns`): membuang kolom non-fitur dan
        mengambil 11 fitur numerik sesuai urutan `CHURN_FEATURE_COLUMNS`.
      - Array / list 2D berukuran `(n_samples, 11)`: langsung diproses sesuai
        urutan payload `ChurnRequest` di endpoint `POST /api/v1/predict-churn`.
    """

    def __init__(
        self,
        sentinel_strategy: str = "indicator_median",
        sentinel_value: float = SENTINEL_RATA_JEDA_HARI,
    ) -> None:
        self.sentinel_strategy = sentinel_strategy
        self.sentinel_value = sentinel_value

    def _validate_params(self) -> None:
        if self.sentinel_strategy not in _VALID_SENTINEL_STRATEGIES:
            raise ValueError(
                f"sentinel_strategy tidak valid: {self.sentinel_strategy!r}. "
                f"Pilih salah satu dari {_VALID_SENTINEL_STRATEGIES}."
            )

    @staticmethod
    def _extract_feature_matrix(X: Any) -> np.ndarray:
        if hasattr(X, "columns"):
            missing = [col for col in CHURN_FEATURE_COLUMNS if col not in X.columns]
            if missing:
                raise ValueError(f"Kolom fitur churn tidak lengkap: {missing}")
            # Membuang kolom non-fitur dengan hanya memilih 11 fitur numerik resmi.
            arr = np.asarray(X[list(CHURN_FEATURE_COLUMNS)], dtype=np.float64)
        else:
            arr = np.asarray(X, dtype=np.float64)

        if arr.ndim != 2 or arr.shape[1] != len(CHURN_FEATURE_COLUMNS):
            raise ValueError(
                f"Input harus berbentuk 2D dengan {len(CHURN_FEATURE_COLUMNS)} fitur, "
                f"diterima shape={arr.shape}."
            )
        if np.isnan(arr).any():
            raise ValueError("Input mengandung nilai NaN yang tidak valid.")
        return arr

    def fit(self, X: Any, y: Any = None) -> "ChurnFeaturePreprocessor":
        """Mempelajari median `Rata_Jeda_Hari` non-sentinel hanya dari data latih."""
        self._validate_params()
        arr = self._extract_feature_matrix(X)

        self.n_features_in_ = arr.shape[1]
        self.feature_names_in_ = np.asarray(CHURN_FEATURE_COLUMNS, dtype=object)

        jeda_values = arr[:, _RATA_JEDA_IDX]
        valid_jeda = jeda_values[jeda_values != self.sentinel_value]
        self.median_jeda_: float = (
            float(np.median(valid_jeda)) if valid_jeda.size > 0 else 0.0
        )
        return self

    def transform(self, X: Any) -> np.ndarray:
        """Menerapkan transformasi sentinel `Rata_Jeda_Hari` ke matriks fitur."""
        arr = self._extract_feature_matrix(X).copy()
        if self.sentinel_strategy == "raw":
            return arr

        freq = arr[:, _FREQUENCY_IDX]
        jeda = arr[:, _RATA_JEDA_IDX]
        is_sentinel = jeda == self.sentinel_value
        is_single_visit = ((freq == 1.0) | is_sentinel).astype(np.float64)

        if self.sentinel_strategy == "indicator_median":
            jeda[is_sentinel] = self.median_jeda_
            arr[:, _RATA_JEDA_IDX] = jeda

        return np.column_stack([arr, is_single_visit])

    def get_feature_names_out(
        self, input_features: Sequence[str] | None = None
    ) -> np.ndarray:
        """Mengembalikan daftar nama fitur keluaran untuk kompatibilitas scikit-learn."""
        base = list(CHURN_FEATURE_COLUMNS)
        if self.sentinel_strategy != "raw":
            base.append("is_single_visit")
        return np.asarray(base, dtype=object)


def build_churn_preprocessing_pipeline(
    sentinel_strategy: str = "indicator_median",
) -> Pipeline:
    """Membangun scikit-learn Pipeline untuk prapemrosesan fitur churn.

    Seluruh 11 fitur sudah numerik sehingga hanya menggunakan `StandardScaler`
    setelah penanganan sentinel tanpa `OneHotEncoder`.
    """
    return Pipeline(
        steps=[
            (
                "feature_prep",
                ChurnFeaturePreprocessor(sentinel_strategy=sentinel_strategy),
            ),
            ("scaler", StandardScaler()),
        ]
    )
