"""
Unit Test Validasi Dataset & Pipeline Preprocessing Customer Churn (CS042-59)
============================================================================
Memverifikasi kepatuhan acceptance criteria CS042-59:
  - Integritas 3 dataset DS: dataset_churn_customer.csv (226), churn_train.csv (180),
    churn_test.csv (46), 0 NaN, dan 0 overlap pelanggan antara train dan test.
  - Proporsi keseimbangan kelas: 104 Churn vs 76 Aktif (train) dan 27 vs 19 (test).
  - Penurunan kolom non-fitur (Nama_Pelanggan, Transaksi_Pertama, Transaksi_Terakhir).
  - Penanganan sentinel Rata_Jeda_Hari = -1.0 tanpa kebocoran data dari test set.
  - Penskalaan StandardScaler pada fitur numerik tanpa OneHotEncoder.
  - Serialisasi & inferensi konsisten via .joblib termasuk kompatibilitas payload API.
"""

from __future__ import annotations

import csv
import os
import tempfile

import joblib
import numpy as np
import pytest

from app.schemas.churn import ChurnRequest
from app.services.churn_preprocessor import (
    CHURN_FEATURE_COLUMNS,
    CHURN_NON_FEATURE_COLUMNS,
    ChurnFeaturePreprocessor,
    build_churn_preprocessing_pipeline,
    load_churn_csv,
)

DATA_FULL_CSV = "data/raw/dataset_churn_customer.csv"
DATA_TRAIN_CSV = "data/raw/churn_train.csv"
DATA_TEST_CSV = "data/raw/churn_test.csv"
PREPROCESSOR_JOBLIB = "app/models/weights/churn_preprocessor.joblib"


def test_churn_dataset_files_and_integrity():
    """Memverifikasi keberadaan file CSV, jumlah baris, 0 NaN, dan 0 kebocoran split."""
    for path in (DATA_FULL_CSV, DATA_TRAIN_CSV, DATA_TEST_CSV):
        assert os.path.exists(path), f"Dataset tidak ditemukan: {path}"

    X_full, y_full, meta_full = load_churn_csv(DATA_FULL_CSV)
    X_train, y_train, meta_train = load_churn_csv(DATA_TRAIN_CSV)
    X_test, y_test, meta_test = load_churn_csv(DATA_TEST_CSV)

    assert X_full.shape == (226, 11)
    assert X_train.shape == (180, 11)
    assert X_test.shape == (46, 11)
    assert not np.isnan(X_full).any()
    assert not np.isnan(X_train).any()
    assert not np.isnan(X_test).any()

    train_customers = {row["Nama_Pelanggan"] for row in meta_train}
    test_customers = {row["Nama_Pelanggan"] for row in meta_test}
    full_customers = {row["Nama_Pelanggan"] for row in meta_full}

    assert len(train_customers) == 180
    assert len(test_customers) == 46
    assert len(train_customers.intersection(test_customers)) == 0
    assert train_customers.union(test_customers) == full_customers


def test_churn_class_balance_counts():
    """Memverifikasi rasio kelas target Churn pada train (104 vs 76) dan test (27 vs 19)."""
    _, y_train, _ = load_churn_csv(DATA_TRAIN_CSV)
    _, y_test, _ = load_churn_csv(DATA_TEST_CSV)

    assert int((y_train == 1).sum()) == 104
    assert int((y_train == 0).sum()) == 76
    assert int((y_test == 1).sum()) == 27
    assert int((y_test == 0).sum()) == 19


def test_dataframe_like_drops_non_feature_columns():
    """Memverifikasi kolom non-fitur dibuang saat menerima input tabular berkolom."""

    class _TabularInput:
        def __init__(self, rows: list[dict[str, str]]) -> None:
            self.columns = list(rows[0].keys())
            self._rows = rows

        def __getitem__(self, cols: list[str]) -> list[list[float]]:
            return [[float(row[c]) for c in cols] for row in self._rows]

    with open(DATA_TRAIN_CSV, mode="r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    tabular = _TabularInput(rows)
    for col in CHURN_NON_FEATURE_COLUMNS:
        assert col in tabular.columns

    prep = ChurnFeaturePreprocessor(sentinel_strategy="indicator_median")
    X_transformed = prep.fit_transform(tabular)
    assert X_transformed.shape == (180, 12)
    assert list(prep.get_feature_names_out()) == [*CHURN_FEATURE_COLUMNS, "is_single_visit"]


def test_sentinel_handling_and_standard_scaler_without_leakage():
    """Memverifikasi penanganan sentinel Rata_Jeda_Hari = -1.0 dan StandardScaler."""
    X_train, _, _ = load_churn_csv(DATA_TRAIN_CSV)
    X_test, _, _ = load_churn_csv(DATA_TEST_CSV)

    pipeline = build_churn_preprocessing_pipeline(sentinel_strategy="indicator_median")
    X_train_scaled = pipeline.fit_transform(X_train)
    X_test_scaled = pipeline.transform(X_test)

    assert X_train_scaled.shape == (180, 12)
    assert X_test_scaled.shape == (46, 12)

    # Tidak ada nilai sentinel -1.0 mentah yang tersisa setelah feature_prep
    prep_only = pipeline.named_steps["feature_prep"]
    X_train_prep = prep_only.transform(X_train)
    jeda_idx = CHURN_FEATURE_COLUMNS.index("Rata_Jeda_Hari")
    assert not np.any(X_train_prep[:, jeda_idx] == -1.0)
    assert np.isclose(prep_only.median_jeda_, 9.8, atol=1e-6)

    # StandardScaler menghasilkan mean ~ 0 dan std ~ 1 pada data latih
    assert np.allclose(X_train_scaled.mean(axis=0), 0.0, atol=1e-9)
    assert np.allclose(X_train_scaled.std(axis=0), 1.0, atol=1e-9)

    # Pastikan tidak ada OneHotEncoder pada pipeline
    step_names = [type(step).__name__ for _, step in pipeline.steps]
    assert "OneHotEncoder" not in step_names
    assert "StandardScaler" in step_names


def test_pipeline_joblib_serialization_and_api_payload_compatibility():
    """Memverifikasi serialisasi .joblib dan kesesuaian input 2D ChurnRequest."""
    X_train, _, _ = load_churn_csv(DATA_TRAIN_CSV)
    pipeline = build_churn_preprocessing_pipeline(sentinel_strategy="indicator_median")
    pipeline.fit(X_train)

    payload = ChurnRequest(
        frequency=1,
        total_belanja_rp=50000.0,
        rata_belanja_rp=50000.0,
        total_berat_kg=7.0,
        rata_berat_kg=7.0,
        rasio_express_kilat=0.0,
        rasio_satuan=0.0,
        freq_layanan_tambahan=0,
        rata_jeda_hari=-1.0,
        recency_hari=45,
        tenure_hari=0,
    )
    api_row = [
        [
            payload.frequency,
            payload.total_belanja_rp,
            payload.rata_belanja_rp,
            payload.total_berat_kg,
            payload.rata_berat_kg,
            payload.rasio_express_kilat,
            payload.rasio_satuan,
            payload.freq_layanan_tambahan,
            payload.rata_jeda_hari,
            payload.recency_hari,
            payload.tenure_hari,
        ]
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = os.path.join(tmpdir, "churn_preprocessor.joblib")
        joblib.dump(pipeline, tmp_path)
        loaded_tmp = joblib.load(tmp_path)
        assert np.allclose(pipeline.transform(api_row), loaded_tmp.transform(api_row))

    if os.path.exists(PREPROCESSOR_JOBLIB):
        saved_pipe = joblib.load(PREPROCESSOR_JOBLIB)
        assert np.allclose(pipeline.transform(api_row), saved_pipe.transform(api_row))


def test_invalid_inputs_raise_value_error():
    """Memverifikasi validasi error untuk strategi sentinel atau dimensi input salah."""
    with pytest.raises(ValueError):
        build_churn_preprocessing_pipeline(sentinel_strategy="unknown").fit(np.zeros((2, 11)))

    prep = build_churn_preprocessing_pipeline()
    with pytest.raises(ValueError):
        prep.fit(np.zeros((2, 5)))
