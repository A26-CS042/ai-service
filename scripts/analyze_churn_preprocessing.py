"""
Skrip Validasi, Analisis Keseimbangan Kelas, & Ekspor Pipeline Churn (CS042-59)
===============================================================================
Menjalankan seluruh rangkaian verifikasi dan eksperimen CS042-59 tanpa kebocoran data:
  1. Validasi integritas dataset DS (dataset_churn_customer.csv, churn_train.csv, churn_test.csv).
  2. Analisis proporsi kelas target Churn pada full, train, dan test.
  3. Analisis nilai sentinel Rata_Jeda_Hari = -1.0 pada data latih.
  4. Evaluasi cross-validation (StratifiedKFold 5-fold, khusus churn_train.csv) untuk
     membandingkan strategi sentinel dan penanganan mild imbalance (None vs
     class_weight='balanced' vs SMOTE di dalam fold latih).
  5. Melatih pipeline preprocessing pada churn_train.csv dan menyimpannya ke
     app/models/weights/churn_preprocessor.joblib.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.services.churn_preprocessor import (  # noqa: E402
    CHURN_FEATURE_COLUMNS,
    SENTINEL_RATA_JEDA_HARI,
    build_churn_preprocessing_pipeline,
    load_churn_csv,
)

RAW_DIR = ROOT_DIR / "data" / "raw"
PREPROCESSOR_OUT_PATH = ROOT_DIR / "app" / "models" / "weights" / "churn_preprocessor.joblib"


def apply_smote_binary(
    X: np.ndarray,
    y: np.ndarray,
    k_neighbors: int = 5,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Implementasi SMOTE ringan berbasis NumPy khusus pada data latih per fold."""
    rng = np.random.default_rng(random_state)
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) != 2 or counts[0] == counts[1]:
        return X, y

    minority_class = classes[int(np.argmin(counts))]
    n_to_generate = int(counts.max() - counts.min())
    X_min = X[y == minority_class]

    distances = np.linalg.norm(X_min[:, None, :] - X_min[None, :, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    k = min(k_neighbors, len(X_min) - 1)
    nn_indices = np.argsort(distances, axis=1)[:, :k]

    synthetic_samples = []
    for _ in range(n_to_generate):
        idx = int(rng.integers(0, len(X_min)))
        neighbor_idx = int(rng.choice(nn_indices[idx]))
        alpha = float(rng.random())
        synthetic_samples.append(X_min[idx] + alpha * (X_min[neighbor_idx] - X_min[idx]))

    X_resampled = np.vstack([X, np.asarray(synthetic_samples, dtype=np.float64)])
    y_resampled = np.concatenate([y, np.full(n_to_generate, minority_class, dtype=y.dtype)])
    return X_resampled, y_resampled


def evaluate_cv(
    X: np.ndarray,
    y: np.ndarray,
    sentinel_strategy: str,
    balance_strategy: str,
    classifier_factory: Callable[[], object],
) -> dict[str, float]:
    """Menjalankan 5-fold StratifiedKFold CV strictly pada churn_train.csv."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    metrics: dict[str, list[float]] = {
        "f1_churn": [],
        "f1_aktif": [],
        "recall_churn": [],
        "recall_aktif": [],
        "precision_churn": [],
        "roc_auc": [],
    }

    for train_idx, val_idx in skf.split(X, y):
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_va, y_va = X[val_idx], y[val_idx]

        preprocessor = build_churn_preprocessing_pipeline(sentinel_strategy=sentinel_strategy)
        X_tr_scaled = preprocessor.fit_transform(X_tr)
        X_va_scaled = preprocessor.transform(X_va)

        if balance_strategy == "smote":
            X_tr_scaled, y_tr = apply_smote_binary(X_tr_scaled, y_tr, random_state=42)

        clf = classifier_factory()
        clf.fit(X_tr_scaled, y_tr)
        preds = clf.predict(X_va_scaled)
        probs = clf.predict_proba(X_va_scaled)[:, 1]

        metrics["f1_churn"].append(float(f1_score(y_va, preds, pos_label=1)))
        metrics["f1_aktif"].append(float(f1_score(y_va, preds, pos_label=0)))
        metrics["recall_churn"].append(float(recall_score(y_va, preds, pos_label=1)))
        metrics["recall_aktif"].append(float(recall_score(y_va, preds, pos_label=0)))
        metrics["precision_churn"].append(float(precision_score(y_va, preds, pos_label=1)))
        metrics["roc_auc"].append(float(roc_auc_score(y_va, probs)))

    return {k: float(np.mean(v)) for k, v in metrics.items()}


def main() -> None:
    X_full, y_full, meta_full = load_churn_csv(RAW_DIR / "dataset_churn_customer.csv")
    X_train, y_train, meta_train = load_churn_csv(RAW_DIR / "churn_train.csv")
    X_test, y_test, meta_test = load_churn_csv(RAW_DIR / "churn_test.csv")

    train_names = {row["Nama_Pelanggan"] for row in meta_train}
    test_names = {row["Nama_Pelanggan"] for row in meta_test}
    overlap = train_names.intersection(test_names)

    print("=== 1. VALIDASI DATASET CHURN DS ===")
    for label, X_arr, y_arr in [
        ("dataset_churn_customer.csv", X_full, y_full),
        ("churn_train.csv", X_train, y_train),
        ("churn_test.csv", X_test, y_test),
    ]:
        n_total = len(y_arr)
        n_churn = int((y_arr == 1).sum())
        n_aktif = int((y_arr == 0).sum())
        print(
            f"- {label}: {n_total} baris, {X_arr.shape[1]} fitur | "
            f"Churn={n_churn} ({n_churn / n_total:.2%}) vs "
            f"Aktif={n_aktif} ({n_aktif / n_total:.2%}) | "
            f"Rasio={n_churn / n_aktif:.2f}:1 | NaN={int(np.isnan(X_arr).sum())}"
        )
    print(f"- Overlap pelanggan train vs test: {len(overlap)}")
    assert len(X_train) + len(X_test) == len(X_full)
    assert len(overlap) == 0

    freq_idx = CHURN_FEATURE_COLUMNS.index("Frequency")
    jeda_idx = CHURN_FEATURE_COLUMNS.index("Rata_Jeda_Hari")
    sentinel_mask = X_train[:, jeda_idx] == SENTINEL_RATA_JEDA_HARI
    freq1_mask = X_train[:, freq_idx] == 1.0
    non_sentinel_jeda = X_train[~sentinel_mask, jeda_idx]

    print("\n=== 2. ANALISIS SENTINEL Rata_Jeda_Hari = -1.0 (TRAIN) ===")
    print(f"- Baris Frequency == 1: {int(freq1_mask.sum())} | Churn rate: {y_train[freq1_mask].mean():.2%}")
    print(f"- Baris Frequency > 1 : {int((~freq1_mask).sum())} | Churn rate: {y_train[~freq1_mask].mean():.2%}")
    print(f"- Baris Rata_Jeda_Hari == -1.0: {int(sentinel_mask.sum())} (termasuk 1 kasus Frequency=2 same-day)")
    print(f"- Median Rata_Jeda_Hari non-sentinel (train): {np.median(non_sentinel_jeda):.2f} hari")

    print("\n=== 3. EKSPERIMEN SENTINEL HANDLING (5-Fold StratifiedKFold Train) ===")
    for strat in ("raw", "indicator_keep", "indicator_median"):
        res = evaluate_cv(
            X_train,
            y_train,
            sentinel_strategy=strat,
            balance_strategy="none",
            classifier_factory=lambda: LogisticRegression(max_iter=1000, random_state=42),
        )
        print(
            f"LogReg | {strat:16s} -> F1(1)={res['f1_churn']:.4f}, "
            f"F1(0)={res['f1_aktif']:.4f}, Rec(0)={res['recall_aktif']:.4f}, AUC={res['roc_auc']:.4f}"
        )

    print("\n=== 4. EKSPERIMEN KESEIMBANGAN KELAS (5-Fold StratifiedKFold Train) ===")
    configs = [
        ("LogReg | None", "none", lambda: LogisticRegression(max_iter=1000, random_state=42)),
        ("LogReg | class_weight='balanced'", "none", lambda: LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ("LogReg | SMOTE (train-fold)", "smote", lambda: LogisticRegression(max_iter=1000, random_state=42)),
        ("RandomForest | None", "none", lambda: RandomForestClassifier(n_estimators=100, random_state=42)),
        ("RandomForest | class_weight='balanced'", "none", lambda: RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42)),
        ("RandomForest | SMOTE (train-fold)", "smote", lambda: RandomForestClassifier(n_estimators=100, random_state=42)),
        ("GradBoost | None", "none", lambda: GradientBoostingClassifier(random_state=42)),
        ("GradBoost | SMOTE (train-fold)", "smote", lambda: GradientBoostingClassifier(random_state=42)),
    ]
    for label, bal_mode, factory in configs:
        res = evaluate_cv(
            X_train,
            y_train,
            sentinel_strategy="indicator_median",
            balance_strategy=bal_mode,
            classifier_factory=factory,
        )
        print(
            f"{label:38s} | F1(1)={res['f1_churn']:.4f} | F1(0)={res['f1_aktif']:.4f} | "
            f"Rec(1)={res['recall_churn']:.4f} | Rec(0)={res['recall_aktif']:.4f} | "
            f"Prec(1)={res['precision_churn']:.4f} | AUC={res['roc_auc']:.4f}"
        )

    pipeline = build_churn_preprocessing_pipeline(sentinel_strategy="indicator_median")
    pipeline.fit(X_train)
    os.makedirs(PREPROCESSOR_OUT_PATH.parent, exist_ok=True)
    joblib.dump(pipeline, PREPROCESSOR_OUT_PATH)
    print(f"\n=== 5. PIPELINE DISIMPAN ===\n- Path: {PREPROCESSOR_OUT_PATH}")
    print(f"- Output features ({len(pipeline.get_feature_names_out())}): {list(pipeline.get_feature_names_out())}")
    print(f"- Learned median Rata_Jeda_Hari: {pipeline.named_steps['feature_prep'].median_jeda_:.2f}")


if __name__ == "__main__":
    main()
