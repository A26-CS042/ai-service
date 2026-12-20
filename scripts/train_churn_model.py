"""
Skrip Pelatihan, Penyetelan Hyperparameter & Komparasi Model Churn (CS042-42)
=============================================================================
Melatih minimal 3 model klasifikasi Machine Learning pada ``churn_train.csv``,
melakukan penyetelan hyperparameter (GridSearchCV / StratifiedKFold 5-fold),
mengevaluasi pada held-out test set ``churn_test.csv`` (46 baris), dan
menyimpan model terbaik ke ``app/models/weights/churn_model.joblib``.

Acceptance Criteria:
  - Eksperimen min. 3 model: Logistic Regression, Random Forest, Gradient Boosting
  - Hyperparameter tuning via GridSearchCV (StratifiedKFold 5-fold, khusus train)
  - Target: F1-Score >= 0.75 pada held-out churn_test.csv
  - Ekspor model terbaik + hasil JSON ke app/models/weights/

Issue: CS042-42 (sub-issue CS042-14)
Author: Muhammad Ilham Fadly (AE)
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

# Suppress sklearn FutureWarning untuk output yang bersih saat reproduksi
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.services.churn_preprocessor import (  # noqa: E402
    build_churn_preprocessing_pipeline,
    load_churn_csv,
)

RAW_DIR = ROOT_DIR / "data" / "raw"
WEIGHTS_DIR = ROOT_DIR / "app" / "models" / "weights"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
MODEL_OUT_PATH = WEIGHTS_DIR / "churn_model.joblib"
RESULTS_OUT_PATH = ARTIFACTS_DIR / "churn_evaluation_summary.json"

RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# 1. Definisi Model & Grid Hyperparameter
# ---------------------------------------------------------------------------

def get_model_configs() -> list[dict[str, Any]]:
    """Mengembalikan konfigurasi 3 model beserta grid hyperparameter."""
    return [
        {
            "name": "Logistic Regression",
            "short": "lr",
            "estimator": LogisticRegression(
                class_weight="balanced",
                solver="lbfgs",
                max_iter=2000,
                random_state=RANDOM_STATE,
            ),
            "param_grid": {
                "classifier__C": [0.01, 0.1, 1.0, 10.0],
            },
        },
        {
            "name": "Random Forest",
            "short": "rf",
            "estimator": RandomForestClassifier(
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            "param_grid": {
                "classifier__n_estimators": [100, 200, 300],
                "classifier__max_depth": [3, 5, 7, None],
                "classifier__min_samples_split": [2, 5],
            },
        },
        {
            "name": "Gradient Boosting",
            "short": "gb",
            "estimator": GradientBoostingClassifier(
                random_state=RANDOM_STATE,
            ),
            "param_grid": {
                "classifier__n_estimators": [100, 200, 300],
                "classifier__max_depth": [3, 5, 7],
                "classifier__learning_rate": [0.01, 0.1, 0.2],
                "classifier__subsample": [0.8, 1.0],
            },
        },
    ]


# ---------------------------------------------------------------------------
# 2. Pipeline Builder (Preprocessing CS042-59 + Classifier)
# ---------------------------------------------------------------------------

def build_full_pipeline(classifier: Any) -> Pipeline:
    """Menggabungkan pipeline preprocessing CS042-59 dengan classifier.

    Urutan step:
      1. feature_prep  — ChurnFeaturePreprocessor (sentinel + is_single_visit)
      2. scaler         — StandardScaler
      3. classifier     — model klasifikasi
    """
    preprocessing = build_churn_preprocessing_pipeline(
        sentinel_strategy="indicator_median"
    )
    return Pipeline(
        steps=[
            ("feature_prep", preprocessing.named_steps["feature_prep"]),
            ("scaler", preprocessing.named_steps["scaler"]),
            ("classifier", classifier),
        ]
    )


# ---------------------------------------------------------------------------
# 3. Pelatihan & Tuning (GridSearchCV + StratifiedKFold)
# ---------------------------------------------------------------------------

def train_and_tune(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> list[dict[str, Any]]:
    """Melatih, men-tune, dan mengevaluasi setiap model."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results: list[dict[str, Any]] = []

    for config in get_model_configs():
        print(f"\n{'='*70}")
        print(f"  Model: {config['name']}")
        print(f"{'='*70}")

        pipeline = build_full_pipeline(config["estimator"])

        # --- GridSearchCV pada data latih ---
        grid = GridSearchCV(
            estimator=pipeline,
            param_grid=config["param_grid"],
            scoring="f1",
            cv=cv,
            n_jobs=-1,
            refit=True,
            return_train_score=True,
        )
        grid.fit(X_train, y_train)

        best_pipeline = grid.best_estimator_
        best_params = grid.best_params_
        cv_f1_mean = grid.best_score_
        cv_f1_std = grid.cv_results_["std_test_score"][grid.best_index_]

        print(f"  Best CV F1 (5-fold): {cv_f1_mean:.4f} +/- {cv_f1_std:.4f}")
        print(f"  Best Params: {best_params}")

        # --- Evaluasi pada held-out test set ---
        y_pred = best_pipeline.predict(X_test)
        y_proba = best_pipeline.predict_proba(X_test)[:, 1]

        test_f1_churn = f1_score(y_test, y_pred, pos_label=1)
        test_f1_aktif = f1_score(y_test, y_pred, pos_label=0)
        test_precision_churn = precision_score(y_test, y_pred, pos_label=1)
        test_precision_aktif = precision_score(y_test, y_pred, pos_label=0)
        test_recall_churn = recall_score(y_test, y_pred, pos_label=1)
        test_recall_aktif = recall_score(y_test, y_pred, pos_label=0)
        test_roc_auc = roc_auc_score(y_test, y_proba)

        print(f"\n  === Held-Out Test Set (n={len(y_test)}) ===")
        print(f"  F1 (Churn=1):      {test_f1_churn:.4f}")
        print(f"  F1 (Aktif=0):      {test_f1_aktif:.4f}")
        print(f"  Precision (Churn): {test_precision_churn:.4f}")
        print(f"  Precision (Aktif): {test_precision_aktif:.4f}")
        print(f"  Recall (Churn):    {test_recall_churn:.4f}")
        print(f"  Recall (Aktif):    {test_recall_aktif:.4f}")
        print(f"  ROC-AUC:           {test_roc_auc:.4f}")
        print(f"\n{classification_report(y_test, y_pred, target_names=['Aktif (0)', 'Churn (1)'])}")

        result = {
            "name": config["name"],
            "short": config["short"],
            "best_params": {k: v for k, v in best_params.items()},
            "cv_f1_mean": round(cv_f1_mean, 4),
            "cv_f1_std": round(cv_f1_std, 4),
            "test_f1_churn": round(test_f1_churn, 4),
            "test_f1_aktif": round(test_f1_aktif, 4),
            "test_precision_churn": round(test_precision_churn, 4),
            "test_precision_aktif": round(test_precision_aktif, 4),
            "test_recall_churn": round(test_recall_churn, 4),
            "test_recall_aktif": round(test_recall_aktif, 4),
            "test_roc_auc": round(test_roc_auc, 4),
            "pipeline": best_pipeline,
        }
        results.append(result)

    return results


# ---------------------------------------------------------------------------
# 4. Pemilihan & Ekspor Model Terbaik
# ---------------------------------------------------------------------------

def select_best_model(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Memilih model terbaik: F1 Churn tertinggi, ROC-AUC sebagai tiebreaker."""
    return max(results, key=lambda r: (r["test_f1_churn"], r["test_roc_auc"]))


def export_results(results: list[dict[str, Any]], best: dict[str, Any]) -> None:
    """Menyimpan hasil training ke JSON (tanpa pipeline object)."""
    export = {
        "issue": "CS042-42",
        "best_model": best["name"],
        "target_f1": 0.75,
        "target_met": best["test_f1_churn"] >= 0.75,
        "models": [
            {k: v for k, v in r.items() if k != "pipeline"} for r in results
        ],
        "artifacts": {
            "model_weights": MODEL_OUT_PATH.relative_to(ROOT_DIR).as_posix(),
            "confusion_matrices": "artifacts/confusion_matrices_churn.png",
            "roc_curves": "artifacts/roc_curves_churn.png",
        },
    }
    RESULTS_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(export, f, indent=2, ensure_ascii=False)
    print(f"\n[OK] Hasil training disimpan ke: {RESULTS_OUT_PATH.relative_to(ROOT_DIR).as_posix()}")


# ---------------------------------------------------------------------------
# 5. Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 70)
    print("  CS042-42: Pelatihan & Komparasi Model Klasifikasi Churn")
    print("=" * 70)

    # --- Load dataset ---
    X_train, y_train, _ = load_churn_csv(RAW_DIR / "churn_train.csv")
    X_test, y_test, _ = load_churn_csv(RAW_DIR / "churn_test.csv")
    print(f"\nDataset dimuat: train={X_train.shape}, test={X_test.shape}")
    print(f"Distribusi train: Churn={int((y_train == 1).sum())}, Aktif={int((y_train == 0).sum())}")
    print(f"Distribusi test:  Churn={int((y_test == 1).sum())}, Aktif={int((y_test == 0).sum())}")

    # --- Train & Tune ---
    results = train_and_tune(X_train, y_train, X_test, y_test)

    # --- Select Best ---
    best = select_best_model(results)

    print(f"\n{'='*70}")
    print(f"  MODEL TERBAIK: {best['name']}")
    print(f"     F1 (Churn=1): {best['test_f1_churn']:.4f}")
    print(f"     F1 (Aktif=0): {best['test_f1_aktif']:.4f}")
    print(f"     ROC-AUC:      {best['test_roc_auc']:.4f}")
    print(f"     Params:       {best['best_params']}")
    print(f"{'='*70}")

    # --- Validasi target F1 >= 0.75 ---
    if best["test_f1_churn"] >= 0.75:
        print("\n[PASS] TARGET TERCAPAI: F1 (Churn=1) >= 0.75")
    else:
        print(f"\n[WARN] TARGET BELUM TERCAPAI: F1 (Churn=1) = {best['test_f1_churn']:.4f} < 0.75")

    # --- Ekspor model terbaik ---
    MODEL_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best["pipeline"], MODEL_OUT_PATH)
    print(f"[OK] Model terbaik disimpan ke: {MODEL_OUT_PATH.relative_to(ROOT_DIR).as_posix()}")

    # --- Ekspor hasil JSON ---
    export_results(results, best)

    # --- Print tabel komparasi markdown untuk README ---
    print(f"\n{'='*70}")
    print("  TABEL KOMPARASI (untuk README.md)")
    print(f"{'='*70}\n")
    header = (
        "| Model & Hyperparameter Terbaik | CV F1 (5-fold) | "
        "F1 (`Churn=1`) | F1 (`Aktif=0`) | Precision (`1`) | Recall (`1`) | "
        "Precision (`0`) | Recall (`0`) | ROC-AUC | Terpilih |"
    )
    sep = "|---|---|---|---|---|---|---|---|---|---|"
    print(header)
    print(sep)
    for r in results:
        marker = "**terbaik**" if r["name"] == best["name"] else ""
        # Format best params untuk tampilan ringkas
        short_params = ", ".join(
            f"`{k.split('__')[1]}={v}`" for k, v in r["best_params"].items()
        )
        print(
            f"| **{r['name']}** ({short_params}) "
            f"| {r['cv_f1_mean']:.4f} +/- {r['cv_f1_std']:.4f} "
            f"| {r['test_f1_churn']:.4f} "
            f"| {r['test_f1_aktif']:.4f} "
            f"| {r['test_precision_churn']:.4f} "
            f"| {r['test_recall_churn']:.4f} "
            f"| {r['test_precision_aktif']:.4f} "
            f"| {r['test_recall_aktif']:.4f} "
            f"| {r['test_roc_auc']:.4f} "
            f"| {marker} |"
        )


if __name__ == "__main__":
    main()
