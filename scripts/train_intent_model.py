"""
Skrip Reproduksi Pelatihan & Re-export Model Klasifikasi Intent (CS042-15 / CS042-88)
===================================================================================
Mereplikasi pelatihan pipeline terbaik Model A2 (TF-IDF + Logistic Regression Tuned)
dari ``notebooks/CS042_15_Intent_Classifier_Colab.ipynb`` pada runtime ``scikit-learn``
produksi (``1.9.1`` / Python 3.12) agar bersih dari ``InconsistentVersionWarning``.

Usage:
    python scripts/train_intent_model.py
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import sklearn
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.services.preprocessor import preprocessor  # noqa: E402

DATA_DIR = ROOT_DIR / "data" / "processed"
MODEL_OUT_PATH = ROOT_DIR / "app" / "models" / "weights" / "intent_model.joblib"
SUMMARY_PATH = ROOT_DIR / "artifacts" / "intent_evaluation_summary.json"
RANDOM_STATE = 42


def _evaluate_split(pipeline: Pipeline, df: pd.DataFrame) -> dict[str, float]:
    """Evaluate intent pipeline accuracy and macro metrics on a processed split."""
    y_true = df["intent"].astype(str)
    y_pred = pipeline.predict(df["clean_text"])
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(
            float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "recall_macro": round(
            float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "f1_macro": round(
            float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
    }


def _load_split(name: str) -> pd.DataFrame:
    """Load a processed split CSV and apply uniform text preprocessing."""
    df = pd.read_csv(DATA_DIR / f"{name}.csv")
    df["clean_text"] = df["raw_text"].astype(str).apply(preprocessor.preprocess)
    return df


def train_and_export(
    model_out_path: Path = MODEL_OUT_PATH,
    summary_path: Path = SUMMARY_PATH,
) -> dict[str, Any]:
    """Train Model A2 (TF-IDF + LogisticRegression), verify metrics, and export .joblib."""
    train_df = _load_split("train")
    val_df = _load_split("val")
    test_df = _load_split("test")

    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 1), sublinear_tf=False, min_df=1)),
            ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )
    pipeline.fit(train_df["clean_text"], train_df["intent"].astype(str))

    val_metrics = _evaluate_split(pipeline, val_df)
    test_metrics = _evaluate_split(pipeline, test_df)

    if val_metrics["f1_macro"] < 0.90:
        raise RuntimeError(
            f"Validation Macro F1 ({val_metrics['f1_macro']:.4f}) di bawah ambang batas 0.90!"
        )
    if test_metrics["f1_macro"] < 0.94:
        raise RuntimeError(
            f"Test Macro F1 ({test_metrics['f1_macro']:.4f}) di bawah ambang batas 0.94!"
        )

    model_out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_out_path)

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always", InconsistentVersionWarning)
        reloaded = joblib.load(model_out_path)
    version_warnings = [
        w for w in caught_warnings if issubclass(w.category, InconsistentVersionWarning)
    ]
    if version_warnings:
        raise RuntimeError(
            f"Masih ditemukan InconsistentVersionWarning setelah re-export: {len(version_warnings)}"
        )

    # Uji prediksi ulang pada test_df setelah reload untuk memastikan deterministik
    reloaded_test = _evaluate_split(reloaded, test_df)
    if reloaded_test != test_metrics:
        raise RuntimeError("Metrik setelah reload joblib berbeda dari model terlatih!")

    versions_updated = False
    if summary_path.exists():
        raw_bytes = summary_path.read_bytes()
        newline_style = "\r\n" if b"\r\n" in raw_bytes else "\n"
        summary = json.loads(raw_bytes.decode("utf-8"))
        # Perbarui blok versions hanya bila metrik tetap konsisten dengan Model A2 pada summary
        val_matches = any(
            row.get("Model") == "Model A2: TF-IDF + LogReg (Tuned)"
            and abs(float(row.get("F1-Score (Macro)", 0.0)) - val_metrics["f1_macro"]) < 1e-6
            for row in summary.get("validation_results", [])
        )
        test_matches = any(
            row.get("Model") == "Model A2: TF-IDF + LogReg (Tuned)"
            and abs(float(row.get("F1-Score (Macro)", 0.0)) - test_metrics["f1_macro"]) < 1e-6
            for row in summary.get("test_results", [])
        )
        if val_matches and test_matches:
            summary["versions"] = {
                "python": sys.version.split()[0],
                "scikit_learn": sklearn.__version__,
                "joblib": joblib.__version__,
            }
            summary_path.write_text(
                json.dumps(summary, indent=2, ensure_ascii=False),
                encoding="utf-8",
                newline=newline_style,
            )
            versions_updated = True

    return {
        "model_path": str(model_out_path),
        "size_bytes": model_out_path.stat().st_size,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "version_warnings_count": len(version_warnings),
        "versions_updated": versions_updated,
        "versions": {
            "python": sys.version.split()[0],
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
    }


def main() -> None:
    report = train_and_export()
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
