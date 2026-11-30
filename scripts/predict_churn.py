"""Skrip inferensi mandiri & validasi metrik model Customer Churn JB Laundry (CS042-43)."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
from typing import Any

from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.schemas.churn import ChurnRequest

with redirect_stdout(sys.stderr):
    from app.services.churn_model import ChurnModelService
    from app.services.churn_preprocessor import CHURN_FEATURE_COLUMNS, load_churn_csv

DEFAULT_MODEL_PATH = str(PROJECT_ROOT / "app/models/weights/churn_model.joblib")
DEFAULT_TEST_CSV = str(PROJECT_ROOT / "data/raw/churn_test.csv")

DS_FEATURE_MAP: dict[str, str] = {
    "Frequency": "frequency",
    "Total_Belanja_Rp": "total_belanja_rp",
    "Rata_Belanja_Rp": "rata_belanja_rp",
    "Total_Berat_kg": "total_berat_kg",
    "Rata_Berat_kg": "rata_berat_kg",
    "Rasio_Express_Kilat": "rasio_express_kilat",
    "Rasio_Satuan": "rasio_satuan",
    "Freq_Layanan_Tambahan": "freq_layanan_tambahan",
    "Rata_Jeda_Hari": "rata_jeda_hari",
    "Recency_Hari": "recency_hari",
    "Tenure_Hari": "tenure_hari",
}
_INT_FIELDS = {"frequency", "freq_layanan_tambahan", "recency_hari", "tenure_hari"}

DEMO_PROFILES: list[dict[str, Any]] = [
    {
        "profile_name": "single_visit_high_recency",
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
    },
    {
        "profile_name": "occasional_medium_risk",
        "Frequency": 3,
        "Total_Belanja_Rp": 180000.0,
        "Rata_Belanja_Rp": 60000.0,
        "Total_Berat_kg": 15.0,
        "Rata_Berat_kg": 5.0,
        "Rasio_Express_Kilat": 0.33,
        "Rasio_Satuan": 0.0,
        "Freq_Layanan_Tambahan": 1,
        "Rata_Jeda_Hari": 18.5,
        "Recency_Hari": 35,
        "Tenure_Hari": 40,
    },
    {
        "profile_name": "loyal_active_customer",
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
    },
]


def _load_service(model_path: str | Path) -> ChurnModelService:
    """Inisialisasi ChurnModelService sambil mengarahkan log loader ke stderr agar stdout tetap JSON valid."""
    with redirect_stdout(sys.stderr):
        return ChurnModelService(model_path=model_path)


def normalize_ds_features(payload: dict[str, Any]) -> dict[str, Any]:
    """Konversi dict fitur berformat kolom DS maupun snake_case menjadi kwargs ChurnRequest."""
    normalized: dict[str, Any] = {}
    for ds_col, snake_key in DS_FEATURE_MAP.items():
        if ds_col in payload:
            val = payload[ds_col]
        elif snake_key in payload:
            val = payload[snake_key]
        else:
            continue

        if snake_key in _INT_FIELDS and isinstance(val, float) and val.is_integer():
            val = int(val)
        normalized[snake_key] = val
    return normalized


def predict_profiles(
    profiles: list[dict[str, Any]],
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> list[dict[str, Any]]:
    """Jalankan inferensi model churn untuk daftar profil pelanggan."""
    service = _load_service(model_path)
    results: list[dict[str, Any]] = []

    for profile in profiles:
        req = ChurnRequest(**normalize_ds_features(profile))
        is_churn, churn_prob, risk_level, recommended_action, is_fallback = service.predict(req)

        entry: dict[str, Any] = {}
        if "profile_name" in profile:
            entry["profile_name"] = profile["profile_name"]
        entry.update(
            {
                "features": {ds_col: getattr(req, snake_key) for ds_col, snake_key in DS_FEATURE_MAP.items()},
                "is_churn": bool(is_churn),
                "churn_probability": round(float(churn_prob), 4),
                "risk_level": risk_level,
                "recommended_action": recommended_action,
                "is_fallback": bool(is_fallback),
            }
        )
        results.append(entry)

    return results


def evaluate_on_test_csv(
    test_csv_path: str | Path = DEFAULT_TEST_CSV,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    target_f1: float = 0.75,
) -> dict[str, Any]:
    """Validasi metrik uji pipeline .joblib terhadap dataset held-out churn_test.csv."""
    service = _load_service(model_path)
    if not service.is_loaded:
        raise RuntimeError(f"Gagal memuat pipeline model churn dari: {model_path}")

    X_test, y_test, _ = load_churn_csv(test_csv_path)

    y_pred: list[int] = []
    y_prob: list[float] = []
    any_fallback = False

    for row in X_test:
        payload = dict(zip(CHURN_FEATURE_COLUMNS, row.tolist()))
        req = ChurnRequest(**normalize_ds_features(payload))
        is_churn, churn_prob, _, _, is_fallback = service.predict(req)
        any_fallback = any_fallback or is_fallback
        y_pred.append(1 if is_churn else 0)
        y_prob.append(float(churn_prob))

    f1_val = round(float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)), 4)
    precision_val = round(float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)), 4)
    recall_val = round(float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)), 4)
    roc_auc_val = round(float(roc_auc_score(y_test, y_prob)), 4)

    return {
        "model_path": str(model_path),
        "test_csv": str(test_csv_path),
        "n_samples": int(len(y_test)),
        "f1_churn": f1_val,
        "precision_churn": precision_val,
        "recall_churn": recall_val,
        "roc_auc": roc_auc_val,
        "target_f1": float(target_f1),
        "target_met": bool(f1_val >= target_f1),
        "any_fallback": bool(any_fallback),
    }


def _parse_profiles_input(raw_json: str | None, input_file: str | None) -> tuple[list[dict[str, Any]], bool]:
    """Muat daftar profil input dari argumen JSON atau berkas JSON."""
    if raw_json is not None:
        loaded = json.loads(raw_json)
    elif input_file is not None:
        loaded = json.loads(Path(input_file).read_text(encoding="utf-8"))
    else:
        return DEMO_PROFILES, False

    if isinstance(loaded, dict):
        return [loaded], True
    if isinstance(loaded, list):
        return loaded, False
    raise ValueError("Input JSON harus berupa objek dict atau list of dict.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inferensi mandiri & validasi metrik model Customer Churn JB Laundry."
    )
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument(
        "--json",
        type=str,
        default=None,
        help="Payload JSON profil pelanggan (dict tunggal atau list dict; mendukung 11 kolom DS atau snake_case).",
    )
    input_group.add_argument(
        "--input-file",
        type=str,
        default=None,
        help="Path file JSON berisi profil pelanggan (dict tunggal atau list dict).",
    )
    input_group.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Validasi metrik uji F1-Score, Precision, Recall, dan ROC-AUC pada churn_test.csv.",
    )
    parser.add_argument(
        "--test-csv",
        type=str,
        default=DEFAULT_TEST_CSV,
        help="Path dataset uji held-out CSV.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=DEFAULT_MODEL_PATH,
        help="Path file bobot .joblib.",
    )
    args = parser.parse_args()

    if args.evaluate_test:
        summary = evaluate_on_test_csv(test_csv_path=args.test_csv, model_path=args.model_path)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        if not summary["target_met"] or summary["any_fallback"]:
            sys.exit(1)
        return

    profiles, single_item = _parse_profiles_input(args.json, args.input_file)
    output = predict_profiles(profiles, model_path=args.model_path)
    print(json.dumps(output[0] if single_item else output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
