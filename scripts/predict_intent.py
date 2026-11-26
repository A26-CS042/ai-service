"""Skrip inferensi mandiri model klasifikasi intent JB Laundry (CS042-15)."""

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.services.intent_classifier import IntentClassifierService

DEFAULT_MODEL_PATH = str(PROJECT_ROOT / "app/models/weights/intent_model.joblib")

DEMO_CHATS = [
    "Halo min, mau cuci reguler 5 kg bisa tolong jemput di Jl. Melati No. 12?",
    "Permisi kak, cucian nota 0412 atas nama Budi sudah selesai belum ya?",
    "Min pricelist cuci bed cover sama sepatu berapaan ya?",
    "Kak baju saya kemarin ada yang luntur sama kurang bersih nih",
    "Siapa presiden Republik Indonesia saat ini?",
]


def predict_texts(texts: list[str], model_path: str, threshold: float) -> list[dict]:
    """Jalankan inferensi intent untuk daftar teks chat."""
    service = IntentClassifierService(model_path=model_path, confidence_threshold=threshold)
    results = []
    for text in texts:
        intent, confidence, is_fallback = service.predict(text)
        results.append(
            {
                "text": text,
                "intent": intent.value,
                "confidence": round(confidence, 4),
                "is_fallback": is_fallback,
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Inferensi model klasifikasi intent WhatsApp JB Laundry.")
    parser.add_argument("--text", type=str, default=None, help="Teks pesan WhatsApp yang ingin diklasifikasikan.")
    parser.add_argument("--model-path", type=str, default=DEFAULT_MODEL_PATH, help="Path file bobot .joblib.")
    parser.add_argument("--threshold", type=float, default=0.35, help="Confidence threshold untuk guardrail OOD.")
    args = parser.parse_args()

    texts = [args.text] if args.text else DEMO_CHATS
    output = predict_texts(texts, model_path=args.model_path, threshold=args.threshold)
    print(json.dumps(output[0] if args.text else output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
