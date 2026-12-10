import math
import os
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Tuple
from app.schemas.chat import IntentEnum
from app.services.churn_model import _patch_sklearn_compat
from app.services.preprocessor import preprocessor
from app.services.fallbacks.offline_fallback import rule_based_intent_fallback


class RoutingZone(str, Enum):
    """Zona routing adaptif berbasis Uncertainty-Driven LLM Routing (UDRIL)."""

    FAST_REJECT_OOD = "FAST_REJECT_OOD"
    FAST_PATH_IN_DOMAIN = "FAST_PATH_IN_DOMAIN"
    UNCERTAIN_ESCALATE = "UNCERTAIN_ESCALATE"


@dataclass(frozen=True)
class IntentUncertaintyResult:
    """Hasil inferensi intent lengkap dengan metrik ketidakpastian & zona UDRIL."""

    top_intent: IntentEnum
    confidence: float
    second_intent: IntentEnum
    second_confidence: float
    margin: float
    normalized_entropy: float
    probabilities: Dict[str, float]
    zone: RoutingZone
    is_fallback: bool


class IntentClassifierService:
    """
    Layanan inferensi model klasifikasi intent buatan sendiri.
    Memuat bobot model hasil pelatihan (.joblib) dari direktori app/models/weights/.
    """

    def __init__(
        self,
        model_path: str = "app/models/weights/intent_model.joblib",
        confidence_threshold: float = 0.35,
    ):
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.model = None
        self._load_trained_model()

    def _load_trained_model(self):
        # Muat bobot model pipeline scikit-learn jika sudah tersedia
        if os.path.exists(self.model_path):
            try:
                import joblib
                self.model = joblib.load(self.model_path)
                _patch_sklearn_compat(self.model)
                print(f"[IntentClassifier] Model berhasil dimuat dari: {self.model_path}")
            except Exception as e:
                print(f"[IntentClassifier Error] Gagal memuat bobot model: {e}")
                self.model = None
        else:
            self.model = None

    @property
    def is_loaded(self) -> bool:
        """Apakah model klasifikasi intent terlatih sudah dimuat."""
        return self.model is not None

    def predict(self, raw_text: str) -> Tuple[IntentEnum, float, bool]:
        """
        Menghasilkan prediksi intent dari teks chat.
        Mengembalikan tuple: (IntentEnum, confidence_score, is_fallback)
        """
        normalized_text, _ = preprocessor.preprocess_pipeline(raw_text)

        # 1. Jalankan inferensi jika model hasil pelatihan sudah tersedia
        if self.model is not None:
            try:
                predicted_label = self.model.predict([normalized_text])[0]
                probabilities = self.model.predict_proba([normalized_text])[0]
                confidence = float(max(probabilities))
                if confidence < self.confidence_threshold:
                    return IntentEnum.OUT_OF_DOMAIN, confidence, False
                return IntentEnum(predicted_label), confidence, False
            except Exception as err:
                print(f"[IntentClassifier Error] Gagal inferensi: {err}. Mengaktifkan fallback.")

        # 2. Jika model belum tersedia, alihkan ke fallback terisolasi
        intent, confidence = rule_based_intent_fallback(normalized_text)
        return intent, confidence, True

    def predict_with_uncertainty(self, raw_text: str) -> IntentUncertaintyResult:
        """
        Menghitung distribusi probabilitas, margin (p1 - p2), dan entropi Shannon
        ternormalisasi untuk menentukan zona UDRIL (Fast Reject, Fast Path, Escalate).
        """
        normalized_text, _ = preprocessor.preprocess_pipeline(raw_text)

        if self.model is not None:
            try:
                classes = [str(c) for c in self.model.classes_]
                probs_raw = [float(p) for p in self.model.predict_proba([normalized_text])[0]]
                prob_map = {cls_name: round(prob, 4) for cls_name, prob in zip(classes, probs_raw)}
                sorted_pairs = sorted(zip(classes, probs_raw), key=lambda item: item[1], reverse=True)

                top_label, p1 = sorted_pairs[0]
                second_label, p2 = sorted_pairs[1] if len(sorted_pairs) > 1 else (top_label, 0.0)
                margin = p1 - p2
                num_classes = max(len(classes), 2)
                normalized_entropy = (
                    -sum(p * math.log(max(p, 1e-12)) for p in probs_raw)
                    / math.log(num_classes)
                )

                top_intent = IntentEnum(top_label)
                second_intent = IntentEnum(second_label)

                # Ambang terkalibrasi empiris pada intent_model.joblib
                if (
                    top_intent == IntentEnum.OUT_OF_DOMAIN
                    and p1 >= 0.70
                    and margin >= 0.50
                    and normalized_entropy <= 0.63
                ):
                    zone = RoutingZone.FAST_REJECT_OOD
                elif (
                    top_intent != IntentEnum.OUT_OF_DOMAIN
                    and p1 >= 0.72
                    and margin >= 0.40
                    and normalized_entropy <= 0.55
                ):
                    zone = RoutingZone.FAST_PATH_IN_DOMAIN
                else:
                    zone = RoutingZone.UNCERTAIN_ESCALATE

                return IntentUncertaintyResult(
                    top_intent=top_intent,
                    confidence=round(p1, 4),
                    second_intent=second_intent,
                    second_confidence=round(p2, 4),
                    margin=round(margin, 4),
                    normalized_entropy=round(normalized_entropy, 4),
                    probabilities=prob_map,
                    zone=zone,
                    is_fallback=False,
                )
            except Exception as err:
                print(f"[IntentClassifier Error] Gagal inferensi uncertainty: {err}. Fallback aktif.")

        intent, confidence = rule_based_intent_fallback(normalized_text)
        return IntentUncertaintyResult(
            top_intent=intent,
            confidence=round(float(confidence), 4),
            second_intent=intent,
            second_confidence=0.0,
            margin=0.0,
            normalized_entropy=1.0,
            probabilities={intent.value: round(float(confidence), 4)},
            zone=RoutingZone.UNCERTAIN_ESCALATE,
            is_fallback=True,
        )


intent_service = IntentClassifierService()
