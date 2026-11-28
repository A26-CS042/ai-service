import os
from typing import Tuple
from app.schemas.chat import IntentEnum
from app.services.preprocessor import preprocessor
from app.services.fallbacks.offline_fallback import rule_based_intent_fallback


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
                print(f"[IntentClassifier] Model berhasil dimuat dari: {self.model_path}")
            except Exception as e:
                print(f"[IntentClassifier Error] Gagal memuat bobot model: {e}")
                self.model = None
        else:
            self.model = None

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


intent_service = IntentClassifierService()
