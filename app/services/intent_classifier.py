import os
from typing import Tuple
from app.schemas.chat import IntentEnum
from app.services.preprocessor import preprocessor


class IntentClassifierService:
    """
    Layanan inferensi klasifikasi intensi pesan chat WhatsApp.
    Mendukung pemuatan model terlatih (.joblib) hasil training di Cycle 2,
    serta menyediakan fallback berbasis aturan cerdas jika model belum dimuat.
    """

    def __init__(self, model_path: str = "app/models/weights/intent_model.joblib"):
        self.model_path = model_path
        self.model = None
        self._load_model()

    def _load_model(self):
        """Memuat model Machine Learning terlatih jika berkas tersedia."""
        if os.path.exists(self.model_path):
            try:
                import joblib

                self.model = joblib.load(self.model_path)
                print(f"[IntentClassifier] Model berhasil dimuat dari: {self.model_path}")
            except Exception as e:
                print(f"[IntentClassifier Warning] Gagal memuat model: {e}. Menggunakan fallback.")
                self.model = None
        else:
            self.model = None

    def predict(self, raw_text: str) -> Tuple[IntentEnum, float, bool]:
        """
        Mengklasifikasikan intensi dari teks input.
        Mengembalikan: (IntentEnum, confidence_score, is_fallback)
        """
        normalized_text, _ = preprocessor.preprocess_pipeline(raw_text)

        # 1. Jika model terlatih sudah siap, jalankan inferensi model
        if self.model is not None:
            try:
                predicted_label = self.model.predict([normalized_text])[0]
                probabilities = self.model.predict_proba([normalized_text])[0]
                confidence = float(max(probabilities))
                return IntentEnum(predicted_label), confidence, False
            except Exception as err:
                print(f"[IntentClassifier Error] Inferensi model gagal: {err}. Beralih ke fallback.")

        # 2. Heuristik / Rule-Based Fallback untuk Cycle 1 sebelum model selesai dilatih
        lower = normalized_text.lower()

        # Deteksi Out-of-Domain (pertanyaan umum di luar konteks laundry)
        ood_keywords = [
            "presiden",
            "pemilu",
            "koding",
            "python",
            "resep",
            "masak",
            "cuaca",
            "relativitas",
            "saham",
            "sepak bola",
            "liga",
            "skor",
        ]
        if any(keyword in lower for keyword in ood_keywords):
            return IntentEnum.OUT_OF_DOMAIN, 0.90, True

        # Deteksi Keluhan
        complaint_keywords = [
            "komplain",
            "rusak",
            "luntur",
            "hilang",
            "robek",
            "bau",
            "kecewa",
            "kurang bersih",
            "noda",
        ]
        if any(keyword in lower for keyword in complaint_keywords):
            return IntentEnum.KELUHAN, 0.85, True

        # Deteksi Cek Status Cucian
        status_keywords = [
            "status",
            "sudah selesai",
            "selesai belum",
            "kapan selesai",
            "bisa diambil",
            "siap diambil",
            "nota",
            "nomor nota",
        ]
        if any(keyword in lower for keyword in status_keywords):
            return IntentEnum.TANYA_STATUS, 0.85, True

        # Deteksi Tanya Tarif & Layanan
        pricing_keywords = [
            "berapa",
            "tarif",
            "harga",
            "ongkir",
            "biaya",
            "paket",
            "layanan",
            "jam buka",
            "tutup jam",
            "buka jam",
        ]
        if any(keyword in lower for keyword in pricing_keywords):
            return IntentEnum.TANYA_TARIF, 0.85, True

        # Default: Pemesanan
        return IntentEnum.PEMESANAN, 0.80, True


intent_service = IntentClassifierService()
