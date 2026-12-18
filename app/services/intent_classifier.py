import math
import os
import re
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


_LAUNDRY_DOMAIN_TOKENS = {
    "laundry",
    "cucian",
    "cuci",
    "dicuci",
    "mencuci",
    "setrika",
    "disetrika",
    "setrikaan",
    "sprei",
    "bedcover",
    "selimut",
    "gorden",
    "kiloan",
    "satuan",
    "express",
    "kilat",
    "reguler",
    "tagihan",
    "nota",
    "antar",
    "diantar",
    "jemput",
    "dijemput",
    "baju",
    "kemeja",
    "kerudung",
    "hijab",
    "jilbab",
    "rok",
    "celana",
    "bantal",
    "guling",
    "handuk",
    "jaket",
    "karpet",
    "sepatu",
}

_NON_SERVICE_OOD_PHRASES = (
    "lowongan kerja",
    "loker",
    "lamar kerja",
    "melamar kerja",
    "rekrutmen",
    "pinjam uang",
    "pinjaman online",
    "pinjol",
    "top up",
    "saldo dana",
    "kode python",
    "resep masakan",
    "puisi",
    "jadwal kereta",
    "harga saham",
    "ramalan cuaca",
    "prediksi cuaca",
    "skor pertandingan",
    "karburator",
    "teori gravitasi",
    "penemu bohlam",
    "presiden republik",
)

_BAG_COLOR_TOKENS = {
    "merah",
    "hijau",
    "hitam",
    "kuning",
    "biru",
    "putih",
    "coklat",
    "abu",
}

_DEADLINE_PATTERN = re.compile(
    r"\bjadi\b.*\b(senin|selasa|rabu|kamis|jumat|sabtu|minggu|besok|sore|pagi|jam\s+\d+)\b"
)


def _has_laundry_domain_signal(normalized_text: str) -> bool:
    """Memeriksa apakah teks ternormalisasi memuat kosakata operasional domain laundry."""
    tokens = set(normalized_text.split())
    return bool(tokens & _LAUNDRY_DOMAIN_TOKENS) or ("ongkos kirim" in normalized_text)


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

    def _apply_post_processing(
        self, normalized_text: str, prob_map: Dict[str, float]
    ) -> Tuple[IntentEnum, float]:
        """Post-processing sadar-domain, penutup celah OOD non-layanan, dan guard threshold."""
        top_label, top_prob = max(prob_map.items(), key=lambda item: item[1])
        ood_prob = prob_map.get(IntentEnum.OUT_OF_DOMAIN.value, 0.0)
        tokens = set(normalized_text.split())
        in_domain_signal = _has_laundry_domain_signal(normalized_text)

        # 1. Guard eksplisit untuk topik non-layanan di luar operasional laundry (mis. lowongan kerja)
        if any(phrase in normalized_text for phrase in _NON_SERVICE_OOD_PHRASES):
            return IntentEnum.OUT_OF_DOMAIN, round(max(ood_prob, 0.85), 4)

        # 2. Post-processing pola chat nyata pelanggan saat model ragu / mengarah ke OOD
        if top_prob < 0.55 or top_label == IntentEnum.OUT_OF_DOMAIN.value:
            # 2a. Pertanyaan nominal tagihan atau tujuan transfer pembayaran -> TANYA_TARIF
            if "tagihan" in tokens and (
                tokens
                & {
                    "berapa",
                    "transfer",
                    "bayar",
                    "dibayar",
                    "kemana",
                    "rekening",
                    "qris",
                    "nominal",
                    "total",
                }
            ):
                conf = max(prob_map.get(IntentEnum.TANYA_TARIF.value, 0.0), top_prob)
                return IntentEnum.TANYA_TARIF, round(conf, 4)

            # 2b. Komplain halus hasil cuci/setrika yang tidak memakai kata 'komplain' -> KELUHAN
            has_past_context = any(
                kw in normalized_text
                for kw in (
                    "disetrika",
                    "dicuci",
                    "cucian",
                    "kemarin",
                    "sudah minta",
                    "sudah cuci",
                    "sudah dicuci",
                    "tapi kok",
                    "tetap",
                    "malah",
                )
            )
            has_defect_word = bool(
                tokens & {"hilang", "luntur", "robek", "rusak", "bau", "belang", "kusut"}
            )
            is_treatment_request = any(
                kw in normalized_text for kw in ("treatment", "mau laundry", "mau cuci")
            )
            if has_past_context and has_defect_word and not is_treatment_request:
                conf = max(prob_map.get(IntentEnum.KELUHAN.value, 0.0), top_prob)
                return IntentEnum.KELUHAN, round(conf, 4)

            # 2c. Instruksi cuci terpisah atau rincian pembagian tas berdasarkan warna -> PEMESANAN
            if any(
                phrase in normalized_text
                for phrase in ("cuci pisah", "dicuci terpisah", "cuci terpisah")
            ):
                conf = max(prob_map.get(IntentEnum.PEMESANAN.value, 0.0), top_prob)
                return IntentEnum.PEMESANAN, round(conf, 4)

            if (
                normalized_text.split().count("tas") >= 2
                and len(tokens & _BAG_COLOR_TOKENS) >= 2
            ):
                conf = max(prob_map.get(IntentEnum.PEMESANAN.value, 0.0), top_prob)
                return IntentEnum.PEMESANAN, round(conf, 4)

            # 2d. Cek kelengkapan item (mis. "yang tas bedcover ada juga kan ya?") -> TANYA_STATUS
            if (
                any(phrase in normalized_text for phrase in ("ada juga", "ikut tidak", "kebawa"))
                and bool(
                    tokens & {"tas", "bedcover", "sprei", "selimut", "baju", "cucian", "laundry"}
                )
                and not any(
                    kw in normalized_text
                    for kw in ("mau laundry", "mau cuci", "titip", "taruh", "jemput")
                )
            ):
                conf = max(prob_map.get(IntentEnum.TANYA_STATUS.value, 0.0), top_prob)
                return IntentEnum.TANYA_STATUS, round(conf, 4)

            # 2e. Konfirmasi kesanggupan jam/hari selesai -> TANYA_STATUS
            if (
                _DEADLINE_PATTERN.search(normalized_text)
                and ("bisa" in tokens or "selesai" in tokens)
                and not any(
                    kw in normalized_text for kw in ("mau laundry", "mau cuci", "jemput", "ambil")
                )
            ):
                conf = max(prob_map.get(IntentEnum.TANYA_STATUS.value, 0.0), top_prob)
                return IntentEnum.TANYA_STATUS, round(conf, 4)

        # 3. Threshold sadar-domain: hindari membuang chat laundry yang argmax-nya sudah benar
        if top_prob < self.confidence_threshold:
            if (
                top_label != IntentEnum.OUT_OF_DOMAIN.value
                and in_domain_signal
                and top_prob > ood_prob
            ):
                return IntentEnum(top_label), round(top_prob, 4)
            return IntentEnum.OUT_OF_DOMAIN, round(top_prob, 4)

        return IntentEnum(top_label), round(top_prob, 4)

    def predict(self, raw_text: str) -> Tuple[IntentEnum, float, bool]:
        """
        Menghasilkan prediksi intent dari teks chat.
        Mengembalikan tuple: (IntentEnum, confidence_score, is_fallback)
        """
        normalized_text, _ = preprocessor.preprocess_pipeline(raw_text)

        # 1. Jalankan inferensi jika model hasil pelatihan sudah tersedia
        if self.model is not None:
            try:
                probabilities = self.model.predict_proba([normalized_text])[0]
                prob_map = {
                    str(cls_name): float(prob)
                    for cls_name, prob in zip(self.model.classes_, probabilities)
                }
                intent, confidence = self._apply_post_processing(normalized_text, prob_map)
                return intent, confidence, False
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
