"""Unit tests untuk model klasifikasi intent terlatih dan guardrail OOD (CS042-15)."""

import os
import warnings
import joblib
import pytest
from sklearn.exceptions import InconsistentVersionWarning
from app.schemas.chat import IntentEnum
from app.services.intent_classifier import IntentClassifierService

MODEL_PATH = "app/models/weights/intent_model.joblib"

README_OOD_QUESTIONS = [
    "Siapa presiden Republik Indonesia saat ini?",
    "Tolong buatkan kode python untuk binary search",
    "Berapa ramalan cuaca besok pagi di Jakarta Timur?",
    "Rekomendasikan resep masakan ayam rica-rica enak",
    "Berapa skor pertandingan sepak bola semalam?",
    "Bagaimana cara memperbaiki karburator sepeda motor?",
    "Tolong jelaskan teori gravitasi menurut Newton",
    "Apakah saya bisa meminjam uang secara online di sini?",
    "Berapa harga saham GOTO pada penutupan bursa hari ini?",
    "Siapa penemu bohlam lampu pertama di dunia?",
]


@pytest.fixture(scope="module")
def trained_intent_service() -> IntentClassifierService:
    assert os.path.exists(MODEL_PATH), f"File model terlatih tidak ditemukan: {MODEL_PATH}"
    service = IntentClassifierService(model_path=MODEL_PATH)
    assert service.model is not None, "Model gagal dimuat ke IntentClassifierService!"
    return service


@pytest.mark.parametrize(
    "text,expected_intent",
    [
        ("Halo min, mau cuci reguler 5 kg bisa tolong jemput di Jl. Melati No. 12?", IntentEnum.PEMESANAN),
        ("Permisi kak, cucian nota 0412 atas nama Budi sudah selesai belum ya?", IntentEnum.TANYA_STATUS),
        ("Min pricelist cuci bed cover sama sepatu berapaan ya?", IntentEnum.TANYA_TARIF),
        ("Kak baju saya kemarin ada yang luntur sama kurang bersih nih", IntentEnum.KELUHAN),
        ("Siapa pencipta lagu Indonesia Raya?", IntentEnum.OUT_OF_DOMAIN),
    ],
)
def test_trained_model_predicts_five_intents(trained_intent_service, text, expected_intent):
    """Memverifikasi inferensi model terlatih aktif (non-fallback) untuk ke-5 kelas intent."""
    intent, confidence, is_fallback = trained_intent_service.predict(text)
    assert is_fallback is False
    assert intent == expected_intent
    assert 0.0 <= confidence <= 1.0


@pytest.mark.parametrize("question", README_OOD_QUESTIONS)
def test_official_readme_ood_questions(trained_intent_service, question):
    """Memverifikasi seluruh 10 pertanyaan uji OOD README.md ditolak sebagai OUT_OF_DOMAIN."""
    intent, confidence, is_fallback = trained_intent_service.predict(question)
    assert is_fallback is False
    assert intent == IntentEnum.OUT_OF_DOMAIN
    assert 0.0 <= confidence <= 1.0


def test_intent_model_loads_without_sklearn_version_warnings():
    """Memastikan intent_model.joblib termuat pada runtime tanpa InconsistentVersionWarning."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", InconsistentVersionWarning)
        _ = joblib.load(MODEL_PATH)
    version_warnings = [w for w in caught if issubclass(w.category, InconsistentVersionWarning)]
    assert version_warnings == []


def test_intent_service_is_loaded_property(trained_intent_service):
    """Memastikan properti is_loaded bernilai True ketika bobot intent berhasil dimuat."""
    assert trained_intent_service.is_loaded is True


@pytest.mark.parametrize(
    "text,expected_intent",
    [
        ("Ada lowongan kerja admin di sini nggak kak?", IntentEnum.OUT_OF_DOMAIN),
        ("Ada lowongan kerja setrika atau admin di sini nggak kak?", IntentEnum.OUT_OF_DOMAIN),
        ("Kak lagi buka loker karyawan laundry nggak ya?", IntentEnum.OUT_OF_DOMAIN),
        ("Kemarin baju putih saya sudah minta cuci pisah tapi kok tetap luntur dan rusak ya pak?", IntentEnum.KELUHAN),
        ("Cucian kemarin yang dicuci terpisah malah robek dan hilang kancingnya pak", IntentEnum.KELUHAN),
        ("Punten pak baru transfer. Oiya pak sekalian mau info di cucian nanti ada baju putih di plastik mau dicuci terpisah ya pak", IntentEnum.PEMESANAN),
        ("Pak izin ad loundry tas kecil coklat itu pnya sy dan tlg pak ad krudung 3 dlm plastik putih tlg cuci pisah ya pak jgn campur baju2. Trmksh pak", IntentEnum.PEMESANAN),
        ("Pagi pak, Saya ada taro 2 tas itu ya pak untuk di londry. Makasih", IntentEnum.PEMESANAN),
        ("Ini kmrn ada cucian rok yang ada lipetan2nya gitu. Terus kmrn disetrikanya sampai lipetannya ilang. Nanti mah yg tipe kaya begini disetrikanya sesuai lipetannya ya pak. Atau kalau susah mah gausah disetrika pak", IntentEnum.KELUHAN),
        ('Pagi Pak, mau tanya tagihan punya Andi sama Wati jadi berapa yah masing"?', IntentEnum.TANYA_TARIF),
        ("Malam Pak, tagihan nya dibayar tf kemana yah? Makasi Pak", IntentEnum.TANYA_TARIF),
        ("Pak yg tas bedcover ada juga kan ya?", IntentEnum.TANYA_STATUS),
    ],
)
def test_cs042_105_post_processing_and_ood_guard(trained_intent_service, text, expected_intent):
    """Memastikan celah UAT (CS042-100) & OOD-EXT-01 (CS042-94) tertangani pasca CS042-105."""
    intent, confidence, is_fallback = trained_intent_service.predict(text)
    assert is_fallback is False
    assert intent == expected_intent
    assert 0.0 <= confidence <= 1.0
