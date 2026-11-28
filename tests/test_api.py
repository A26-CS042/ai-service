import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.schemas.chat import (
    ClothingTypeEnum,
    LaundryTypeEnum,
    AdditionalServiceEnum,
)
from app.services.fallbacks.offline_fallback import regex_order_extraction_fallback

client = TestClient(app)


def test_health_check():
    """Memverifikasi endpoint health check mengembalikan status 200 OK."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "version" in data


def test_parse_chat_order():
    """Memverifikasi inferensi parsing chat pemesanan laundry dengan model 3-dimensi DS."""
    payload = {"text": "Halo min, mau cuci reguler 5 kg bisa tolong jemput di Jl. Melati No. 4?"}
    response = client.post("/api/v1/parse-chat", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["intent"] == "PEMESANAN"
    assert data["confidence"] > 0
    assert "entities" in data
    entities = data["entities"]
    assert "service_code" not in entities
    assert entities["clothing_type"] in [e.value for e in ClothingTypeEnum]
    assert entities["laundry_type"] in [e.value for e in LaundryTypeEnum]
    assert entities["additional_service"] in [e.value for e in AdditionalServiceEnum]


@pytest.mark.parametrize(
    "text,exp_clothing,exp_laundry,exp_additional,exp_weight,exp_review",
    [
        (
            "Halo saya Budi mau cuci reguler 5 kg di Jl. Melati No. 4",
            ClothingTypeEnum.BIASA,
            LaundryTypeEnum.REGULER,
            AdditionalServiceEnum.TIDAK_ADA,
            5.0,
            True,
        ),
        (
            "Nama saya Rian, mau laundry kilat 3 kg jemput di Jl. Radin Inten No. 4",
            ClothingTypeEnum.BIASA,
            LaundryTypeEnum.KILAT,
            AdditionalServiceEnum.TIDAK_ADA,
            3.0,
            False,
        ),
        (
            "Atas nama Tania mau setrika saja 6 kg",
            ClothingTypeEnum.BIASA,
            LaundryTypeEnum.KHUSUS,
            AdditionalServiceEnum.SETRIKA,
            6.0,
            False,
        ),
        (
            "Atas nama Tania mau gosok express 4 kg",
            ClothingTypeEnum.BIASA,
            LaundryTypeEnum.KHUSUS,
            AdditionalServiceEnum.SETRIKA_EXPRESS,
            4.0,
            False,
        ),
        (
            "Nama saya Citra mau cuci reguler 7 kg tambah treatment noda",
            ClothingTypeEnum.BIASA,
            LaundryTypeEnum.REGULER,
            AdditionalServiceEnum.TREATMENT,
            7.0,
            False,
        ),
        (
            "Atas nama Ayu mau cuci bed cover dan sprei",
            ClothingTypeEnum.SATUAN,
            LaundryTypeEnum.REGULER,
            AdditionalServiceEnum.TIDAK_ADA,
            0.0,
            True,
        ),
        (
            "Atas nama Sari mau cuci baju biasa 4 kg sama sprei satuan",
            ClothingTypeEnum.BIASA_SATUAN,
            LaundryTypeEnum.REGULER,
            AdditionalServiceEnum.TIDAK_ADA,
            4.0,
            True,
        ),
    ],
)
def test_fallback_extraction_3d_service_model(
    text, exp_clothing, exp_laundry, exp_additional, exp_weight, exp_review
):
    """Memverifikasi ekstraksi fallback mengikuti 3 dimensi layanan DS."""
    entities = regex_order_extraction_fallback(text)
    assert entities.clothing_type == exp_clothing
    assert entities.laundry_type == exp_laundry
    assert entities.additional_service == exp_additional
    assert entities.estimated_weight_kg == exp_weight
    assert entities.needs_manual_review is exp_review
    assert entities.service_name is not None


def test_parse_chat_invalid_length():
    """Memverifikasi validasi error 400 jika teks chat kurang dari 3 karakter."""
    payload = {"text": "hi"}
    response = client.post("/api/v1/parse-chat", json=payload)
    assert response.status_code == 400


def test_predict_churn():
    """Memverifikasi prediksi risiko churn pelanggan dengan 11 fitur aktual DS."""
    payload = {
        "frequency": 3,
        "total_belanja_rp": 180000.0,
        "rata_belanja_rp": 60000.0,
        "total_berat_kg": 15.0,
        "rata_berat_kg": 5.0,
        "rasio_express_kilat": 0.0,
        "rasio_satuan": 0.0,
        "freq_layanan_tambahan": 0,
        "rata_jeda_hari": 18.5,
        "recency_hari": 45,
        "tenure_hari": 40,
    }
    response = client.post("/api/v1/predict-churn", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert isinstance(data["is_churn"], bool)
    assert 0.0 <= data["churn_probability"] <= 1.0
    assert round(data["churn_probability"], 4) == data["churn_probability"]
    assert data["risk_level"] in ["LOW", "MEDIUM", "HIGH"]
    assert isinstance(data["recommended_action"], str) and len(data["recommended_action"]) > 0
    assert data["is_fallback"] is False


def test_draft_message():
    """Memverifikasi generator draf pesan konfirmasi WhatsApp."""
    payload = {
        "customer_name": "Budi",
        "service_name": "Cuci Komplit Reguler",
        "total_price": 35000,
        "estimated_completion": "23 Nov 2026, 17:00 WIB",
    }
    response = client.post("/api/v1/draft-message", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "draft_text" in data
    assert "Budi" in data["draft_text"]
