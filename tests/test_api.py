import time
from urllib.parse import unquote
import pytest
from fastapi.testclient import TestClient
from app.api.v1.endpoints import churn as churn_endpoint
from app.api.v1.endpoints import demand as demand_endpoint
from app.api.v1.endpoints import draft_message as draft_endpoint
from app.api.v1.endpoints import parse_chat as parse_chat_endpoint
from app.main import app
from app.schemas.chat import (
    ClothingTypeEnum,
    ExtractedEntities,
    IntentEnum,
    LaundryTypeEnum,
    AdditionalServiceEnum,
)
from app.schemas.draft import GeneratedDraftMessage
from app.services.churn_model import ChurnModelService
from app.services.demand_forecast import DemandForecastService
from app.services.fallbacks.offline_fallback import (
    regex_order_extraction_fallback,
    rule_based_intent_fallback,
)
from app.services.llm_service import EMOJI_PATTERN, LLMService
from app.services.preprocessor import preprocessor

client = TestClient(app)


def test_health_check():
    """Memverifikasi endpoint health check mengembalikan status 200 OK dan readiness model."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "version" in data
    assert data["models"]["intent_loaded"] is True
    assert data["models"]["churn_loaded"] is True
    assert isinstance(data["models"]["demand_loaded"], bool)


def test_parse_chat_order(monkeypatch):
    """Memverifikasi inferensi parsing chat pemesanan laundry dengan model 3-dimensi DS."""
    from unittest.mock import MagicMock

    mock_client = MagicMock()
    mock_client.create.return_value = ExtractedEntities(
        customer_name="Pelanggan",
        clothing_type=ClothingTypeEnum.BIASA,
        laundry_type=LaundryTypeEnum.REGULER,
        additional_service=AdditionalServiceEnum.TIDAK_ADA,
        service_name="Biasa - Reguler",
        estimated_weight_kg=5.0,
        pickup_address="Jl. Melati No. 4",
        needs_manual_review=True,
    )
    monkeypatch.setattr(
        parse_chat_endpoint,
        "llm_service",
        LLMService(api_key="dummy-key", client=mock_client),
    )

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
    assert data["processing_time_ms"] < 2000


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


def test_fallback_extraction_leaves_missing_fields_null():
    """Fallback regex tidak boleh mengarang nama, berat, atau alamat jika tidak disebut di teks."""
    entities = regex_order_extraction_fallback("Mau cuci reguler dong")
    assert entities.customer_name is None
    assert entities.estimated_weight_kg is None
    assert entities.pickup_address is None
    assert entities.needs_manual_review is True


def test_fallback_extraction_repeat_customer_patterns():
    """CS042-105: Fallback regex menangkap lokasi titip, ekspress, BIASA_SATUAN, dan catatan tas."""
    pos_order = regex_order_extraction_fallback(
        "Pagi pak boss, maaf laundry saya titip di pos ya, makasih"
    )
    assert pos_order.pickup_address == "pos"
    assert pos_order.estimated_weight_kg is None
    assert pos_order.needs_manual_review is True

    door_order = regex_order_extraction_fallback(
        "pak ka Rina mw laundry lagi, kantongnya ad di dpan pintu rumah.. minta yg ekspress pak trus bon nya foto kirim ke aku ya pak"
    )
    assert door_order.customer_name == "Rina"
    assert door_order.laundry_type == LaundryTypeEnum.EXPRESS
    assert door_order.pickup_address and "depan pintu rumah" in door_order.pickup_address.lower()
    assert door_order.notes and "bon" in door_order.notes.lower()
    assert door_order.estimated_weight_kg is None

    bag_order = regex_order_extraction_fallback(
        "Halo mas, saya mau laundry ya mas, ini tak titipin di pos satpam Komplek Melati 2 ya mas. Budi - Komplek Melati 2. yang tas ikea biru ya mas"
    )
    assert bag_order.customer_name == "Budi"
    assert bag_order.pickup_address == "pos satpam Komplek Melati 2"
    assert bag_order.notes and "tas ikea biru" in bag_order.notes.lower()

    mixed_order = regex_order_extraction_fallback(
        "pak saya yg regular aja, sama ditasnya ada sprei + 2 sarung bantal + 1 sarung guling"
    )
    assert mixed_order.clothing_type == ClothingTypeEnum.BIASA_SATUAN
    assert mixed_order.laundry_type == LaundryTypeEnum.REGULER
    assert mixed_order.estimated_weight_kg is None
    assert mixed_order.needs_manual_review is True


def test_fallback_extraction_pr27_regressions():
    """CS042-105: Regression tests untuk seluruh temuan review PR #27 pada fallback."""
    besok_order = regex_order_extraction_fallback("kak Besok jemput laundry 3kg ya")
    assert besok_order.customer_name is None
    assert besok_order.needs_manual_review is True

    senin_order = regex_order_extraction_fallback("ka Senin ambil cucian saya 4kg ya")
    assert senin_order.customer_name is None
    assert senin_order.needs_manual_review is True

    implicit_name_order = regex_order_extraction_fallback("kak Rina mau laundry 3kg ya")
    assert implicit_name_order.customer_name == "Rina"
    assert implicit_name_order.needs_manual_review is True

    negated_notes_order = regex_order_extraction_fallback(
        "Tolong baju kemeja jangan digantung ya pak, dan gak usah kirim foto bon"
    )
    assert negated_notes_order.notes is not None
    assert "Jangan digantung" in negated_notes_order.notes
    assert "Tanpa foto bon" in negated_notes_order.notes
    assert "Gantung baju/kemeja" not in negated_notes_order.notes
    assert "Kirim foto bon" not in negated_notes_order.notes

    jangan_lupa_hang = regex_order_extraction_fallback(
        "Tolong jangan lupa digantung ya pak kemejanya"
    )
    assert jangan_lupa_hang.notes is not None
    assert "Gantung baju/kemeja" in jangan_lupa_hang.notes
    assert "Jangan digantung" not in jangan_lupa_hang.notes

    jangan_lupa_split = regex_order_extraction_fallback(
        "Pak jangan lupa cuci pisah baju putihnya"
    )
    assert jangan_lupa_split.notes is not None
    assert "Cuci terpisah" in jangan_lupa_split.notes
    assert "Jangan dicuci terpisah" not in jangan_lupa_split.notes

    jangan_lupa_bon = regex_order_extraction_fallback(
        "Tolong jangan lupa kirim foto bon ya pak"
    )
    assert jangan_lupa_bon.notes is not None
    assert "Kirim foto bon" in jangan_lupa_bon.notes
    assert "Tanpa foto bon" not in jangan_lupa_bon.notes

    jgn_lupa_split = regex_order_extraction_fallback("jgn lupa cuci pisah ya")
    assert jgn_lupa_split.notes is not None
    assert "Cuci terpisah" in jgn_lupa_split.notes
    assert "Jangan dicuci terpisah" not in jgn_lupa_split.notes

    iron_only_order = regex_order_extraction_fallback(
        "Halo kak, saya Budi mau laundry setrika saja express 3kg ya"
    )
    assert iron_only_order.laundry_type == LaundryTypeEnum.KHUSUS
    assert iron_only_order.additional_service == AdditionalServiceEnum.SETRIKA_EXPRESS

    pure_satuan_order = regex_order_extraction_fallback(
        "Pak mau laundry reguler sprei dan sarung bantal ya"
    )
    assert pure_satuan_order.clothing_type == ClothingTypeEnum.SATUAN
    assert pure_satuan_order.estimated_weight_kg == 0.0

    separate_wash_order = regex_order_extraction_fallback("Pak mau cuci terpisah ya")
    assert separate_wash_order.notes is not None
    assert "Cuci terpisah" in separate_wash_order.notes

    multi_bag_order = regex_order_extraction_fallback(
        "Tas merah : Dina. Tas hitam : Rudi. Tas kuning : Sari. Tas hijau : Budi."
    )
    assert multi_bag_order.notes is not None
    for owner in ("Dina", "Rudi", "Sari", "Budi"):
        assert owner in multi_bag_order.notes

    all_satuan_notes = regex_order_extraction_fallback("Mau laundry sepatu, jas, dan gorden")
    assert all_satuan_notes.notes is not None
    for item_name in ("sepatu", "jas", "gorden"):
        assert item_name in all_satuan_notes.notes

    ref_order = regex_order_extraction_fallback("Alamatnya sama dengan Sari")
    assert ref_order.notes is not None
    assert "Alamatnya sama dengan Sari" in ref_order.notes

    normalized_bon = preprocessor.preprocess(
        "Pak mau laundry 3kg express, bon nya foto kirim ke saya ya"
    )
    assert rule_based_intent_fallback(normalized_bon)[0] == IntentEnum.PEMESANAN
    assert rule_based_intent_fallback("cek nota saya")[0] == IntentEnum.TANYA_STATUS


def test_predict_churn_returns_503_when_model_unavailable(monkeypatch, tmp_path):
    """Endpoint /predict-churn mengembalikan HTTP 503 bila bobot model tidak tersedia."""
    monkeypatch.setattr(
        churn_endpoint,
        "churn_model_service",
        ChurnModelService(model_path=tmp_path / "missing_churn.joblib"),
    )
    payload = {
        "frequency": 3,
        "total_belanja_rp": 180000.0,
        "rata_belanja_rp": 60000.0,
        "total_berat_kg": 15.0,
        "rata_berat_kg": 5.0,
        "recency_hari": 45,
        "tenure_hari": 40,
    }
    response = client.post("/api/v1/predict-churn", json=payload)
    assert response.status_code == 503
    assert "detail" in response.json()


def test_predict_demand_returns_503_when_model_unavailable(monkeypatch, tmp_path):
    """Endpoint /predict-demand mengembalikan HTTP 503 bila artefak model tidak tersedia."""
    monkeypatch.setattr(
        demand_endpoint,
        "demand_forecast_service",
        DemandForecastService(model_path=tmp_path / "missing_demand.joblib"),
    )
    response = client.post("/api/v1/predict-demand", json={"n_days": 3})
    assert response.status_code == 503
    assert "detail" in response.json()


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


def test_draft_message(monkeypatch):
    """Memverifikasi generator draf pesan konfirmasi WhatsApp."""
    from unittest.mock import MagicMock

    mock_client = MagicMock()
    mock_client.create.return_value = GeneratedDraftMessage(
        draft_text=(
            "Halo Kak Budi! Terima kasih sudah memesan di JB Laundry.\n"
            "- Layanan: Cuci Komplit Reguler\n"
            "- Total Tagihan: Rp35.000\n"
            "- Estimasi Selesai: 23 Nov 2026, 17:00 WIB"
        )
    )
    monkeypatch.setattr(
        draft_endpoint,
        "llm_service",
        LLMService(api_key="dummy-key", client=mock_client),
    )

    payload = {
        "customer_name": "Budi",
        "service_name": "Cuci Komplit Reguler",
        "total_price": 35000,
        "estimated_completion": "23 Nov 2026, 17:00 WIB",
    }
    response = client.post("/api/v1/draft-message", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert "draft_text" in data
    assert "Budi" in data["draft_text"]
    assert data["wa_link"] is None
    assert data["is_fallback"] is False
    assert isinstance(data["processing_time_ms"], float)
    assert EMOJI_PATTERN.search(data["draft_text"]) is None


def test_draft_message_with_phone_and_wa_link(monkeypatch):
    """Memverifikasi endpoint membentuk tautan wa.me jika phone_number disertakan."""
    from unittest.mock import MagicMock

    mock_client = MagicMock()
    mock_client.create.return_value = GeneratedDraftMessage(
        draft_text=(
            "Halo Kak Budi! Terima kasih sudah memesan di JB Laundry (No. Nota: ORD-202611-001).\n"
            "- Layanan: Cuci Komplit Reguler\n"
            "- Total Tagihan: Rp35.000\n"
            "- Status Pembayaran: Sudah Lunas (Terima kasih!)\n"
            "- Estimasi Selesai: 23 Nov 2026, 17:00 WIB"
        )
    )
    monkeypatch.setattr(
        draft_endpoint,
        "llm_service",
        LLMService(api_key="dummy-key", client=mock_client),
    )

    payload = {
        "customer_name": "Budi",
        "order_id": "ORD-202611-001",
        "service_name": "Cuci Komplit Reguler",
        "total_price": 35000,
        "estimated_completion": "23 Nov 2026, 17:00 WIB",
        "payment_status": "LUNAS",
        "phone_number": "0812-3456-7890",
    }
    response = client.post("/api/v1/draft-message", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["is_fallback"] is False
    assert data["wa_link"] is not None
    assert data["wa_link"].startswith("https://wa.me/6281234567890?text=")
    assert unquote(data["wa_link"].split("?text=", 1)[1]) == data["draft_text"]


def test_draft_message_fallback_on_llm_error(monkeypatch):
    """Memastikan endpoint tetap mengembalikan 200 dengan template statis saat LLM error."""
    from unittest.mock import MagicMock

    mock_client = MagicMock()
    mock_client.create.side_effect = RuntimeError("quota exceeded")
    monkeypatch.setattr(
        draft_endpoint,
        "llm_service",
        LLMService(api_key="dummy-key", client=mock_client),
    )

    payload = {
        "customer_name": "Rina",
        "order_id": "ORD-202611-002",
        "service_name": "Biasa - Kilat",
        "total_price": 42000,
        "estimated_completion": "23 Nov 2026, 20:00 WIB",
        "payment_status": "BELUM_LUNAS",
    }
    response = client.post("/api/v1/draft-message", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["is_fallback"] is True
    assert "Rina" in data["draft_text"]
    assert "ORD-202611-002" in data["draft_text"]
    assert "Rp42.000" in data["draft_text"]


def test_draft_message_rejects_negative_price():
    """Memastikan validasi Pydantic menolak total_price negatif."""
    payload = {
        "customer_name": "Budi",
        "service_name": "Cuci Komplit Reguler",
        "total_price": -5000,
        "estimated_completion": "23 Nov 2026, 17:00 WIB",
    }
    response = client.post("/api/v1/draft-message", json=payload)
    assert response.status_code == 422


def test_predict_demand_default_history():
    """Memverifikasi endpoint POST /api/v1/predict-demand dengan default CSV."""
    response = client.post("/api/v1/predict-demand", json={"n_days": 7})
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["horizon_days"] == 7
    assert data["data_source"] == "default_csv"
    assert data["is_fallback"] is False
    assert isinstance(data["processing_time_ms"], float)
    assert len(data["forecasts"]) == 7
    first = data["forecasts"][0]
    assert first["Tanggal"] == "2026-09-30"
    assert first["Hari"] == "Wednesday"
    assert first["Total_Berat_kg"] == 65.6
    assert first["Total_Transaksi"] == 13.2
    assert first["Total_Omzet_Rp"] == 732145.0


def test_predict_demand_empty_body():
    """Memverifikasi endpoint POST /api/v1/predict-demand menerima payload kosong dengan default n_days=7."""
    response = client.post("/api/v1/predict-demand")
    assert response.status_code == 200
    data = response.json()
    assert data["horizon_days"] == 7
    assert len(data["forecasts"]) == 7


def test_predict_demand_short_history_returns_422():
    """Memverifikasi validasi error 422 jika history kurang dari 14 hari."""
    short_history = [
        {
            "Tanggal": f"2026-09-{i + 1:02d}",
            "Total_Berat_kg": 70.0,
            "Total_Transaksi": 12,
            "Total_Omzet_Rp": 700000,
        }
        for i in range(10)
    ]
    response = client.post(
        "/api/v1/predict-demand",
        json={"n_days": 3, "history": short_history},
    )
    assert response.status_code == 422


def test_predict_demand_invalid_n_days_returns_422():
    """Memverifikasi batas n_days 1-7 ditolak dengan HTTP 422 jika melebihi 7."""
    response = client.post("/api/v1/predict-demand", json={"n_days": 10})
    assert response.status_code == 422


def test_warm_inference_latency_under_2s(monkeypatch):
    """Memverifikasi latensi warm server /parse-chat & /predict-churn di bawah 2 detik (CS042-44/77)."""
    from unittest.mock import MagicMock

    mock_client = MagicMock()
    mock_client.create.return_value = ExtractedEntities(
        customer_name="Rian",
        clothing_type=ClothingTypeEnum.BIASA,
        laundry_type=LaundryTypeEnum.REGULER,
        additional_service=AdditionalServiceEnum.TIDAK_ADA,
        service_name="Biasa - Reguler",
        estimated_weight_kg=5.0,
        pickup_address="Jl. Melati No. 4",
        needs_manual_review=False,
    )
    monkeypatch.setattr(
        parse_chat_endpoint,
        "llm_service",
        LLMService(api_key="dummy-key", client=mock_client),
    )

    t0 = time.perf_counter()
    parse_res = client.post(
        "/api/v1/parse-chat",
        json={"text": "Halo kak saya Rian mau cuci reguler 5 kg jemput di Jl. Melati No. 4"},
    )
    parse_elapsed_ms = (time.perf_counter() - t0) * 1000

    assert parse_res.status_code == 200
    parse_data = parse_res.json()
    assert parse_data["processing_time_ms"] < 2000
    assert parse_elapsed_ms < 2000

    churn_payload = {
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
    t1 = time.perf_counter()
    churn_res = client.post("/api/v1/predict-churn", json=churn_payload)
    churn_elapsed_ms = (time.perf_counter() - t1) * 1000

    assert churn_res.status_code == 200
    assert churn_res.json()["is_fallback"] is False
    assert churn_elapsed_ms < 2000


def test_validation_error_returns_friendly_indonesian_json_without_raw_input():
    """Memverifikasi handler 422 ramah pengguna berbahasa Indonesia dan tidak meng-echo input mentah."""
    secret_like_input = "SENSITIVE_RAW_INPUT_MARKER_999"
    response = client.post("/api/v1/predict-demand", json={"n_days": secret_like_input})
    assert response.status_code == 422
    body = response.json()
    assert body["status"] == "error"
    assert "tidak valid" in body["message"].lower()
    assert isinstance(body["detail"], list) and len(body["detail"]) >= 1
    assert "input" not in body["detail"][0]
    assert secret_like_input not in response.text


def test_unhandled_exception_returns_friendly_500_json(monkeypatch):
    """Memverifikasi handler 500 ramah pengguna tanpa membocorkan exception internal."""
    from fastapi.testclient import TestClient

    def boom(*_args, **_kwargs):
        raise RuntimeError("SECRET_INTERNAL_STACK_TRACE_MARKER")

    monkeypatch.setattr(parse_chat_endpoint.intent_service, "predict", boom)
    safe_client = TestClient(app, raise_server_exceptions=False)
    response = safe_client.post("/api/v1/parse-chat", json={"text": "Halo mau laundry"})
    assert response.status_code == 500
    body = response.json()
    assert body["status"] == "error"
    assert "kendala" in body["message"].lower()
    assert "SECRET_INTERNAL_STACK_TRACE_MARKER" not in response.text
