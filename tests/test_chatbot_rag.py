"""Unit & integration tests untuk RAG FAISS, UDRIL uncertainty routing, dan endpoint /api/v1/chat."""

import json
from pathlib import Path
from unittest.mock import MagicMock
import pytest
from fastapi.testclient import TestClient

from app.api.v1.endpoints import chat as chat_endpoint
from app.main import app
from app.schemas.chat import ClothingTypeEnum, IntentEnum, LaundryTypeEnum
from app.schemas.chatbot import (
    ActionCardPrefill,
    ChatMessageInput,
    LLMChatbotDecision,
    ServerAction,
)
from app.services.chat_service import ChatbotService
from app.services.intent_classifier import IntentClassifierService, RoutingZone
from app.services.llm_service import EMOJI_PATTERN, LLMService
from app.services.rag_service import RAGService

client = TestClient(app)


@pytest.fixture(scope="module")
def rag_svc() -> RAGService:
    return RAGService(
        kb_path="app/data/knowledge_base.json",
        embedding_provider="local_tfidf",
    )


@pytest.fixture(scope="module")
def intent_svc() -> IntentClassifierService:
    svc = IntentClassifierService(model_path="app/models/weights/intent_model.joblib")
    assert svc.model is not None
    return svc


@pytest.mark.parametrize(
    "query,expected_doc_id",
    [
        ("bedcover", "kb_tarif_satuan"),
        ("buka minggu", "kb_operasional"),
        ("qris", "kb_pembayaran"),
        ("setrika express", "kb_tarif_setrika"),
        ("stroller bayi", "kb_tarif_satuan"),
        ("kode lacak", "kb_lacak_status"),
    ],
)
def test_faiss_rag_retrieves_relevant_chunks(rag_svc: RAGService, query: str, expected_doc_id: str):
    results = rag_svc.retrieve(query, top_k=3)
    assert len(results) >= 1
    retrieved_ids = [r.doc_id for r in results]
    assert expected_doc_id in retrieved_ids, f"Query '{query}' got {retrieved_ids}"


def test_build_price_table_block_ignores_injected_ids_and_groups_cleanly(rag_svc: RAGService):
    block = rag_svc.build_price_table_block(
        service_ids=["reguler", "express", "kilat", "bed_cover", "injected_hack_id", "fake_1000"],
        highlighted_ids=["express", "injected_hack_id"],
    )
    assert block is not None
    assert block.type == "price_table"
    assert len(block.groups) == 2  # kiloan + satuan terpisah rapi
    kiloan_items = block.groups[0].items
    satuan_items = block.groups[1].items
    assert [i.label for i in kiloan_items] == ["Reguler", "Express", "Kilat"]
    assert kiloan_items[1].highlighted is True
    assert kiloan_items[0].highlighted is False
    assert kiloan_items[1].price == "Rp10.000/kg"
    assert [i.label for i in satuan_items] == ["Bed Cover"]
    assert satuan_items[0].price == "Rp45.000/pcs"


def test_build_price_table_block_returns_none_if_all_invalid(rag_svc: RAGService):
    assert rag_svc.build_price_table_block(["harga_palsu_1000"]) is None


@pytest.mark.parametrize(
    "text,expected_zone,forbidden_fast_intent",
    [
        ("Halo min", RoutingZone.UNCERTAIN_ESCALATE, None),
        ("P", RoutingZone.UNCERTAIN_ESCALATE, None),
        ("Pak, cuci express 24 jam per kilo berapa? Bisa cuci bedcover?", RoutingZone.UNCERTAIN_ESCALATE, None),
        ("Oke pak, saya mau ngelaundry ya, cucian udah saya taruh di pos Wisma Sani", RoutingZone.UNCERTAIN_ESCALATE, None),
        ("Harga cuci bed cover berapa? Sekalian dong jemput kiloan 4 kg di Jl. Melati.", RoutingZone.UNCERTAIN_ESCALATE, None),
        ("Alamat outlet JB Laundry di mana ya?", RoutingZone.UNCERTAIN_ESCALATE, IntentEnum.KELUHAN),
        ("Bukan mau pesan, cuma mau komplain baju kemarin luntur", RoutingZone.UNCERTAIN_ESCALATE, IntentEnum.PEMESANAN),
        ("Siapa presiden Republik Indonesia saat ini?", RoutingZone.FAST_REJECT_OOD, None),
        ("Berapa harga cuci komplit reguler per kilo?", RoutingZone.FAST_PATH_IN_DOMAIN, None),
        ("Cara pesannya gimana?", RoutingZone.UNCERTAIN_ESCALATE, None),
        ("Ada keluhan soal cucian saya", RoutingZone.UNCERTAIN_ESCALATE, IntentEnum.PEMESANAN),
    ],
)
def test_udril_three_zone_routing(
    intent_svc: IntentClassifierService,
    text: str,
    expected_zone: RoutingZone,
    forbidden_fast_intent,
):
    res = intent_svc.predict_with_uncertainty(text)
    assert res.zone == expected_zone
    if forbidden_fast_intent is not None:
        assert not (
            res.zone == RoutingZone.FAST_PATH_IN_DOMAIN
            and res.top_intent == forbidden_fast_intent
        )


def test_chat_endpoint_allows_one_char_greeting(monkeypatch, rag_svc: RAGService):
    mock_client = MagicMock()
    mock_client.create.return_value = LLMChatbotDecision(
        reply_text="Halo Kak! Ada yang bisa saya bantu terkait layanan JB Laundry?",
        resolved_intents=["SAPAAN"],
        quick_replies=["Tanya Harga", "Form Pick-Up", "Lacak Cucian", "Lapor Keluhan"],
    )
    service = ChatbotService(
        rag_svc=rag_svc,
        llm_svc=LLMService(api_key="dummy", client=mock_client),
    )
    monkeypatch.setattr(chat_endpoint, "chatbot_service", service)

    resp = client.post(
        "/api/v1/chat",
        json={"session_id": "sess-1", "messages": [{"role": "user", "content": "P"}]},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["message"]["meta"]["routing_zone"] == RoutingZone.UNCERTAIN_ESCALATE.value
    assert data["message"]["meta"]["resolved_intents"] == ["SAPAAN"]
    assert data["message"]["meta"]["kb_source"] == "local_json"


def test_chat_endpoint_fast_reject_ood_zero_llm_calls(monkeypatch, rag_svc: RAGService):
    mock_client = MagicMock()
    service = ChatbotService(
        rag_svc=rag_svc,
        llm_svc=LLMService(api_key="dummy", client=mock_client),
    )
    monkeypatch.setattr(chat_endpoint, "chatbot_service", service)

    resp = client.post(
        "/api/v1/chat",
        json={
            "session_id": "sess-ood",
            "messages": [{"role": "user", "content": "Siapa presiden Republik Indonesia saat ini?"}],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["message"]["meta"]["routing_zone"] == RoutingZone.FAST_REJECT_OOD.value
    assert data["message"]["meta"]["resolved_intents"] == ["OUT_OF_DOMAIN"]
    assert data["message"]["meta"]["rag_used"] is False
    assert data["message"]["meta"]["kb_source"] == "local_json"
    assert data["message"]["blocks"] == []
    assert data["server_action"] is None
    mock_client.create.assert_not_called()


def test_chat_endpoint_multi_intent_builds_dual_blocks_and_strips_emoji(monkeypatch, rag_svc: RAGService):
    mock_client = MagicMock()
    mock_client.create.return_value = LLMChatbotDecision(
        reply_text="Tarif bed cover Rp45.000/pcs ya Kak 😊 Silakan isi Form Pick-Up untuk penjemputan!",
        resolved_intents=["TANYA_TARIF", "PEMESANAN"],
        show_price_table_service_ids=["bed_cover", "reguler"],
        highlighted_service_ids=["bed_cover"],
        show_pickup_form=True,
        pickup_prefill=ActionCardPrefill(
            pickup_address="Jl. Melati",
            clothing_type=ClothingTypeEnum.BIASA_SATUAN,
            laundry_type=LaundryTypeEnum.REGULER,
            estimated_weight_kg=4.0,
        ),
    )
    service = ChatbotService(
        rag_svc=rag_svc,
        llm_svc=LLMService(api_key="dummy", client=mock_client),
    )
    monkeypatch.setattr(chat_endpoint, "chatbot_service", service)

    resp = client.post(
        "/api/v1/chat",
        json={
            "session_id": "sess-multi",
            "messages": [
                {
                    "role": "user",
                    "content": "Harga cuci bed cover berapa? Sekalian dong jemput kiloan 4 kg di Jl. Melati.",
                }
            ],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert EMOJI_PATTERN.search(data["message"]["text"]) is None
    blocks = data["message"]["blocks"]
    assert [b["type"] for b in blocks] == ["price_table", "action_card"]
    assert blocks[1]["prefill"]["pickup_address"] == "Jl. Melati"
    assert blocks[1]["prefill"]["estimated_weight_kg"] == 4.0


def test_chat_endpoint_server_actions_lookup_and_complaint(monkeypatch, rag_svc: RAGService):
    mock_client = MagicMock()
    service = ChatbotService(
        rag_svc=rag_svc,
        llm_svc=LLMService(api_key="dummy", client=mock_client),
    )
    monkeypatch.setattr(chat_endpoint, "chatbot_service", service)

    mock_client.create.return_value = LLMChatbotDecision(
        reply_text="Sebentar Kak, saya cek status cucian JBL7K9M2 ya.",
        resolved_intents=["TANYA_STATUS"],
        trigger_order_lookup=True,
        order_lookup_id="JBL-7K9M2",
    )
    resp_lookup = client.post(
        "/api/v1/chat",
        json={
            "messages": [
                {"role": "user", "content": "Lacak Cucian"},
                {"role": "assistant", "content": "Boleh info Kode Lacak 8 karakter Kakak (contoh: JBL7K9M2)?"},
                {"role": "user", "content": "Kode lacak #jbl7k9m2"},
            ]
        },
    )
    assert resp_lookup.status_code == 200
    assert resp_lookup.json()["server_action"] == {
        "type": "LOOKUP_ORDER",
        "order_id": "JBL7K9M2",
        "complaint_summary": None,
    }

    # Nama saja tidak boleh memicu LOOKUP_ORDER ke backend Express
    mock_client.create.return_value = LLMChatbotDecision(
        reply_text="Boleh sebutkan Kode Lacak 8 karakter Kakak (contoh: JBL7K9M2)?",
        resolved_intents=["TANYA_STATUS"],
        trigger_order_lookup=True,
        order_lookup_id=None,
    )
    resp_name_only = client.post(
        "/api/v1/chat",
        json={"messages": [{"role": "user", "content": "Cek cucian atas nama Budi Santoso"}]},
    )
    assert resp_name_only.status_code == 200
    assert resp_name_only.json()["server_action"] is None

    mock_client.create.return_value = LLMChatbotDecision(
        reply_text="Mohon maaf Kak, keluhan baju luntur sudah saya catat dan teruskan ke pemilik.",
        resolved_intents=["KELUHAN"],
        trigger_complaint_escalation=True,
        complaint_summary="Baju kemarin luntur",
        complaint_order_id="JBL-7K9M2",
    )
    resp_complaint = client.post(
        "/api/v1/chat",
        json={
            "messages": [
                {
                    "role": "user",
                    "content": "Bukan mau pesan, cuma mau komplain baju kemarin luntur kode #jbl7k9m2",
                }
            ]
        },
    )
    assert resp_complaint.status_code == 200
    c_data = resp_complaint.json()
    assert [b["type"] for b in c_data["message"]["blocks"]] == ["complaint_card"]
    complaint_block = c_data["message"]["blocks"][0]
    assert complaint_block["title"] == "Laporan Keluhan Diterima"
    assert "Keluhan Kakak" in complaint_block["description"]
    assert "summary" not in complaint_block
    assert c_data["server_action"]["type"] == "CREATE_COMPLAINT"
    assert c_data["server_action"]["order_id"] == "JBL7K9M2"
    assert c_data["server_action"]["complaint_summary"] == "Baju kemarin luntur"


def test_chat_endpoint_sanitizes_placeholder_and_fabricated_quick_replies(monkeypatch, rag_svc: RAGService):
    mock_client = MagicMock()
    service = ChatbotService(
        rag_svc=rag_svc,
        llm_svc=LLMService(api_key="dummy", client=mock_client),
    )
    monkeypatch.setattr(chat_endpoint, "chatbot_service", service)

    # Campuran placeholder + kode lacak/nota fiktif (kanonik, ambigu, sekuensial & lama) + chip valid
    mock_client.create.return_value = LLMChatbotDecision(
        reply_text="Boleh sebutkan Kode Lacak 8 karakter Kakak?",
        resolved_intents=["TANYA_STATUS"],
        quick_replies=[
            "Kode lacak saya JBL-...",
            "Nama saya [isi nama]",
            "Cek kode JBL7K9M2",
            "Cek kode JBL0O1I2",
            "Cek kode JBLXXXXX",
            "Cek nota JBL-20261208-999",
            "Nomor nota saya JB-205",
            "Mau tanya tarif dulu",
        ],
    )
    resp = client.post(
        "/api/v1/chat",
        json={"messages": [{"role": "user", "content": "Cek cucian saya dong"}]},
    )
    assert resp.status_code == 200
    assert resp.json()["message"]["quick_replies"] == ["Mau tanya tarif dulu"]

    # Kode lacak yang memang disebut user (meski lowercase/strip) tetap diizinkan setelah dinormalisasi
    mock_client.create.return_value = LLMChatbotDecision(
        reply_text="Baik Kak, sedang saya cek ya.",
        resolved_intents=["TANYA_STATUS"],
        quick_replies=["Cek ulang JBL7K9M2", "Cek JBL9P3Q4"],
    )
    resp_allowed = client.post(
        "/api/v1/chat",
        json={"messages": [{"role": "user", "content": "Cek kode #jbl-7k9m2 dong"}]},
    )
    assert resp_allowed.status_code == 200
    assert resp_allowed.json()["message"]["quick_replies"] == ["Cek ulang JBL7K9M2"]

    # Jika seluruh chip adalah placeholder, jatuh ke opsi keluar aman TANYA_STATUS
    mock_client.create.return_value = LLMChatbotDecision(
        reply_text="Boleh sebutkan Kode Lacak Kakak?",
        resolved_intents=["TANYA_STATUS"],
        quick_replies=["Kode lacak saya JBL-...", "Nama saya [isi nama]"],
    )
    resp_all_bad = client.post(
        "/api/v1/chat",
        json={"messages": [{"role": "user", "content": "Cek cucian saya dong"}]},
    )
    assert resp_all_bad.status_code == 200
    assert resp_all_bad.json()["message"]["quick_replies"] == [
        "Saya lupa kode lacak",
        "Bisa hubungi admin langsung?",
        "Berapa daftar harganya?",
    ]

    # Anti-duplikasi CTA: jika action_card Form Pick-Up tampil, chip 'Isi Form Pick-Up' dibuang
    mock_client.create.return_value = LLMChatbotDecision(
        reply_text="Baik Kak, silakan lengkapi Form Pick-Up ya.",
        resolved_intents=["PEMESANAN"],
        show_pickup_form=True,
        quick_replies=[
            "Isi Form Pick-Up sekarang",
            "Berapa tarif Kilat?",
            "Bisa bayar pakai QRIS?",
        ],
    )
    resp_dedup = client.post(
        "/api/v1/chat",
        json={"messages": [{"role": "user", "content": "Mau laundry kilat 4 kg di Jl. Melati"}]},
    )
    assert resp_dedup.status_code == 200
    assert resp_dedup.json()["message"]["quick_replies"] == [
        "Berapa tarif Kilat?",
        "Bisa bayar pakai QRIS?",
    ]


def test_chat_endpoint_graceful_fallback_on_llm_error(monkeypatch, rag_svc: RAGService):
    mock_client = MagicMock()
    mock_client.create.side_effect = RuntimeError("rate limit")
    service = ChatbotService(
        rag_svc=rag_svc,
        llm_svc=LLMService(api_key="dummy", client=mock_client),
    )
    monkeypatch.setattr(chat_endpoint, "chatbot_service", service)

    resp = client.post(
        "/api/v1/chat",
        json={
            "messages": [{"role": "user", "content": "Berapa harga cuci komplit reguler per kilo?"}]
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["message"]["meta"]["is_fallback"] is True
    assert any(b["type"] == "price_table" for b in data["message"]["blocks"])


def test_chat_endpoint_normalizes_mixed_ood_guardrail(monkeypatch, rag_svc: RAGService):
    mock_client = MagicMock()
    service = ChatbotService(
        rag_svc=rag_svc,
        llm_svc=LLMService(api_key="dummy", client=mock_client),
    )
    monkeypatch.setattr(chat_endpoint, "chatbot_service", service)

    # Sapaan + OOD -> tetap ditolak keras sebagai OUT_OF_DOMAIN tanpa blocks/server_action
    mock_client.create.return_value = LLMChatbotDecision(
        reply_text="Maaf Kak, resep masakan di luar layanan JB Laundry.",
        resolved_intents=["SAPAAN", "OUT_OF_DOMAIN"],
        show_price_table_service_ids=["reguler"],
        show_pickup_form=True,
    )
    resp_ood = client.post(
        "/api/v1/chat",
        json={"messages": [{"role": "user", "content": "Halo kak, bagi resep nasi goreng dong"}]},
    )
    assert resp_ood.status_code == 200
    data_ood = resp_ood.json()
    assert data_ood["message"]["meta"]["resolved_intents"] == ["OUT_OF_DOMAIN"]
    assert data_ood["message"]["blocks"] == []
    assert data_ood["server_action"] is None

    # Business intent + OOD -> buang OUT_OF_DOMAIN dari resolved_intents
    mock_client.create.return_value = LLMChatbotDecision(
        reply_text="Berikut tarif reguler JB Laundry:",
        resolved_intents=["TANYA_TARIF", "OUT_OF_DOMAIN"],
        show_price_table_service_ids=["reguler"],
    )
    resp_biz = client.post(
        "/api/v1/chat",
        json={"messages": [{"role": "user", "content": "Tarif reguler berapa dan cuaca besok?"}]},
    )
    assert resp_biz.status_code == 200
    assert resp_biz.json()["message"]["meta"]["resolved_intents"] == ["TANYA_TARIF"]
    assert [b["type"] for b in resp_biz.json()["message"]["blocks"]] == ["price_table"]


@pytest.mark.parametrize(
    "query,expected_intent,expected_snippet",
    [
        ("Outlet buka hari Minggu gak ya?", "INFO_FAQ", "07.00"),
        ("Alamat outlet di mana?", "INFO_FAQ", "Duren Sawit"),
        ("Bisa bayar pakai QRIS gak?", "INFO_FAQ", "QRIS"),
    ],
)
def test_offline_fallback_handles_operational_faq_without_wrong_cards(
    monkeypatch,
    rag_svc: RAGService,
    query: str,
    expected_intent: str,
    expected_snippet: str,
):
    service = ChatbotService(
        rag_svc=rag_svc,
        llm_svc=LLMService(api_key="", client=None),
    )
    monkeypatch.setattr(chat_endpoint, "chatbot_service", service)

    resp = client.post("/api/v1/chat", json={"messages": [{"role": "user", "content": query}]})
    assert resp.status_code == 200
    data = resp.json()
    assert data["message"]["meta"]["is_fallback"] is True
    assert data["message"]["meta"]["resolved_intents"] == [expected_intent]
    assert data["message"]["blocks"] == []
    assert data["server_action"] is None
    assert expected_snippet in data["message"]["text"]


def test_offline_fallback_ood_zone3_and_order_quick_replies(monkeypatch, rag_svc: RAGService):
    service = ChatbotService(
        rag_svc=rag_svc,
        llm_svc=LLMService(api_key="", client=None),
    )
    monkeypatch.setattr(chat_endpoint, "chatbot_service", service)

    # OOD di Zone 3 tidak jatuh ke SAPAAN
    resp_ood = client.post(
        "/api/v1/chat",
        json={"messages": [{"role": "user", "content": "Kurir JNE paket shopee belum datang komplain"}]},
    )
    assert resp_ood.status_code == 200
    assert resp_ood.json()["message"]["meta"]["resolved_intents"] == ["OUT_OF_DOMAIN"]
    assert resp_ood.json()["message"]["blocks"] == []

    # PEMESANAN offline tidak menampilkan quick reply duplikat 'Saya mau pesan pick-up'
    resp_order = client.post(
        "/api/v1/chat",
        json={"messages": [{"role": "user", "content": "Mau pesan cuci reguler 5 kg di Jl. Melati"}]},
    )
    assert resp_order.status_code == 200
    order_data = resp_order.json()
    assert order_data["message"]["meta"]["resolved_intents"] == ["PEMESANAN"]
    assert [b["type"] for b in order_data["message"]["blocks"]] == ["action_card"]
    assert "Saya mau pesan pick-up" not in order_data["message"]["quick_replies"]


def test_offline_fallback_order_lookup_and_complaint_contract(monkeypatch, rag_svc: RAGService):
    service = ChatbotService(
        rag_svc=rag_svc,
        llm_svc=LLMService(api_key="", client=None),
    )
    monkeypatch.setattr(chat_endpoint, "chatbot_service", service)

    # Kode Lacak 8 karakter dengan prefix #, lowercase, atau strip opsional tetap diekstrak ke format kanonik JBLXXXXX
    for user_text in (
        "Cek status cucian kode #jbl7k9m2",
        "Cek status cucian kode JBL-7K9M2",
    ):
        resp = client.post("/api/v1/chat", json={"messages": [{"role": "user", "content": user_text}]})
        assert resp.status_code == 200
        data = resp.json()
        assert data["server_action"] == {
            "type": "LOOKUP_ORDER",
            "order_id": "JBL7K9M2",
            "complaint_summary": None,
        }

    # UUID dari tautan nota publik juga didukung dan dinormalisasi ke lowercase
    resp_uuid = client.post(
        "/api/v1/chat",
        json={
            "messages": [
                {"role": "user", "content": "Cek status 6F1C2D4E-1A2B-4C3D-8E9F-0A1B2C3D4E5F"}
            ]
        },
    )
    assert resp_uuid.status_code == 200
    assert resp_uuid.json()["server_action"] == {
        "type": "LOOKUP_ORDER",
        "order_id": "6f1c2d4e-1a2b-4c3d-8e9f-0a1b2c3d4e5f",
        "complaint_summary": None,
    }

    # Kode sekuensial, kode ambigu, format lama, atau nama saja tidak boleh memicu LOOKUP_ORDER dan tidak meminta nama
    for user_text in (
        "Cek status nota JB-205",
        "Cek status nota JBL-20261208-003",
        "Cek status kode JBL0O1I2",
        "Cek status cucian atas nama Budi",
    ):
        resp_missing = client.post(
            "/api/v1/chat",
            json={"messages": [{"role": "user", "content": user_text}]},
        )
        assert resp_missing.status_code == 200
        missing_data = resp_missing.json()
        assert missing_data["server_action"] is None
        assert "JBL7K9M2" in missing_data["message"]["text"]
        assert "nama" not in missing_data["message"]["text"].lower()

    # KELUHAN offline mengekstrak Kode Lacak 8 karakter JBLXXXXX
    resp_complaint = client.post(
        "/api/v1/chat",
        json={"messages": [{"role": "user", "content": "Baju saya luntur kode #jbl-7k9m2"}]},
    )
    assert resp_complaint.status_code == 200
    complaint_data = resp_complaint.json()
    assert complaint_data["server_action"]["type"] == "CREATE_COMPLAINT"
    assert complaint_data["server_action"]["order_id"] == "JBL7K9M2"


def test_chat_endpoint_rejects_empty_last_message():
    resp = client.post(
        "/api/v1/chat",
        json={"messages": [{"role": "user", "content": "   "}]},
    )
    assert resp.status_code == 400


def test_chat_endpoint_enforces_schema_max_lengths():
    resp_too_long_msg = client.post(
        "/api/v1/chat",
        json={"messages": [{"role": "user", "content": "a" * 4001}]},
    )
    assert resp_too_long_msg.status_code == 422

    too_many_messages = [{"role": "user", "content": "halo"} for _ in range(51)]
    resp_too_many = client.post(
        "/api/v1/chat",
        json={"messages": too_many_messages},
    )
    assert resp_too_many.status_code == 422


def test_kb_lacak_status_enforces_order_code_only_contract():
    kb_path = Path("app/data/knowledge_base.json")
    data = json.loads(kb_path.read_text(encoding="utf-8"))
    doc = next((item for item in data["documents"] if item.get("id") == "kb_lacak_status"), None)
    assert doc is not None
    content = doc["content"]
    assert "Kode Lacak" in content
    assert "JBLXXXXX" in content
    assert "JBL7K9M2" in content
    assert "JB-xxx" not in content
    assert "ORD-xxx" not in content
    assert "nama pelanggan saja" in content.lower()


def test_order_lookup_schema_cleanup():
    assert "customer_name" not in ServerAction.model_fields
    assert "order_lookup_name" not in LLMChatbotDecision.model_fields


@pytest.mark.parametrize(
    "raw_lookup_id,user_text",
    [
        ("JB-205", "Cek status cucian saya"),
        ("Budi Santoso", "Cek status cucian atas nama Budi Santoso"),
        ("JBL7K9M2X", "Cek kode JBL7K9M2X"),
        ("JBL7K9M2-extra", "Cek kode JBL7K9M2-extra"),
        ("JBL0O1I2", "Cek kode lacak JBL0O1I2"),
        ("JBL-20261208-003", "Cek nota JBL-20261208-003"),
    ],
)
def test_online_lookup_order_rejects_non_canonical_order_lookup_id(
    monkeypatch,
    rag_svc: RAGService,
    raw_lookup_id: str,
    user_text: str,
):
    mock_client = MagicMock()
    mock_client.create.return_value = LLMChatbotDecision(
        reply_text="Boleh sebutkan Kode Lacak 8 karakter Kakak (contoh: JBL7K9M2)?",
        resolved_intents=["TANYA_STATUS"],
        trigger_order_lookup=True,
        order_lookup_id=raw_lookup_id,
    )
    service = ChatbotService(
        rag_svc=rag_svc,
        llm_svc=LLMService(api_key="dummy", client=mock_client),
    )
    monkeypatch.setattr(chat_endpoint, "chatbot_service", service)

    resp = client.post(
        "/api/v1/chat",
        json={"messages": [{"role": "user", "content": user_text}]},
    )
    assert resp.status_code == 200
    assert resp.json()["server_action"] is None


@pytest.mark.parametrize(
    "raw_lookup_id,expected_order_id",
    [
        ("#jbl7k9m2", "JBL7K9M2"),
        ("JBL-7K9M2", "JBL7K9M2"),
        (
            "https://jblaundry.id/nota/6F1C2D4E-1A2B-4C3D-8E9F-0A1B2C3D4E5F",
            "6f1c2d4e-1a2b-4c3d-8e9f-0a1b2c3d4e5f",
        ),
    ],
)
def test_online_lookup_order_normalizes_valid_order_lookup_id(
    monkeypatch,
    rag_svc: RAGService,
    raw_lookup_id: str,
    expected_order_id: str,
):
    mock_client = MagicMock()
    mock_client.create.return_value = LLMChatbotDecision(
        reply_text="Sebentar Kak, sedang saya cek status pesanannya.",
        resolved_intents=["TANYA_STATUS"],
        trigger_order_lookup=True,
        order_lookup_id=raw_lookup_id,
    )
    service = ChatbotService(
        rag_svc=rag_svc,
        llm_svc=LLMService(api_key="dummy", client=mock_client),
    )
    monkeypatch.setattr(chat_endpoint, "chatbot_service", service)

    resp = client.post(
        "/api/v1/chat",
        json={"messages": [{"role": "user", "content": f"Cek kode {raw_lookup_id}"}]},
    )
    assert resp.status_code == 200
    assert resp.json()["server_action"] == {
        "type": "LOOKUP_ORDER",
        "order_id": expected_order_id,
        "complaint_summary": None,
    }


def test_quick_replies_strip_fabricated_short_and_non_canonical_jbl_chips(
    monkeypatch,
    rag_svc: RAGService,
):
    mock_client = MagicMock()
    service = ChatbotService(
        rag_svc=rag_svc,
        llm_svc=LLMService(api_key="dummy", client=mock_client),
    )
    monkeypatch.setattr(chat_endpoint, "chatbot_service", service)

    mock_client.create.return_value = LLMChatbotDecision(
        reply_text="Boleh info Kode Lacak Kakak?",
        resolved_intents=["TANYA_STATUS"],
        quick_replies=[
            "Cek nota JBL-205",
            "Cek nota JBL-241126-014",
            "Cek kode JBL7K9M2",
            "Cek kode JBL0O1I2",
            "Cek kode JBLXXXXX",
            "Berapa daftar harganya?",
        ],
    )
    resp = client.post(
        "/api/v1/chat",
        json={"messages": [{"role": "user", "content": "Cek cucian saya dong"}]},
    )
    assert resp.status_code == 200
    assert resp.json()["message"]["quick_replies"] == ["Berapa daftar harganya?"]

    mock_client.create.return_value = LLMChatbotDecision(
        reply_text="Baik Kak, sedang saya cek ya.",
        resolved_intents=["TANYA_STATUS"],
        quick_replies=["Cek ulang JBL7K9M2", "Cek nota JBL-241126-014", "Cek kode JBL0O1I2"],
    )
    resp_user_mentioned = client.post(
        "/api/v1/chat",
        json={"messages": [{"role": "user", "content": "Cek kode #jbl-7k9m2"}]},
    )
    assert resp_user_mentioned.status_code == 200
    assert resp_user_mentioned.json()["message"]["quick_replies"] == [
        "Cek ulang JBL7K9M2"
    ]


def test_offline_fallback_status_routing_quick_replies_and_complaint_precedence(
    monkeypatch,
    rag_svc: RAGService,
):
    service = ChatbotService(
        rag_svc=rag_svc,
        llm_svc=LLMService(api_key="", client=None),
    )
    monkeypatch.setattr(chat_endpoint, "chatbot_service", service)

    # 1. Kode Lacak kanonik -> TANYA_STATUS + LOOKUP_ORDER + quick_replies tanpa "Saya lupa kode lacak"
    resp_code = client.post(
        "/api/v1/chat",
        json={"messages": [{"role": "user", "content": "Cek kode lacak JBL7K9M2"}]},
    )
    assert resp_code.status_code == 200
    code_data = resp_code.json()
    assert code_data["message"]["meta"]["resolved_intents"] == ["TANYA_STATUS"]
    assert code_data["server_action"] == {
        "type": "LOOKUP_ORDER",
        "order_id": "JBL7K9M2",
        "complaint_summary": None,
    }
    assert "Saya lupa kode lacak" not in code_data["message"]["quick_replies"]

    # 2. Tautan nota digital dengan UUID -> TANYA_STATUS + LOOKUP_ORDER UUID lowercase
    resp_url = client.post(
        "/api/v1/chat",
        json={
            "messages": [
                {
                    "role": "user",
                    "content": "Cek nota https://jblaundry.id/nota/6f1c2d4e-1a2b-4c3d-8e9f-0a1b2c3d4e5f",
                }
            ]
        },
    )
    assert resp_url.status_code == 200
    url_data = resp_url.json()
    assert url_data["message"]["meta"]["resolved_intents"] == ["TANYA_STATUS"]
    assert url_data["server_action"]["type"] == "LOOKUP_ORDER"
    assert url_data["server_action"]["order_id"] == "6f1c2d4e-1a2b-4c3d-8e9f-0a1b2c3d4e5f"

    # 3. Sapaan + cek status + Kode Lacak kanonik -> TANYA_STATUS + LOOKUP_ORDER
    resp_greet_status = client.post(
        "/api/v1/chat",
        json={"messages": [{"role": "user", "content": "Halo kak, cek status JBL-7K9M2"}]},
    )
    assert resp_greet_status.status_code == 200
    greet_data = resp_greet_status.json()
    assert greet_data["message"]["meta"]["resolved_intents"] == ["TANYA_STATUS"]
    assert greet_data["server_action"]["order_id"] == "JBL7K9M2"

    # 4. Nama saja -> TANYA_STATUS tanpa server_action, minta Kode Lacak JBL7K9M2, tidak menyebut "nama"
    resp_name = client.post(
        "/api/v1/chat",
        json={"messages": [{"role": "user", "content": "Status pesanan Budi"}]},
    )
    assert resp_name.status_code == 200
    name_data = resp_name.json()
    assert name_data["message"]["meta"]["resolved_intents"] == ["TANYA_STATUS"]
    assert name_data["server_action"] is None
    assert "JBL7K9M2" in name_data["message"]["text"]
    assert "nama" not in name_data["message"]["text"].lower()

    # 5. Keluhan dengan Kode Lacak -> tetap KELUHAN + CREATE_COMPLAINT (tidak dibajak LOOKUP_ORDER)
    resp_complaint = client.post(
        "/api/v1/chat",
        json={"messages": [{"role": "user", "content": "Baju saya hilang JBL7K9M2"}]},
    )
    assert resp_complaint.status_code == 200
    complaint_data = resp_complaint.json()
    assert complaint_data["message"]["meta"]["resolved_intents"] == ["KELUHAN"]
    assert complaint_data["server_action"]["type"] == "CREATE_COMPLAINT"
    assert complaint_data["server_action"]["order_id"] == "JBL7K9M2"


def test_online_server_action_order_id_grounding_and_canonical_enforcement(
    monkeypatch,
    rag_svc: RAGService,
):
    mock_client = MagicMock()
    service = ChatbotService(
        rag_svc=rag_svc,
        llm_svc=LLMService(api_key="dummy", client=mock_client),
    )
    monkeypatch.setattr(chat_endpoint, "chatbot_service", service)

    # 1. LLM menghalusinasi contoh prompt/assistant JBL7K9M2 pada LOOKUP_ORDER -> ditolak
    mock_client.create.return_value = LLMChatbotDecision(
        reply_text="Sedang saya cek status pesanannya ya Kak.",
        resolved_intents=["TANYA_STATUS"],
        trigger_order_lookup=True,
        order_lookup_id="JBL7K9M2",
    )
    resp_hallucinated_lookup = client.post(
        "/api/v1/chat",
        json={
            "messages": [
                {"role": "user", "content": "Lacak cucian saya"},
                {
                    "role": "assistant",
                    "content": "Boleh informasikan Kode Lacak 8 karakter Kakak (contoh: JBL7K9M2)?",
                },
                {"role": "user", "content": "Saya lupa kode lacaknya"},
            ]
        },
    )
    assert resp_hallucinated_lookup.status_code == 200
    assert resp_hallucinated_lookup.json()["server_action"] is None

    # 2. LLM menghalusinasi contoh prompt atau format non-kanonik pada CREATE_COMPLAINT -> order_id=None
    for raw_complaint_id, user_text in (
        ("JBL7K9M2", "Baju saya luntur banget kak"),
        ("JB-205", "Baju saya luntur nota JB-205"),
        ("JBL-20261208-003", "Baju saya luntur nota JBL-20261208-003"),
        ("tidak ada", "Baju saya rusak, tidak ada nota"),
    ):
        mock_client.create.return_value = LLMChatbotDecision(
            reply_text="Mohon maaf atas kendalanya, Kak.",
            resolved_intents=["KELUHAN"],
            trigger_complaint_escalation=True,
            complaint_summary="Keluhan cucian",
            complaint_order_id=raw_complaint_id,
        )
        resp_complaint = client.post(
            "/api/v1/chat",
            json={"messages": [{"role": "user", "content": user_text}]},
        )
        assert resp_complaint.status_code == 200
        data = resp_complaint.json()
        assert data["server_action"]["type"] == "CREATE_COMPLAINT"
        assert data["server_action"]["order_id"] is None
        assert data["message"]["blocks"][0]["type"] == "complaint_card"
        assert data["message"]["blocks"][0]["order_id"] is None

    # 3. Multi-turn: Kode Lacak yang benar-benar disebut user di turn sebelumnya tetap valid
    mock_client.create.return_value = LLMChatbotDecision(
        reply_text="Sebentar Kak, sedang saya cek ulang kode JBL9P3Q4 ya.",
        resolved_intents=["TANYA_STATUS"],
        trigger_order_lookup=True,
        order_lookup_id="JBL9P3Q4",
    )
    resp_multi_turn = client.post(
        "/api/v1/chat",
        json={
            "messages": [
                {"role": "user", "content": "Kode lacak saya #jbl-9p3q4"},
                {"role": "assistant", "content": "Baik Kak, ada yang bisa saya bantu dengan kode tersebut?"},
                {"role": "user", "content": "Sudah selesai belum ya?"},
            ]
        },
    )
    assert resp_multi_turn.status_code == 200
    assert resp_multi_turn.json()["server_action"] == {
        "type": "LOOKUP_ORDER",
        "order_id": "JBL9P3Q4",
        "complaint_summary": None,
    }


@pytest.mark.parametrize(
    "raw_quick_replies",
    [
        [],
        ["Cek nota JBL-20261208-999", "Kode lacak saya JBL-..."],
    ],
)
def test_online_lookup_order_quick_reply_fallback_parity(
    monkeypatch,
    rag_svc: RAGService,
    raw_quick_replies: list[str],
):
    mock_client = MagicMock()
    mock_client.create.return_value = LLMChatbotDecision(
        reply_text="Baik Kak, sedang kami cek status cuciannya.",
        resolved_intents=["TANYA_STATUS"],
        trigger_order_lookup=True,
        order_lookup_id="JBL7K9M2",
        quick_replies=raw_quick_replies,
    )
    service = ChatbotService(
        rag_svc=rag_svc,
        llm_svc=LLMService(api_key="dummy", client=mock_client),
    )
    monkeypatch.setattr(chat_endpoint, "chatbot_service", service)

    resp = client.post(
        "/api/v1/chat",
        json={"messages": [{"role": "user", "content": "Cek kode JBL7K9M2"}]},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["server_action"]["type"] == "LOOKUP_ORDER"
    assert data["message"]["quick_replies"] == [
        "Berapa daftar harganya?",
        "Bisa hubungi admin langsung?",
    ]


@pytest.mark.parametrize(
    "ood_query",
    [
        "Status pengiriman paket Shopee saya gimana?",
        "Lacak resi JNE dong",
        "Lacak paket JNE",
        "Apakah cuaca hari ini statusnya hujan?",
        "Status baterai HP saya kok cepat habis ya",
        "Status proyek pembangunan jembatan",
        "Status pesanan Shopee saya",
        "Kurir JNE paket shopee sudah selesai belum?",
        "ID transaksi Shopee 6f1c2d4e-1a2b-4c3d-8e9f-0a1b2c3d4e5f",
        "Cek status pesanan Shopee 6f1c2d4e-1a2b-4c3d-8e9f-0a1b2c3d4e5f",
    ],
)
def test_offline_fallback_blocks_ood_queries_with_status_words(
    monkeypatch,
    rag_svc: RAGService,
    ood_query: str,
):
    service = ChatbotService(
        rag_svc=rag_svc,
        llm_svc=LLMService(api_key="", client=None),
    )
    monkeypatch.setattr(chat_endpoint, "chatbot_service", service)

    resp = client.post(
        "/api/v1/chat",
        json={"messages": [{"role": "user", "content": ood_query}]},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["message"]["meta"]["resolved_intents"] == ["OUT_OF_DOMAIN"]
    assert data["message"]["blocks"] == []
    assert data["server_action"] is None


def test_offline_fallback_nota_lookup_not_hijacked_by_keluhan_and_bare_uuid_supported(
    monkeypatch,
    rag_svc: RAGService,
):
    service = ChatbotService(
        rag_svc=rag_svc,
        llm_svc=LLMService(api_key="", client=None),
    )
    monkeypatch.setattr(chat_endpoint, "chatbot_service", service)

    # 1. Pure kode lacak lookup (termasuk bare tracking code & yang diklasifikasi KELUHAN oleh model lokal) -> TANYA_STATUS + LOOKUP_ORDER
    for user_text in ("JBL7K9M2", "Nota #jbl7k9m2", "Kode lacak jbl-7k9m2"):
        resp = client.post(
            "/api/v1/chat",
            json={"messages": [{"role": "user", "content": user_text}]},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["message"]["meta"]["resolved_intents"] == ["TANYA_STATUS"]
        assert data["message"]["blocks"] == []
        assert data["server_action"] == {
            "type": "LOOKUP_ORDER",
            "order_id": "JBL7K9M2",
            "complaint_summary": None,
        }

    # 2. Bare UUID (single-turn maupun multi-turn) -> TANYA_STATUS + LOOKUP_ORDER lowercase
    for uuid_text in (
        "6f1c2d4e-1a2b-4c3d-8e9f-0a1b2c3d4e5f",
        "6F1C2D4E-1A2B-4C3D-8E9F-0A1B2C3D4E5F",
    ):
        resp_uuid = client.post(
            "/api/v1/chat",
            json={"messages": [{"role": "user", "content": uuid_text}]},
        )
        assert resp_uuid.status_code == 200
        uuid_data = resp_uuid.json()
        assert uuid_data["message"]["meta"]["resolved_intents"] == ["TANYA_STATUS"]
        assert uuid_data["server_action"] == {
            "type": "LOOKUP_ORDER",
            "order_id": "6f1c2d4e-1a2b-4c3d-8e9f-0a1b2c3d4e5f",
            "complaint_summary": None,
        }

    # 3. Kata 5 huruf setelah JBL ("JBL sudah") tidak boleh salah diekstrak menjadi "JBLSUDAH"
    resp_jbl_sudah = client.post(
        "/api/v1/chat",
        json={"messages": [{"role": "user", "content": "Status nota JBL sudah selesai belum?"}]},
    )
    assert resp_jbl_sudah.status_code == 200
    assert resp_jbl_sudah.json()["message"]["meta"]["resolved_intents"] == ["TANYA_STATUS"]
    assert resp_jbl_sudah.json()["server_action"] is None

    # 4. Status cucian tanpa kode lacak tetap TANYA_STATUS (server_action=None) & tarif "paket" tidak kena OOD
    resp_status_no_code = client.post(
        "/api/v1/chat",
        json={"messages": [{"role": "user", "content": "Status cucian saya gimana?"}]},
    )
    assert resp_status_no_code.status_code == 200
    assert resp_status_no_code.json()["message"]["meta"]["resolved_intents"] == ["TANYA_STATUS"]
    assert resp_status_no_code.json()["server_action"] is None

    resp_tariff_paket = client.post(
        "/api/v1/chat",
        json={"messages": [{"role": "user", "content": "Paket express sehari selesai kena biaya berapa per kg?"}]},
    )
    assert resp_tariff_paket.status_code == 200
    assert resp_tariff_paket.json()["message"]["meta"]["resolved_intents"] == ["TANYA_TARIF"]
    assert any(b["type"] == "price_table" for b in resp_tariff_paket.json()["message"]["blocks"])


@pytest.mark.parametrize(
    "legacy_or_forgot_query",
    [
        "Saya lupa kode lacak",
        "Lupa kode lacak",
        "Saya lupa nomor nota",
        "Lupa kode nota",
        "Cek nota",
        "Cek nota saya",
        "Cek nota JBL-20261208-003",
        "Nota #jbl-20261208-003",
        "JBL-20261208-003",
        "Cek kode lacak JBL0O1I2",
        "Cek nota JB-205",
        "Nota saya JBL-205",
        "Nomor nota saya JB-205",
        "JB-205",
        "Cek nota ORD-202611-001",
        "Cek nota JBL-20261208-003-extra",
    ],
)
def test_offline_fallback_legacy_and_forgot_nota_route_to_status_without_complaint(
    monkeypatch,
    rag_svc: RAGService,
    legacy_or_forgot_query: str,
):
    service = ChatbotService(
        rag_svc=rag_svc,
        llm_svc=LLMService(api_key="", client=None),
    )
    monkeypatch.setattr(chat_endpoint, "chatbot_service", service)

    resp = client.post(
        "/api/v1/chat",
        json={"messages": [{"role": "user", "content": legacy_or_forgot_query}]},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["message"]["meta"]["resolved_intents"] == ["TANYA_STATUS"]
    assert data["message"]["blocks"] == []
    assert data["server_action"] is None
    assert "JBL7K9M2" in data["message"]["text"]


def test_offline_fallback_explicit_complaint_with_legacy_nota_and_mixed_operational_lookup(
    monkeypatch,
    rag_svc: RAGService,
):
    service = ChatbotService(
        rag_svc=rag_svc,
        llm_svc=LLMService(api_key="", client=None),
    )
    monkeypatch.setattr(chat_endpoint, "chatbot_service", service)

    # 1. Keluhan eksplisit dengan format nota lama tetap KELUHAN + CREATE_COMPLAINT (order_id=None)
    resp_complaint = client.post(
        "/api/v1/chat",
        json={"messages": [{"role": "user", "content": "Baju saya luntur nota JB-205"}]},
    )
    assert resp_complaint.status_code == 200
    complaint_data = resp_complaint.json()
    assert complaint_data["message"]["meta"]["resolved_intents"] == ["KELUHAN"]
    assert complaint_data["server_action"]["type"] == "CREATE_COMPLAINT"
    assert complaint_data["server_action"]["order_id"] is None

    # 2. Valid LOOKUP_ORDER + pertanyaan jam buka tidak ditelan operational_chunk
    for query, expected_order_id in (
        ("Cek kode JBL7K9M2 buka jam berapa?", "JBL7K9M2"),
        (
            "Cek nota 6f1c2d4e-1a2b-4c3d-8e9f-0a1b2c3d4e5f buka jam berapa?",
            "6f1c2d4e-1a2b-4c3d-8e9f-0a1b2c3d4e5f",
        ),
    ):
        resp_mixed = client.post(
            "/api/v1/chat",
            json={"messages": [{"role": "user", "content": query}]},
        )
        assert resp_mixed.status_code == 200
        mixed_data = resp_mixed.json()
        assert mixed_data["message"]["meta"]["resolved_intents"] == ["TANYA_STATUS"]
        assert mixed_data["server_action"] == {
            "type": "LOOKUP_ORDER",
            "order_id": expected_order_id,
            "complaint_summary": None,
        }


@pytest.mark.parametrize(
    "forgot_query",
    [
        "Saya lupa kode lacak",
        "Lupa kode lacak",
        "Saya lupa kode lacaknya",
        "Lupa kode lacaknya",
        "Saya lupa nomor nota",
        "Saya lupa nomor notanya",
        "Lupa kode nota",
    ],
)
def test_offline_fallback_forgot_nota_guides_to_whatsapp_and_admin_without_looping(
    monkeypatch,
    rag_svc: RAGService,
    forgot_query: str,
):
    service = ChatbotService(
        rag_svc=rag_svc,
        llm_svc=LLMService(api_key="", client=None),
    )
    monkeypatch.setattr(chat_endpoint, "chatbot_service", service)

    resp = client.post(
        "/api/v1/chat",
        json={"messages": [{"role": "user", "content": forgot_query}]},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["message"]["meta"]["resolved_intents"] == ["TANYA_STATUS"]
    assert data["server_action"] is None
    assert "WhatsApp" in data["message"]["text"]
    assert "admin" in data["message"]["text"].lower()
    assert "JBL7K9M2" in data["message"]["text"]
    assert "Saya lupa kode lacak" not in data["message"]["quick_replies"]
    assert "Bisa hubungi admin langsung?" in data["message"]["quick_replies"]


def test_satuan_v2_catalog_and_keywords_synced_with_uat(rag_svc: RAGService):
    """Memverifikasi katalog satuan v2 (PR #42/#43) dan keyword Cuci Saja (PR #35) aktif di RAG."""
    block = rag_svc.build_price_table_block(
        service_ids=["kemeja_koko", "sprei", "bed_cover", "selimut", "dry_clean"],
        highlighted_ids=["sprei"],
    )
    assert block is not None
    labels = [item.label for grp in block.groups for item in grp.items]
    assert "Kemeja / Koko" in labels
    assert "Sprei" in labels
    assert "Bed Cover" in labels
    assert "Selimut" in labels
    assert "Dry Clean" in labels
    assert "acuan" in block.footnote.lower()

    results = rag_svc.retrieve("harga cuci saja tanpa setrika berapa", top_k=3)
    assert any(r.doc_id == "kb_tarif_kiloan" for r in results)

    satuan_results = rag_svc.retrieve("harga kemeja koko sprei rample dry clean", top_k=3)
    assert any(r.doc_id == "kb_tarif_satuan" for r in satuan_results)


def test_offline_fallback_merges_multiple_retrieved_tariff_chunks(
    monkeypatch,
    rag_svc: RAGService,
):
    """Saat LLM offline, pertanyaan multi-kategori tarif menampilkan seluruh grup tarif relevan."""
    service = ChatbotService(
        rag_svc=rag_svc,
        llm_svc=LLMService(api_key="", client=None),
    )
    monkeypatch.setattr(chat_endpoint, "chatbot_service", service)

    resp = client.post(
        "/api/v1/chat",
        json={
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Tolong jelaskan daftar lengkap tarif JB Laundry untuk "
                        "cuci komplit reguler, express, kilat, jasa setrika reguler, "
                        "dan treatment noda."
                    ),
                }
            ]
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    price_blocks = [b for b in data["message"]["blocks"] if b["type"] == "price_table"]
    assert len(price_blocks) == 1
    item_labels = {item["label"] for grp in price_blocks[0]["groups"] for item in grp["items"]}
    assert {"Reguler", "Express", "Kilat", "Setrika Reguler", "Treatment Noda Membandel"}.issubset(
        item_labels
    )


def test_offline_extraction_cuci_saja_and_uat_notes_and_name():
    """Memverifikasi perbaikan fallback offline CS042-104 (cuci saja, Saya Dina, baju putih/kerudung/plastik)."""
    from app.schemas.chat import AdditionalServiceEnum
    from app.services.fallbacks.offline_fallback import regex_order_extraction_fallback

    cuci_saja = regex_order_extraction_fallback("Mau cuci saja 3 kg atas nama Budi")
    assert cuci_saja.additional_service == AdditionalServiceEnum.LAINNYA

    cuci_aja = regex_order_extraction_fallback("Tolong cuci aja tanpa setrika 4 kg")
    assert cuci_aja.additional_service == AdditionalServiceEnum.LAINNYA

    dina = regex_order_extraction_fallback(
        "Pak dengan Jb laundry? Saya Dina, mau laundry sore ini bisa ga yah Pak? Sama tempat nya dengan Sari"
    )
    assert dina.customer_name == "Dina"
    assert dina.needs_manual_review is True

    white_shirt = regex_order_extraction_fallback(
        "Oiya pak di cucian nanti ada baju putih di plastik mau dicuci terpisah ya pak"
    )
    assert "baju putih" in (white_shirt.notes or "").lower()
    assert "plastik" in (white_shirt.notes or "").lower()
    assert "cuci terpisah" in (white_shirt.notes or "").lower()

    kerudung = regex_order_extraction_fallback(
        "Pak ad krudung 3 dlm plastik putih tlg cuci pisah ya pak"
    )
    assert "krudung" in (kerudung.notes or "").lower()
    assert "plastik putih" in (kerudung.notes or "").lower()
