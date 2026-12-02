"""Unit & integration tests untuk RAG FAISS, UDRIL uncertainty routing, dan endpoint /api/v1/chat."""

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
    assert [i.label for i in satuan_items] == ["Bed cover"]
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
        reply_text="Sebentar Kak, saya cek status nota JB-205 atas nama Budi Santoso ya.",
        resolved_intents=["TANYA_STATUS"],
        trigger_order_lookup=True,
        order_lookup_id="JB-205",
        order_lookup_name="Budi Santoso",
    )
    resp_lookup = client.post(
        "/api/v1/chat",
        json={
            "messages": [
                {"role": "user", "content": "Lacak Cucian"},
                {"role": "assistant", "content": "Boleh info nomor nota atau nama Kakak?"},
                {"role": "user", "content": "Budi Santoso, nota JB-205"},
            ]
        },
    )
    assert resp_lookup.status_code == 200
    assert resp_lookup.json()["server_action"] == {
        "type": "LOOKUP_ORDER",
        "order_id": "JB-205",
        "customer_name": "Budi Santoso",
        "complaint_summary": None,
    }

    mock_client.create.return_value = LLMChatbotDecision(
        reply_text="Mohon maaf Kak, keluhan baju luntur sudah saya catat dan teruskan ke pemilik.",
        resolved_intents=["KELUHAN"],
        trigger_complaint_escalation=True,
        complaint_summary="Baju kemarin luntur",
        complaint_order_id="JB-112",
    )
    resp_complaint = client.post(
        "/api/v1/chat",
        json={
            "messages": [
                {"role": "user", "content": "Bukan mau pesan, cuma mau komplain baju kemarin luntur nota JB-112"}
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
    assert c_data["server_action"]["order_id"] == "JB-112"
    assert c_data["server_action"]["complaint_summary"] == "Baju kemarin luntur"


def test_chat_endpoint_sanitizes_placeholder_and_fabricated_quick_replies(monkeypatch, rag_svc: RAGService):
    mock_client = MagicMock()
    service = ChatbotService(
        rag_svc=rag_svc,
        llm_svc=LLMService(api_key="dummy", client=mock_client),
    )
    monkeypatch.setattr(chat_endpoint, "chatbot_service", service)

    # Campuran placeholder + nomor nota fiktif + chip valid
    mock_client.create.return_value = LLMChatbotDecision(
        reply_text="Boleh sebutkan nomor nota atau nama Kakak?",
        resolved_intents=["TANYA_STATUS"],
        quick_replies=[
            "Nomor nota saya JB-...",
            "Nama saya ...",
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

    # Jika seluruh chip adalah placeholder, jatuh ke opsi keluar aman TANYA_STATUS
    mock_client.create.return_value = LLMChatbotDecision(
        reply_text="Boleh sebutkan nomor nota atau nama Kakak?",
        resolved_intents=["TANYA_STATUS"],
        quick_replies=["Nomor nota saya JB-...", "Nama saya [isi nama]"],
    )
    resp_all_bad = client.post(
        "/api/v1/chat",
        json={"messages": [{"role": "user", "content": "Cek cucian saya dong"}]},
    )
    assert resp_all_bad.status_code == 200
    assert resp_all_bad.json()["message"]["quick_replies"] == [
        "Saya lupa nomor nota",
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
