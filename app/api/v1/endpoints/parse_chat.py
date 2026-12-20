import time
from fastapi import APIRouter, HTTPException, status
from app.schemas.chat import (
    ChatParseRequest,
    ChatParseResponse,
    IntentEnum,
    ExtractedEntities,
)
from app.services.intent_classifier import intent_service
from app.services.llm_service import llm_service

router = APIRouter()


@router.post(
    "/parse-chat",
    response_model=ChatParseResponse,
    status_code=status.HTTP_200_OK,
    summary="Klasifikasi Intensi & Ekstraksi Entitas Pesanan Chat",
    description=(
        "Menerima teks mentah pesan WhatsApp pelanggan, mengklasifikasikan intensi komunikasi, "
        "dan mengekstrak rincian pesanan (nama, layanan, estimasi berat, alamat jemput) ke format JSON."
    ),
)
async def parse_chat(payload: ChatParseRequest) -> ChatParseResponse:
    start_time = time.perf_counter()
    raw_text = payload.text.strip()

    if len(raw_text) < 3:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Teks pesan terlalu pendek untuk diproses (minimal 3 karakter).",
        )

    # 1. Klasifikasi Intensi Chat (Model NLP AI Buatan Sendiri)
    intent, confidence, is_intent_fallback = intent_service.predict(raw_text)

    # 2. Ekstraksi Entitas Pesanan (Jika pesan berupa pemesanan)
    entities = ExtractedEntities()
    is_llm_fallback = False

    if intent == IntentEnum.PEMESANAN:
        entities, is_llm_fallback = llm_service.extract_order_entities(raw_text)
    elif intent == IntentEnum.TANYA_TARIF:
        entities.notes = "Pelanggan menanyakan informasi tarif atau jenis layanan."
        entities.needs_manual_review = True
    elif intent == IntentEnum.TANYA_STATUS:
        entities.notes = "Pelanggan menanyakan status pengerjaan cucian."
        entities.needs_manual_review = True
    elif intent == IntentEnum.KELUHAN:
        entities.notes = "Perhatian: Pesan terdeteksi sebagai keluhan/komplain pelanggan."
        entities.needs_manual_review = True
    elif intent == IntentEnum.OUT_OF_DOMAIN:
        entities.notes = "Pesan terdeteksi di luar topik operasional laundry (Out-of-Domain)."
        entities.needs_manual_review = True

    duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
    is_overall_fallback = is_intent_fallback or is_llm_fallback

    return ChatParseResponse(
        status="success",
        intent=intent,
        confidence=confidence,
        entities=entities,
        is_fallback=is_overall_fallback,
        processing_time_ms=duration_ms,
    )
