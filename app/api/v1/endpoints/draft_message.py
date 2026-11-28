import time
from fastapi import APIRouter, status
from app.schemas.draft import DraftMessageRequest, DraftMessageResponse
from app.services.llm_service import build_wa_link, llm_service

router = APIRouter()


@router.post(
    "/draft-message",
    response_model=DraftMessageResponse,
    status_code=status.HTTP_200_OK,
    summary="Generator Draf Pesan Konfirmasi WhatsApp",
    description="Menghasilkan draf teks pesan konfirmasi pesanan WhatsApp yang ramah dan siap dikirim ke nomor pelanggan.",
)
async def draft_message(payload: DraftMessageRequest) -> DraftMessageResponse:
    start_time = time.perf_counter()
    draft_text, is_fallback = llm_service.generate_draft_message(
        customer_name=payload.customer_name,
        service_name=payload.service_name,
        total_price=payload.total_price,
        estimated_completion=payload.estimated_completion,
        order_id=payload.order_id,
        payment_status=payload.payment_status,
    )
    wa_link = build_wa_link(payload.phone_number, draft_text)
    duration_ms = round((time.perf_counter() - start_time) * 1000, 2)

    return DraftMessageResponse(
        status="success",
        draft_text=draft_text,
        wa_link=wa_link,
        is_fallback=is_fallback,
        processing_time_ms=duration_ms,
    )
