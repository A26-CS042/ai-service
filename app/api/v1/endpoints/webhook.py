from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse

router = APIRouter()


@router.get("/bot-webhook", summary="Verifikasi Webhook WhatsApp Cloud API (Meta)")
async def verify_webhook(request: Request):
    """
    Endpoint verifikasi token webhook dari Meta for Developers.
    Diaktifkan penuh pada Cycle 3.
    """
    params = request.query_params
    mode = params.get("hub.mode")
    token = params.get("hub.verify_token")
    challenge = params.get("hub.challenge")

    if mode == "subscribe" and token == "jb_laundry_verify_token":
        return int(challenge)
    return JSONResponse(
        status_code=status.HTTP_403_FORBIDDEN,
        content={"detail": "Token verifikasi webhook tidak valid."},
    )


@router.post("/bot-webhook", summary="Penerima Event Pesan Masuk Chatbot")
async def receive_webhook_message(request: Request):
    """
    Menerima event pesan WhatsApp atau Telegram.
    Akan mengarahkan ke pipeline NLP dan membalas secara otomatis pada Cycle 3.
    """
    try:
        body = await request.json()
        return {"status": "received", "event": "message_logged", "payload": body}
    except Exception:
        return {"status": "received"}
