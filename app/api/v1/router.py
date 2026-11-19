from fastapi import APIRouter
from app.api.v1.endpoints import parse_chat, turnaround, draft_message, webhook

api_router = APIRouter()

# Rute standar v1
api_router.include_router(parse_chat.router, tags=["AI - Parsing Chat & Ekstraksi"])
api_router.include_router(turnaround.router, tags=["DS - Prediksi Waktu Selesai"])
api_router.include_router(draft_message.router, tags=["AI - Generator Draf Pesan"])
api_router.include_router(webhook.router, tags=["Bot - Webhook Kanal Komunikasi"])

# Rute alias kompatibilitas untuk kemudahan integrasi dengan backend Express
api_router.include_router(
    parse_chat.router,
    prefix="/ai",
    tags=["Alias Kompatibilitas Express"],
    include_in_schema=False,
)
api_router.include_router(
    turnaround.router,
    prefix="/ds",
    tags=["Alias Kompatibilitas Express"],
    include_in_schema=False,
)
