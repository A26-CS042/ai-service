from fastapi import APIRouter
from app.api.v1.endpoints import parse_chat, churn, demand, draft_message, webhook, chat, rag

api_router = APIRouter()

# Rute standar v1
api_router.include_router(parse_chat.router, tags=["AI - Parsing Chat & Ekstraksi"])
api_router.include_router(chat.router, tags=["AI - Chatbot Website Multi-Turn & RAG"])
api_router.include_router(rag.router, tags=["AI - Sinkronisasi & Status RAG"])
api_router.include_router(churn.router, tags=["AI + DS - Prediksi Churn Pelanggan"])
api_router.include_router(demand.router, tags=["DS - Prediksi Permintaan Harian"])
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
    chat.router,
    prefix="/ai",
    tags=["Alias Kompatibilitas Express"],
    include_in_schema=False,
)
api_router.include_router(
    rag.router,
    prefix="/ai",
    tags=["Alias Kompatibilitas Express"],
    include_in_schema=False,
)
api_router.include_router(
    churn.router,
    prefix="/ds",
    tags=["Alias Kompatibilitas Express"],
    include_in_schema=False,
)
api_router.include_router(
    demand.router,
    prefix="/ds",
    tags=["Alias Kompatibilitas Express"],
    include_in_schema=False,
)
