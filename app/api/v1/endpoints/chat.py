from fastapi import APIRouter, HTTPException, status
from app.schemas.chatbot import ChatRequest, ChatResponse
from app.services.chat_service import chatbot_service

router = APIRouter()


@router.post(
    "/chat",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
    summary="Chatbot Website Multi-Turn (UDRIL + Adaptive FAISS RAG)",
    description=(
        "Menerima riwayat percakapan messages[] dari Backend Express, menjalankan "
        "Uncertainty-Driven Cascade (model intent lokal + FAISS RAG + LLM terstruktur), "
        "dan mengembalikan balasan teks beserta Server-Driven UI blocks dan server_action."
    ),
)
async def chat_endpoint(payload: ChatRequest) -> ChatResponse:
    last_msg = payload.messages[-1]
    if last_msg.role != "user":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Pesan terakhir dalam messages[] harus berasal dari role 'user'.",
        )
    if not last_msg.content.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Konten pesan terakhir tidak boleh kosong.",
        )

    return chatbot_service.handle_chat(
        messages=payload.messages,
        session_id=payload.session_id,
    )
