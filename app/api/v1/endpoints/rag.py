import secrets
from typing import Optional
from fastapi import APIRouter, Header, HTTPException, status
from app.core.config import settings
from app.schemas.rag import RAGStatusResponse, RAGSyncRequest, RAGSyncResponse
from app.services.rag_service import rag_service

router = APIRouter()


@router.get(
    "/rag/status",
    response_model=RAGStatusResponse,
    status_code=status.HTTP_200_OK,
    summary="Status Indeks RAG & Embedding Backend",
    description="Menampilkan status aktif Knowledge Base, jumlah dokumen terindeks, dan backend embedding (Voyage AI / local_tfidf).",
)
def get_rag_status() -> RAGStatusResponse:
    return RAGStatusResponse(**rag_service.get_status())


@router.post(
    "/rag/sync",
    response_model=RAGSyncResponse,
    status_code=status.HTTP_200_OK,
    summary="Sinkronisasi Dinamis Katalog & Knowledge Base dari Express",
    description=(
        "Menerima pembaruan daftar layanan/tarif (tabel services) dan dokumen FAQ "
        "dari Backend Express/PostgreSQL, lalu membangun ulang indeks FAISS beserta embedding-nya."
    ),
)
def sync_rag_knowledge_base(
    payload: RAGSyncRequest,
    x_internal_secret: Optional[str] = Header(default=None, alias="X-Internal-Secret"),
) -> RAGSyncResponse:
    expected_secret = settings.RAG_SYNC_SECRET.strip()
    is_development = settings.APP_ENV.strip().lower() == "development"
    if not expected_secret:
        if not is_development:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="RAG_SYNC_SECRET belum dikonfigurasi pada environment non-development.",
            )
    else:
        provided = (x_internal_secret or "").strip()
        if not provided or not secrets.compare_digest(provided, expected_secret):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Token sinkronisasi RAG (X-Internal-Secret) tidak valid.",
            )

    if (
        payload.catalog is None
        and payload.documents is None
        and payload.delete_document_ids is None
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Minimal salah satu dari 'catalog', 'documents', atau 'delete_document_ids' harus disertakan.",
        )

    catalog_dict = payload.catalog.model_dump() if payload.catalog is not None else None
    documents_list = (
        [doc.model_dump() for doc in payload.documents]
        if payload.documents is not None
        else None
    )

    try:
        result = rag_service.sync_knowledge_base(
            catalog=catalog_dict,
            documents=documents_list,
            source=payload.source,
            mode=payload.mode,
            delete_document_ids=payload.delete_document_ids,
        )
    except ValueError as err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(err),
        ) from err
    return RAGSyncResponse(**result)
