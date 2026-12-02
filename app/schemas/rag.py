from typing import List, Optional
from pydantic import BaseModel, Field


class CatalogItemInput(BaseModel):
    id: str = Field(..., min_length=1)
    label: str = Field(..., min_length=1)
    meta: Optional[str] = None
    price: str = Field(..., min_length=1)
    price_numeric: Optional[int] = None


class CatalogGroupInput(BaseModel):
    group_id: str = Field(..., min_length=1)
    group_label: str = Field(..., min_length=1)
    items: List[CatalogItemInput] = Field(default_factory=list)


class CatalogInput(BaseModel):
    footnote: str = "Harga final setelah ditimbang di outlet."
    groups: List[CatalogGroupInput] = Field(default_factory=list)


class KnowledgeDocumentInput(BaseModel):
    id: str = Field(..., min_length=1)
    category: str = "umum"
    title: str = Field(..., min_length=1)
    content: str = Field(..., min_length=1)
    keywords: List[str] = Field(default_factory=list)
    catalog_ids: List[str] = Field(default_factory=list)


class RAGSyncRequest(BaseModel):
    catalog: Optional[CatalogInput] = None
    documents: Optional[List[KnowledgeDocumentInput]] = None
    source: str = "express_sync"


class RAGSyncResponse(BaseModel):
    status: str = "success"
    source: str
    embedding_backend: str
    doc_model: str
    query_model: str
    indexed_documents: int
    catalog_items: int
    cache_hits: int
    api_embedded: int
    synced_at: str


class RAGStatusResponse(BaseModel):
    status: str = "healthy"
    source: str
    embedding_backend: str
    doc_model: str
    query_model: str
    indexed_documents: int
    catalog_items: int
    faiss_enabled: bool
    last_synced_at: str
