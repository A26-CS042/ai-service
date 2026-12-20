from typing import Annotated, List, Literal, Optional
from pydantic import BaseModel, BeforeValidator, Field, model_validator


def _strip_str(value: object) -> object:
    return value.strip() if isinstance(value, str) else value


NonBlankId = Annotated[str, BeforeValidator(_strip_str), Field(min_length=1, max_length=64)]
NonBlankLabel = Annotated[str, BeforeValidator(_strip_str), Field(min_length=1, max_length=120)]
NonBlankShort = Annotated[str, BeforeValidator(_strip_str), Field(min_length=1, max_length=64)]


class CatalogItemInput(BaseModel):
    id: NonBlankId
    label: NonBlankLabel
    meta: Optional[str] = Field(default=None, max_length=120)
    price: NonBlankShort
    price_numeric: Optional[int] = Field(default=None, ge=0)


class CatalogGroupInput(BaseModel):
    group_id: NonBlankId
    group_label: NonBlankLabel
    items: List[CatalogItemInput] = Field(..., min_length=1, max_length=50)


class CatalogInput(BaseModel):
    footnote: Annotated[
        str,
        BeforeValidator(_strip_str),
        Field(min_length=1, max_length=300),
    ] = "Harga final setelah ditimbang di outlet."
    groups: List[CatalogGroupInput] = Field(..., min_length=1, max_length=20)

    @model_validator(mode="after")
    def validate_unique_ids(self) -> "CatalogInput":
        seen_groups = set()
        seen_items = set()
        for group in self.groups:
            if group.group_id in seen_groups:
                raise ValueError(f"Duplikasi group_id pada catalog: '{group.group_id}'.")
            seen_groups.add(group.group_id)
            for item in group.items:
                if item.id in seen_items:
                    raise ValueError(f"Duplikasi item id pada catalog: '{item.id}'.")
                seen_items.add(item.id)
        return self


class KnowledgeDocumentInput(BaseModel):
    id: NonBlankId
    category: NonBlankShort = "umum"
    title: Annotated[str, BeforeValidator(_strip_str), Field(min_length=1, max_length=200)]
    content: Annotated[str, BeforeValidator(_strip_str), Field(min_length=1, max_length=4000)]
    keywords: List[Annotated[str, BeforeValidator(_strip_str), Field(min_length=1, max_length=64)]] = Field(
        default_factory=list,
        max_length=30,
    )
    catalog_ids: List[NonBlankId] = Field(default_factory=list, max_length=50)


class RAGSyncRequest(BaseModel):
    catalog: Optional[CatalogInput] = None
    documents: Optional[List[KnowledgeDocumentInput]] = Field(
        default=None,
        min_length=1,
        max_length=100,
    )
    mode: Literal["replace", "upsert"] = "replace"
    delete_document_ids: Optional[List[NonBlankId]] = Field(
        default=None,
        min_length=1,
        max_length=100,
    )
    source: NonBlankShort = "express_sync"

    @model_validator(mode="after")
    def validate_unique_document_ids(self) -> "RAGSyncRequest":
        if self.documents is not None:
            seen_docs = set()
            for doc in self.documents:
                if doc.id in seen_docs:
                    raise ValueError(f"Duplikasi document id pada documents[]: '{doc.id}'.")
                seen_docs.add(doc.id)
        if self.delete_document_ids is not None:
            if len(set(self.delete_document_ids)) != len(self.delete_document_ids):
                raise ValueError("Duplikasi id pada delete_document_ids[].")
        return self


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
