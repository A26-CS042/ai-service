from collections import OrderedDict
from datetime import datetime, timezone
import hashlib
import json
import os
import threading
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import httpx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import normalize
from app.core.config import settings
from app.schemas.chatbot import (
    PriceTableBlock,
    PriceTableGroup,
    PriceTableItem,
)
from app.services.preprocessor import preprocessor

try:
    import faiss  # type: ignore

    _HAS_FAISS = True
except ImportError:
    faiss = None
    _HAS_FAISS = False

VOYAGE_EMBEDDINGS_URL = "https://api.voyageai.com/v1/embeddings"


@dataclass(frozen=True)
class RetrievedChunk:
    doc_id: str
    category: str
    title: str
    content: str
    score: float
    catalog_ids: List[str]


class RAGService:
    """
    Layanan Retrieval-Augmented Generation hybrid berbasis FAISS (IndexFlatIP):
      1. Semantic Embedding via Voyage AI REST API (voyage-4-lite / voyage-4 family)
      2. Lexical TF-IDF (word + char n-gram) sebagai penguat kecocokan eksak & fallback offline
      3. Sinkronisasi dinamis katalog harga & knowledge base dari Express/PostgreSQL
    """

    def __init__(
        self,
        kb_path: str = "app/data/knowledge_base.json",
        embedding_provider: Optional[str] = None,
        voyage_api_key: Optional[str] = None,
        doc_model: Optional[str] = None,
        query_model: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
        semantic_weight: Optional[float] = None,
        http_client: Optional[httpx.Client] = None,
    ):
        self.kb_path = kb_path
        self.embedding_provider = (
            settings.EMBEDDING_PROVIDER if embedding_provider is None else embedding_provider
        ).strip().lower()
        self.voyage_api_key = (
            settings.resolved_voyage_api_key if voyage_api_key is None else voyage_api_key
        ).strip()
        self.doc_model = settings.EMBEDDING_DOC_MODEL if doc_model is None else doc_model
        self.query_model = settings.EMBEDDING_QUERY_MODEL if query_model is None else query_model
        self.timeout_seconds = (
            settings.EMBEDDING_TIMEOUT_SECONDS if timeout_seconds is None else float(timeout_seconds)
        )
        raw_weight = (
            settings.RAG_HYBRID_SEMANTIC_WEIGHT if semantic_weight is None else float(semantic_weight)
        )
        self.semantic_weight = min(1.0, max(0.0, raw_weight))
        self.http_client = http_client

        self._lock = threading.RLock()
        self.footnote: str = "Harga final setelah ditimbang di outlet."
        self.catalog_groups: List[Dict] = []
        self.catalog_by_id: Dict[str, Dict] = {}
        self.documents: List[Dict] = []

        self.vectorizer: Optional[FeatureUnion] = None
        self.doc_matrix: Optional[np.ndarray] = None
        self.lexical_index = None

        self.semantic_matrix: Optional[np.ndarray] = None
        self.semantic_index = None
        self._doc_embedding_cache: Dict[str, np.ndarray] = {}
        self._query_embedding_cache: "OrderedDict[str, np.ndarray]" = OrderedDict()
        self._query_cache_max_size: int = 128
        self._owned_http_client: Optional[httpx.Client] = None

        self.embedding_backend: str = "local_tfidf"
        self.kb_source: str = "local_json"
        self.last_synced_at: str = datetime.now(timezone.utc).isoformat()
        self.last_cache_hits: int = 0
        self.last_api_embedded: int = 0
        self.query_cache_hits: int = 0

        self._load_initial_kb()

    def _load_initial_kb(self) -> None:
        if not os.path.exists(self.kb_path):
            raise FileNotFoundError(f"Knowledge base tidak ditemukan: {self.kb_path}")

        with open(self.kb_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.sync_knowledge_base(
            catalog=data.get("catalog", {}),
            documents=data.get("documents", []),
            source="local_json",
        )

    @staticmethod
    def _build_doc_text(doc: Dict) -> str:
        keywords = " ".join(doc.get("keywords", []))
        raw = f"{doc.get('title', '')} {keywords} {doc.get('content', '')}"
        return preprocessor.preprocess(raw)

    @staticmethod
    def _build_semantic_doc_text(doc: Dict) -> str:
        keywords = ", ".join(doc.get("keywords", []))
        title = doc.get("title", "").strip()
        content = doc.get("content", "").strip()
        if keywords:
            return f"{title}. {content} Kata kunci: {keywords}".strip()
        return f"{title}. {content}".strip()

    @staticmethod
    def _l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
        arr = np.asarray(matrix, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return np.divide(arr, norms, out=np.zeros_like(arr), where=norms > 0)

    def _voyage_enabled(self) -> bool:
        return self.embedding_provider == "voyage" and bool(self.voyage_api_key)

    def _get_http_client(self) -> httpx.Client:
        if self.http_client is not None:
            return self.http_client
        if self._owned_http_client is None:
            self._owned_http_client = httpx.Client(
                timeout=self.timeout_seconds,
                limits=httpx.Limits(max_keepalive_connections=5, max_connections=10),
            )
        return self._owned_http_client

    def close(self) -> None:
        if self._owned_http_client is not None:
            self._owned_http_client.close()
            self._owned_http_client = None

    def _embed_voyage(
        self,
        texts: List[str],
        model: str,
        input_type: str,
    ) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        headers = {
            "Authorization": f"Bearer {self.voyage_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "input": texts,
            "model": model,
            "input_type": input_type,
        }

        client = self._get_http_client()
        response = client.post(
            VOYAGE_EMBEDDINGS_URL,
            headers=headers,
            json=payload,
            timeout=self.timeout_seconds,
        )

        response.raise_for_status()
        body = response.json()
        data_items = sorted(body.get("data", []), key=lambda item: item.get("index", 0))
        if len(data_items) != len(texts):
            raise ValueError(
                f"Jumlah vektor Voyage AI ({len(data_items)}) tidak cocok dengan input ({len(texts)})."
            )

        vectors = np.asarray([item["embedding"] for item in data_items], dtype=np.float32)
        return self._l2_normalize_rows(vectors)

    def _rebuild_lexical_index(self) -> None:
        if not self.documents:
            self.vectorizer = None
            self.doc_matrix = None
            self.lexical_index = None
            return

        corpus = [self._build_doc_text(doc) for doc in self.documents]
        self.vectorizer = FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        sublinear_tf=True,
                        min_df=1,
                    ),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        sublinear_tf=True,
                        min_df=1,
                    ),
                ),
            ]
        )
        raw_matrix = self.vectorizer.fit_transform(corpus)
        norm_matrix = normalize(raw_matrix, norm="l2", axis=1)
        self.doc_matrix = norm_matrix.toarray().astype(np.float32)

        if _HAS_FAISS and self.doc_matrix.shape[0] > 0:
            dim = self.doc_matrix.shape[1]
            self.lexical_index = faiss.IndexFlatIP(dim)
            self.lexical_index.add(self.doc_matrix)
        else:
            self.lexical_index = None

    def _rebuild_semantic_index(self) -> Tuple[int, int]:
        if not self.documents or not self._voyage_enabled():
            self.semantic_matrix = None
            self.semantic_index = None
            self.embedding_backend = "local_tfidf"
            return 0, 0

        cache_keys: List[str] = []
        missing_indices: List[int] = []
        missing_texts: List[str] = []
        cache_hits = 0

        for idx, doc in enumerate(self.documents):
            sem_text = self._build_semantic_doc_text(doc)
            digest = hashlib.sha256(sem_text.encode("utf-8")).hexdigest()
            key = f"{self.doc_model}:{digest}"
            cache_keys.append(key)
            if key in self._doc_embedding_cache:
                cache_hits += 1
            else:
                missing_indices.append(idx)
                missing_texts.append(sem_text)

        api_embedded = 0
        if missing_texts:
            try:
                new_vecs = self._embed_voyage(
                    missing_texts,
                    model=self.doc_model,
                    input_type="document",
                )
                for pos, vec in zip(missing_indices, new_vecs):
                    self._doc_embedding_cache[cache_keys[pos]] = vec
                api_embedded = len(missing_texts)
            except Exception as err:
                print(
                    f"[RAGService Warning] Embedding dokumen Voyage AI gagal ({err}). "
                    "Beralih ke backend local_tfidf."
                )
                self.semantic_matrix = None
                self.semantic_index = None
                self.embedding_backend = "local_tfidf"
                return 0, 0

        ordered_vecs = [self._doc_embedding_cache[k] for k in cache_keys]
        self.semantic_matrix = self._l2_normalize_rows(np.vstack(ordered_vecs))

        if _HAS_FAISS and self.semantic_matrix.shape[0] > 0:
            dim = self.semantic_matrix.shape[1]
            self.semantic_index = faiss.IndexFlatIP(dim)
            self.semantic_index.add(self.semantic_matrix)
        else:
            self.semantic_index = None

        self.embedding_backend = "hybrid_voyage"
        return cache_hits, api_embedded

    def sync_knowledge_base(
        self,
        catalog: Optional[Dict] = None,
        documents: Optional[List[Dict]] = None,
        source: str = "express_sync",
    ) -> Dict:
        """Memperbarui katalog harga dan/atau dokumen KB secara dinamis dan membangun ulang indeks FAISS."""
        with self._lock:
            if catalog is not None:
                self.footnote = catalog.get("footnote", self.footnote)
                self.catalog_groups = list(catalog.get("groups", []))
                self.catalog_by_id = {}
                for group in self.catalog_groups:
                    group_id = group.get("group_id", "")
                    for item in group.get("items", []):
                        self.catalog_by_id[item["id"]] = {**item, "group_id": group_id}

            cache_hits = self.last_cache_hits
            api_embedded = self.last_api_embedded
            if documents is not None:
                self.documents = list(documents)
                self._rebuild_lexical_index()
                cache_hits, api_embedded = self._rebuild_semantic_index()
                self.last_cache_hits = cache_hits
                self.last_api_embedded = api_embedded

            self.kb_source = source
            self.last_synced_at = datetime.now(timezone.utc).isoformat()

            return {
                "status": "success",
                "source": self.kb_source,
                "embedding_backend": self.embedding_backend,
                "doc_model": self.doc_model,
                "query_model": self.query_model,
                "indexed_documents": len(self.documents),
                "catalog_items": len(self.catalog_by_id),
                "cache_hits": cache_hits,
                "api_embedded": api_embedded,
                "synced_at": self.last_synced_at,
            }

    def get_status(self) -> Dict:
        with self._lock:
            return {
                "status": "healthy",
                "source": self.kb_source,
                "embedding_backend": self.embedding_backend,
                "doc_model": self.doc_model,
                "query_model": self.query_model,
                "indexed_documents": len(self.documents),
                "catalog_items": len(self.catalog_by_id),
                "faiss_enabled": _HAS_FAISS,
                "last_synced_at": self.last_synced_at,
            }

    def _compute_lexical_scores(self, query: str) -> np.ndarray:
        n_docs = len(self.documents)
        if n_docs == 0 or self.vectorizer is None or self.doc_matrix is None:
            return np.zeros(n_docs, dtype=np.float32)

        normalized_query = preprocessor.preprocess(query)
        if not normalized_query:
            return np.zeros(n_docs, dtype=np.float32)

        q_raw = self.vectorizer.transform([normalized_query])
        q_vec = normalize(q_raw, norm="l2", axis=1).toarray().astype(np.float32)

        if self.lexical_index is not None:
            scores_arr, indices_arr = self.lexical_index.search(q_vec, n_docs)
            lex_scores = np.zeros(n_docs, dtype=np.float32)
            for idx, score in zip(indices_arr[0].tolist(), scores_arr[0].tolist()):
                if 0 <= idx < n_docs:
                    lex_scores[idx] = float(score)
            return lex_scores

        return np.dot(self.doc_matrix, q_vec[0]).astype(np.float32)

    def _compute_semantic_scores(self, query: str) -> Optional[np.ndarray]:
        n_docs = len(self.documents)
        if n_docs == 0 or self.semantic_matrix is None or not self._voyage_enabled():
            return None

        clean_query = query.strip()
        cache_key = f"{self.query_model}:{clean_query.lower()}"

        try:
            q_vec = self._query_embedding_cache.get(cache_key)
            if q_vec is not None:
                self._query_embedding_cache.move_to_end(cache_key)
                self.query_cache_hits += 1
            else:
                q_vec = self._embed_voyage(
                    [clean_query],
                    model=self.query_model,
                    input_type="query",
                )
                self._query_embedding_cache[cache_key] = q_vec
                if len(self._query_embedding_cache) > self._query_cache_max_size:
                    self._query_embedding_cache.popitem(last=False)

            if self.semantic_index is not None:
                scores_arr, indices_arr = self.semantic_index.search(q_vec, n_docs)
                sem_scores = np.zeros(n_docs, dtype=np.float32)
                for idx, score in zip(indices_arr[0].tolist(), scores_arr[0].tolist()):
                    if 0 <= idx < n_docs:
                        sem_scores[idx] = float(score)
                return sem_scores
            return np.dot(self.semantic_matrix, q_vec[0]).astype(np.float32)
        except Exception as err:
            print(
                f"[RAGService Warning] Embedding query Voyage AI gagal ({err}). "
                "Menggunakan skor leksikal TF-IDF."
            )
            return None

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        min_score: Optional[float] = None,
    ) -> List[RetrievedChunk]:
        with self._lock:
            if not self.documents or not query or not query.strip():
                return []

            lex_scores = self._compute_lexical_scores(query)
            sem_scores = self._compute_semantic_scores(query)

            if sem_scores is not None:
                w = self.semantic_weight
                final_scores = (
                    w * np.maximum(sem_scores, 0.0)
                    + (1.0 - w) * np.maximum(lex_scores, 0.0)
                )
                effective_min_score = 0.15 if min_score is None else min_score
            else:
                final_scores = lex_scores
                effective_min_score = 0.08 if min_score is None else min_score

            k = min(max(top_k, 1), len(self.documents))
            top_indices = np.argsort(final_scores)[::-1][:k]

            results: List[RetrievedChunk] = []
            for idx in top_indices.tolist():
                score = float(final_scores[idx])
                if score < effective_min_score:
                    continue
                doc = self.documents[idx]
                results.append(
                    RetrievedChunk(
                        doc_id=doc["id"],
                        category=doc.get("category", "umum"),
                        title=doc.get("title", ""),
                        content=doc.get("content", ""),
                        score=round(score, 4),
                        catalog_ids=list(doc.get("catalog_ids", [])),
                    )
                )
            return results

    def list_catalog_summary(self) -> str:
        with self._lock:
            lines: List[str] = []
            for group in self.catalog_groups:
                group_label = group.get("group_label", group.get("group_id", ""))
                lines.append(f"[{group_label}]")
                for item in group.get("items", []):
                    lines.append(
                        f"- id={item['id']} | {item['label']} ({item.get('meta', '-')}) : {item['price']}"
                    )
            return "\n".join(lines)

    def build_price_table_block(
        self,
        service_ids: List[str],
        highlighted_ids: Optional[List[str]] = None,
    ) -> Optional[PriceTableBlock]:
        """
        Menyusun PriceTableBlock secara deterministik dari catalog resmi.
        ID tidak valid atau hasil injeksi prompt diabaikan sepenuhnya.
        """
        with self._lock:
            valid_ids = {sid for sid in service_ids if sid in self.catalog_by_id}
            if not valid_ids:
                return None

            highlighted_set = {hid for hid in (highlighted_ids or []) if hid in valid_ids}
            groups: List[PriceTableGroup] = []

            for group in self.catalog_groups:
                group_items: List[PriceTableItem] = []
                for item in group.get("items", []):
                    if item["id"] in valid_ids:
                        group_items.append(
                            PriceTableItem(
                                label=item["label"],
                                meta=item.get("meta"),
                                price=item["price"],
                                highlighted=item["id"] in highlighted_set,
                            )
                        )
                if group_items:
                    groups.append(PriceTableGroup(items=group_items))

            if not groups:
                return None

            return PriceTableBlock(groups=groups, footnote=self.footnote)


rag_service = RAGService()
