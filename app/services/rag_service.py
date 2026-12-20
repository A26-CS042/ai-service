from collections import OrderedDict
from datetime import datetime, timezone
import hashlib
import json
import os
import threading
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Set, Tuple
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
VOYAGE_MAX_BATCH_SIZE = 128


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
        self._sync_lock = threading.Lock()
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
    def _is_tariff_doc(doc: Dict) -> bool:
        return doc.get("category") == "tarif" or str(doc.get("id", "")).startswith("kb_tarif_")

    @staticmethod
    def _build_tariff_documents_from_catalog(
        catalog_groups: List[Dict],
        footnote: str,
    ) -> List[Dict]:
        """Menghasilkan dokumen KB tarif secara deterministik dari snapshot catalog terstruktur."""
        group_keywords_map = {
            "kiloan": [
                "kiloan",
                "cuci komplit",
                "cuci kering",
                "cuci lipat",
                "cuci saja",
                "cuci aja",
                "tanpa setrika",
                "per kilo",
                "per kg",
            ],
            "setrika": ["setrika", "gosok", "setrika saja", "khusus setrika"],
            "tambahan": ["tambahan", "treatment", "noda", "noda membandel", "dry clean"],
            "satuan": [
                "satuan",
                "bed cover",
                "bedcover",
                "sprei",
                "seprei",
                "rample",
                "sarung bantal",
                "selimut",
                "kemeja",
                "koko",
                "celana",
                "jas",
                "blazer",
                "gaun",
                "gamis",
                "tas",
                "sepatu",
                "gorden",
                "dry clean",
                "stroller",
                "boneka",
                "helm",
                "karpet",
                "bisa cuci",
            ],
        }

        generated: List[Dict] = []
        for group in catalog_groups:
            group_id = str(group.get("group_id", "")).strip()
            group_label = str(group.get("group_label", group_id)).strip()
            items = group.get("items", [])
            if not group_id or not items:
                continue

            item_parts: List[str] = []
            catalog_ids: List[str] = []
            raw_keywords: List[str] = ["harga", "tarif", "biaya", group_id, group_label.lower()]
            raw_keywords.extend(group_keywords_map.get(group_id, []))

            for item in items:
                item_id = str(item.get("id", "")).strip()
                label = str(item.get("label", "")).strip()
                meta = str(item.get("meta") or "").strip()
                price = str(item.get("price", "")).strip()
                if meta:
                    item_parts.append(f"{label} ({meta}) {price}")
                else:
                    item_parts.append(f"{label} {price}")
                if item_id:
                    catalog_ids.append(item_id)
                    raw_keywords.append(item_id.replace("_", " ").lower())
                if label:
                    raw_keywords.append(label.lower())

            content = f"Daftar tarif resmi {group_label} JB Laundry: {'; '.join(item_parts)}. {footnote}".strip()
            if group_id == "satuan":
                content += (
                    " Barang khusus di luar daftar katalog standar (seperti stroller bayi, helm, "
                    "boneka jumbo, atau karpet tebal) belum tercantum dalam daftar tarif standar dan "
                    "harus dikonfirmasi langsung ke admin atau pemilik JB Laundry."
                )

            keywords = list(dict.fromkeys(k for k in raw_keywords if k))
            generated.append(
                {
                    "id": f"kb_tarif_{group_id}",
                    "category": "tarif",
                    "title": f"Daftar Tarif {group_label}",
                    "content": content,
                    "keywords": keywords,
                    "catalog_ids": catalog_ids,
                }
            )

        return generated

    @staticmethod
    def _build_catalog_lookup(catalog_groups: List[Dict]) -> Dict[str, Dict]:
        lookup: Dict[str, Dict] = {}
        for group in catalog_groups:
            group_id = group.get("group_id", "")
            for item in group.get("items", []):
                lookup[item["id"]] = {**item, "group_id": group_id}
        return lookup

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
        with self._lock:
            if self._owned_http_client is None:
                self._owned_http_client = httpx.Client(
                    timeout=self.timeout_seconds,
                    limits=httpx.Limits(max_keepalive_connections=5, max_connections=10),
                )
            return self._owned_http_client

    def close(self) -> None:
        with self._lock:
            client = self._owned_http_client
            self._owned_http_client = None
        if client is not None:
            client.close()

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
        client = self._get_http_client()
        all_vectors: List[List[float]] = []

        for start in range(0, len(texts), VOYAGE_MAX_BATCH_SIZE):
            batch = texts[start : start + VOYAGE_MAX_BATCH_SIZE]
            payload = {
                "input": batch,
                "model": model,
                "input_type": input_type,
            }
            response = client.post(
                VOYAGE_EMBEDDINGS_URL,
                headers=headers,
                json=payload,
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            body = response.json()
            data_items = sorted(body.get("data", []), key=lambda item: item.get("index", 0))
            if len(data_items) != len(batch):
                raise ValueError(
                    f"Jumlah vektor Voyage AI ({len(data_items)}) tidak cocok dengan input ({len(batch)})."
                )
            all_vectors.extend(item["embedding"] for item in data_items)

        vectors = np.asarray(all_vectors, dtype=np.float32)
        return self._l2_normalize_rows(vectors)

    def _build_lexical_index(
        self,
        docs: List[Dict],
    ) -> Tuple[Optional[FeatureUnion], Optional[np.ndarray], object]:
        if not docs:
            return None, None, None

        corpus = [self._build_doc_text(doc) for doc in docs]
        vectorizer = FeatureUnion(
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
        raw_matrix = vectorizer.fit_transform(corpus)
        norm_matrix = normalize(raw_matrix, norm="l2", axis=1)
        doc_matrix = norm_matrix.toarray().astype(np.float32)

        lexical_index = None
        if _HAS_FAISS and doc_matrix.shape[0] > 0:
            dim = doc_matrix.shape[1]
            lexical_index = faiss.IndexFlatIP(dim)
            lexical_index.add(doc_matrix)

        return vectorizer, doc_matrix, lexical_index

    def _build_semantic_index(
        self,
        docs: List[Dict],
    ) -> Tuple[Optional[np.ndarray], object, str, int, int, List[str], Dict[str, np.ndarray]]:
        if not docs or not self._voyage_enabled():
            return None, None, "local_tfidf", 0, 0, [], {}

        cache_keys: List[str] = []
        sem_texts: List[str] = []
        for doc in docs:
            sem_text = self._build_semantic_doc_text(doc)
            digest = hashlib.sha256(sem_text.encode("utf-8")).hexdigest()
            cache_keys.append(f"{self.doc_model}:{digest}")
            sem_texts.append(sem_text)

        with self._lock:
            cached_snapshot: Dict[str, np.ndarray] = {
                key: self._doc_embedding_cache[key]
                for key in cache_keys
                if key in self._doc_embedding_cache
            }

        missing_by_key: "OrderedDict[str, str]" = OrderedDict()
        cache_hits = 0
        for key, text in zip(cache_keys, sem_texts):
            if key in cached_snapshot:
                cache_hits += 1
            elif key not in missing_by_key:
                missing_by_key[key] = text

        new_vecs_by_key: Dict[str, np.ndarray] = {}
        api_embedded = 0
        if missing_by_key:
            missing_keys = list(missing_by_key.keys())
            missing_texts = list(missing_by_key.values())
            try:
                # Panggilan jaringan Voyage AI dilakukan di luar self._lock
                new_vecs = self._embed_voyage(
                    missing_texts,
                    model=self.doc_model,
                    input_type="document",
                )
                for key, vec in zip(missing_keys, new_vecs):
                    new_vecs_by_key[key] = vec
                api_embedded = len(missing_texts)
            except Exception as err:
                print(
                    f"[RAGService Warning] Embedding dokumen Voyage AI gagal ({err}). "
                    "Beralih ke backend local_tfidf."
                )
                return None, None, "local_tfidf", 0, 0, cache_keys, {}

        merged_cache: Dict[str, np.ndarray] = {}
        ordered_vecs: List[np.ndarray] = []
        for key in cache_keys:
            vec = cached_snapshot.get(key)
            if vec is None:
                vec = new_vecs_by_key[key]
            merged_cache[key] = vec
            ordered_vecs.append(vec)

        semantic_matrix = self._l2_normalize_rows(np.vstack(ordered_vecs))
        semantic_index = None
        if _HAS_FAISS and semantic_matrix.shape[0] > 0:
            dim = semantic_matrix.shape[1]
            semantic_index = faiss.IndexFlatIP(dim)
            semantic_index.add(semantic_matrix)

        return (
            semantic_matrix,
            semantic_index,
            "hybrid_voyage",
            cache_hits,
            api_embedded,
            cache_keys,
            merged_cache,
        )

    def sync_knowledge_base(
        self,
        catalog: Optional[Dict] = None,
        documents: Optional[List[Dict]] = None,
        source: str = "express_sync",
        mode: Literal["replace", "upsert"] = "replace",
        delete_document_ids: Optional[List[str]] = None,
    ) -> Dict:
        """Memperbarui katalog harga dan/atau dokumen KB secara atomik dan membangun ulang indeks FAISS."""
        with self._sync_lock:
            with self._lock:
                current_footnote = self.footnote
                current_groups = [dict(g) for g in self.catalog_groups]
                current_lookup = dict(self.catalog_by_id)
                current_docs = [dict(d) for d in self.documents]

            if catalog is not None:
                next_footnote = catalog.get("footnote", current_footnote)
                next_groups = list(catalog.get("groups", []))
                next_lookup = self._build_catalog_lookup(next_groups)
            else:
                next_footnote = current_footnote
                next_groups = current_groups
                next_lookup = current_lookup

            docs_changed = (
                documents is not None
                or catalog is not None
                or bool(delete_document_ids)
            )

            if documents is not None:
                incoming_docs = [dict(d) for d in documents]
                if mode == "replace":
                    candidate_docs = incoming_docs
                else:
                    candidate_docs = list(current_docs)
                    if catalog is not None and not any(
                        self._is_tariff_doc(d) for d in incoming_docs
                    ):
                        non_tariff = [d for d in candidate_docs if not self._is_tariff_doc(d)]
                        tariff_docs = self._build_tariff_documents_from_catalog(
                            next_groups, next_footnote
                        )
                        candidate_docs = tariff_docs + non_tariff

                    index_by_id = {d["id"]: idx for idx, d in enumerate(candidate_docs)}
                    for doc in incoming_docs:
                        doc_id = doc["id"]
                        if doc_id in index_by_id:
                            candidate_docs[index_by_id[doc_id]] = doc
                        else:
                            index_by_id[doc_id] = len(candidate_docs)
                            candidate_docs.append(doc)
            elif catalog is not None:
                non_tariff = [d for d in current_docs if not self._is_tariff_doc(d)]
                tariff_docs = self._build_tariff_documents_from_catalog(
                    next_groups, next_footnote
                )
                candidate_docs = tariff_docs + non_tariff
            else:
                candidate_docs = list(current_docs)

            if delete_document_ids:
                delete_set: Set[str] = set(delete_document_ids)
                candidate_docs = [d for d in candidate_docs if d["id"] not in delete_set]

            if not candidate_docs:
                raise ValueError("Sinkronisasi tidak boleh menyisakan 0 dokumen KB.")

            cache_hits = 0
            api_embedded = 0
            if docs_changed:
                new_vectorizer, new_doc_matrix, new_lexical_index = self._build_lexical_index(
                    candidate_docs
                )
                (
                    new_semantic_matrix,
                    new_semantic_index,
                    new_backend,
                    cache_hits,
                    api_embedded,
                    active_cache_keys,
                    new_cache_entries,
                ) = self._build_semantic_index(candidate_docs)

            synced_at = datetime.now(timezone.utc).isoformat()

            with self._lock:
                self.footnote = next_footnote
                self.catalog_groups = next_groups
                self.catalog_by_id = next_lookup
                self.kb_source = source
                self.last_synced_at = synced_at

                if docs_changed:
                    self.documents = candidate_docs
                    self.vectorizer = new_vectorizer
                    self.doc_matrix = new_doc_matrix
                    self.lexical_index = new_lexical_index
                    self.semantic_matrix = new_semantic_matrix
                    self.semantic_index = new_semantic_index
                    self.embedding_backend = new_backend
                    self.last_cache_hits = cache_hits
                    self.last_api_embedded = api_embedded
                    self._query_embedding_cache.clear()
                    if new_cache_entries:
                        self._doc_embedding_cache = new_cache_entries
                    elif active_cache_keys:
                        active_key_set = set(active_cache_keys)
                        self._doc_embedding_cache = {
                            k: v
                            for k, v in self._doc_embedding_cache.items()
                            if k in active_key_set
                        }
                    else:
                        self._doc_embedding_cache.clear()
                else:
                    self.last_cache_hits = 0
                    self.last_api_embedded = 0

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

    @staticmethod
    def _compute_lexical_scores_from_snapshot(
        query: str,
        docs: List[Dict],
        vectorizer: Optional[FeatureUnion],
        doc_matrix: Optional[np.ndarray],
        lexical_index,
    ) -> np.ndarray:
        n_docs = len(docs)
        if n_docs == 0 or vectorizer is None or doc_matrix is None:
            return np.zeros(n_docs, dtype=np.float32)

        normalized_query = preprocessor.preprocess(query)
        if not normalized_query:
            return np.zeros(n_docs, dtype=np.float32)

        q_raw = vectorizer.transform([normalized_query])
        q_vec = normalize(q_raw, norm="l2", axis=1).toarray().astype(np.float32)

        if lexical_index is not None:
            scores_arr, indices_arr = lexical_index.search(q_vec, n_docs)
            lex_scores = np.zeros(n_docs, dtype=np.float32)
            for idx, score in zip(indices_arr[0].tolist(), scores_arr[0].tolist()):
                if 0 <= idx < n_docs:
                    lex_scores[idx] = float(score)
            return lex_scores

        return np.dot(doc_matrix, q_vec[0]).astype(np.float32)

    @staticmethod
    def _compute_semantic_scores_from_snapshot(
        q_vec: np.ndarray,
        docs: List[Dict],
        semantic_matrix: Optional[np.ndarray],
        semantic_index,
    ) -> Optional[np.ndarray]:
        n_docs = len(docs)
        if n_docs == 0 or semantic_matrix is None:
            return None

        if semantic_index is not None:
            scores_arr, indices_arr = semantic_index.search(q_vec, n_docs)
            sem_scores = np.zeros(n_docs, dtype=np.float32)
            for idx, score in zip(indices_arr[0].tolist(), scores_arr[0].tolist()):
                if 0 <= idx < n_docs:
                    sem_scores[idx] = float(score)
            return sem_scores

        return np.dot(semantic_matrix, q_vec[0]).astype(np.float32)

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        min_score: Optional[float] = None,
    ) -> List[RetrievedChunk]:
        if not query or not query.strip():
            return []

        clean_query = query.strip()

        with self._lock:
            docs = list(self.documents)
            if not docs:
                return []

            vectorizer = self.vectorizer
            doc_matrix = self.doc_matrix
            lexical_index = self.lexical_index
            semantic_matrix = self.semantic_matrix
            semantic_index = self.semantic_index
            semantic_weight = self.semantic_weight
            query_model = self.query_model
            voyage_active = self._voyage_enabled() and semantic_matrix is not None

            cache_key = f"{query_model}:{clean_query.lower()}"
            q_vec: Optional[np.ndarray] = None
            if voyage_active:
                q_vec = self._query_embedding_cache.get(cache_key)
                if q_vec is not None:
                    self._query_embedding_cache.move_to_end(cache_key)
                    self.query_cache_hits += 1

        if voyage_active and q_vec is None:
            try:
                # Panggilan jaringan Voyage AI dilakukan di luar self._lock
                q_vec = self._embed_voyage(
                    [clean_query],
                    model=query_model,
                    input_type="query",
                )
                with self._lock:
                    self._query_embedding_cache[cache_key] = q_vec
                    self._query_embedding_cache.move_to_end(cache_key)
                    if len(self._query_embedding_cache) > self._query_cache_max_size:
                        self._query_embedding_cache.popitem(last=False)
            except Exception as err:
                print(
                    f"[RAGService Warning] Embedding query Voyage AI gagal ({err}). "
                    "Menggunakan skor leksikal TF-IDF."
                )
                q_vec = None

        lex_scores = self._compute_lexical_scores_from_snapshot(
            query=clean_query,
            docs=docs,
            vectorizer=vectorizer,
            doc_matrix=doc_matrix,
            lexical_index=lexical_index,
        )
        sem_scores = (
            self._compute_semantic_scores_from_snapshot(
                q_vec=q_vec,
                docs=docs,
                semantic_matrix=semantic_matrix,
                semantic_index=semantic_index,
            )
            if q_vec is not None
            else None
        )

        if sem_scores is not None:
            w = semantic_weight
            final_scores = (
                w * np.maximum(sem_scores, 0.0)
                + (1.0 - w) * np.maximum(lex_scores, 0.0)
            )
            effective_min_score = 0.15 if min_score is None else min_score
        else:
            final_scores = lex_scores
            effective_min_score = 0.08 if min_score is None else min_score

        k = min(max(top_k, 1), len(docs))
        top_indices = np.argsort(final_scores)[::-1][:k]

        results: List[RetrievedChunk] = []
        for idx in top_indices.tolist():
            score = float(final_scores[idx])
            if score < effective_min_score:
                continue
            doc = docs[idx]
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
