"""Unit & integration tests untuk Voyage AI Embedding, Hybrid FAISS RAG, dan Dynamic Sync API."""

import json
from typing import Any, Dict, List
from unittest.mock import MagicMock
from fastapi.testclient import TestClient
import httpx

from app.api.v1.endpoints import rag as rag_endpoint
from app.core.config import settings
from app.main import app
from app.services.rag_service import RAGService, VOYAGE_EMBEDDINGS_URL

client = TestClient(app)


def _make_fake_voyage_client(fail_mode: str = "none") -> MagicMock:
    """
    Membuat mock httpx.Client deterministik yang menghasilkan vektor 4D semantik:
      dim 0 = pembayaran / cashless / qris
      dim 1 = tarif / harga / promo
      dim 2 = operasional / jam buka
      dim 3 = lainnya
    """
    mock_client = MagicMock(spec=httpx.Client)
    recorded_calls: List[Dict[str, Any]] = []

    def _post(url: str, headers: Dict[str, str], json: Dict[str, Any], timeout: float = 5.0):
        recorded_calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        input_type = json["input_type"]

        if fail_mode == "always":
            raise httpx.ReadTimeout("Simulated Voyage timeout")
        if fail_mode == "query_only" and input_type == "query":
            resp_err = MagicMock()
            resp_err.raise_for_status.side_effect = httpx.HTTPStatusError(
                "500 Server Error", request=MagicMock(), response=MagicMock()
            )
            return resp_err

        data = []
        for idx, text in enumerate(json["input"]):
            lower = text.lower()
            if any(k in lower for k in ("qris", "bca", "cash", "pembayaran", "cashless", "e-wallet")):
                vec = [1.0, 0.05, 0.0, 0.0]
            elif any(k in lower for k in ("promo", "desember", "tarif", "harga", "bed cover", "setrika")):
                vec = [0.05, 1.0, 0.0, 0.0]
            elif any(k in lower for k in ("jam", "buka", "minggu", "alamat", "duren sawit")):
                vec = [0.0, 0.05, 1.0, 0.0]
            else:
                vec = [0.0, 0.0, 0.05, 1.0]
            data.append({"index": idx, "embedding": vec})

        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = {"data": data}
        return resp

    mock_client.post.side_effect = _post
    mock_client.recorded_calls = recorded_calls
    return mock_client


def test_voyage_rest_integration_and_asymmetric_models():
    mock_http = _make_fake_voyage_client()
    service = RAGService(
        kb_path="app/data/knowledge_base.json",
        embedding_provider="voyage",
        voyage_api_key="pa-test-voyage-key",
        doc_model="voyage-4",
        query_model="voyage-4-lite",
        http_client=mock_http,
    )

    assert service.embedding_backend == "hybrid_voyage"
    assert len(mock_http.recorded_calls) == 1
    doc_call = mock_http.recorded_calls[0]
    assert doc_call["url"] == VOYAGE_EMBEDDINGS_URL
    assert doc_call["headers"]["Authorization"] == "Bearer pa-test-voyage-key"
    assert doc_call["json"]["model"] == "voyage-4"
    assert doc_call["json"]["input_type"] == "document"
    assert len(doc_call["json"]["input"]) == 8

    # Query memakai query_model ("voyage-4-lite") dan input_type="query"
    results = service.retrieve("bisa cashless e-wallet?", top_k=3)
    assert len(mock_http.recorded_calls) == 2
    q_call = mock_http.recorded_calls[1]
    assert q_call["json"]["model"] == "voyage-4-lite"
    assert q_call["json"]["input_type"] == "query"
    assert q_call["json"]["input"] == ["bisa cashless e-wallet?"]

    # Zero lexical overlap tapi tetap menaruh kb_pembayaran di peringkat #1 lewat semantic score
    assert results[0].doc_id == "kb_pembayaran"


def test_voyage_graceful_fallback_on_startup_and_query_error():
    # 1. Gagal saat startup -> tetap inisialisasi bersih di local_tfidf
    failing_http = _make_fake_voyage_client(fail_mode="always")
    svc_startup_fail = RAGService(
        kb_path="app/data/knowledge_base.json",
        embedding_provider="voyage",
        voyage_api_key="pa-test-voyage-key",
        http_client=failing_http,
    )
    assert svc_startup_fail.embedding_backend == "local_tfidf"
    res = svc_startup_fail.retrieve("qris transfer bca", top_k=2)
    assert len(res) >= 1 and res[0].doc_id == "kb_pembayaran"

    # 2. Sukses saat startup, gagal saat query -> fallback ke skor TF-IDF tanpa crash
    query_fail_http = _make_fake_voyage_client(fail_mode="query_only")
    svc_query_fail = RAGService(
        kb_path="app/data/knowledge_base.json",
        embedding_provider="voyage",
        voyage_api_key="pa-test-voyage-key",
        http_client=query_fail_http,
    )
    assert svc_query_fail.embedding_backend == "hybrid_voyage"
    res_q = svc_query_fail.retrieve("buka hari minggu jam berapa", top_k=2)
    assert len(res_q) >= 1 and res_q[0].doc_id == "kb_operasional"


def test_sha256_embedding_cache_reuses_unchanged_documents():
    mock_http = _make_fake_voyage_client()
    service = RAGService(
        kb_path="app/data/knowledge_base.json",
        embedding_provider="voyage",
        voyage_api_key="pa-test-voyage-key",
        doc_model="voyage-4-lite",
        query_model="voyage-4-lite",
        http_client=mock_http,
    )
    assert len(mock_http.recorded_calls) == 1
    assert service.last_api_embedded == 8

    with open("app/data/knowledge_base.json", "r", encoding="utf-8") as f:
        kb_data = json.load(f)

    # Ubah hanya 1 dokumen; 7 dokumen lain tetap sama persis
    updated_docs = [dict(d) for d in kb_data["documents"]]
    updated_docs[0]["content"] += " (Update promo tahun baru)"

    sync_res = service.sync_knowledge_base(documents=updated_docs, source="express_sync")
    assert sync_res["cache_hits"] == 7
    assert sync_res["api_embedded"] == 1
    assert len(mock_http.recorded_calls) == 2
    assert len(mock_http.recorded_calls[1]["json"]["input"]) == 1


def test_rag_sync_and_status_endpoints(monkeypatch):
    mock_http = _make_fake_voyage_client()
    isolated_rag = RAGService(
        kb_path="app/data/knowledge_base.json",
        embedding_provider="voyage",
        voyage_api_key="pa-test-voyage-key",
        http_client=mock_http,
    )
    monkeypatch.setattr(rag_endpoint, "rag_service", isolated_rag)
    monkeypatch.setattr(settings, "RAG_SYNC_SECRET", "super-secret-sync-token")

    # 1. Status endpoint
    status_resp = client.get("/api/v1/rag/status")
    assert status_resp.status_code == 200
    assert status_resp.json()["embedding_backend"] == "hybrid_voyage"
    assert status_resp.json()["indexed_documents"] == 8

    # 2. Secret salah/kosong -> 401
    unauth_resp = client.post(
        "/api/v1/rag/sync",
        json={"documents": []},
        headers={"X-Internal-Secret": "wrong-secret"},
    )
    assert unauth_resp.status_code == 401

    # 3. Payload kosong -> 400
    empty_resp = client.post(
        "/api/v1/rag/sync",
        json={},
        headers={"X-Internal-Secret": "super-secret-sync-token"},
    )
    assert empty_resp.status_code == 400

    # 4. Sync dinamis: update harga bed_cover Rp45.000 -> Rp50.000 + tambah promo Desember
    with open("app/data/knowledge_base.json", "r", encoding="utf-8") as f:
        kb_data = json.load(f)

    new_catalog = json.loads(json.dumps(kb_data["catalog"]))
    for grp in new_catalog["groups"]:
        for item in grp["items"]:
            if item["id"] == "bed_cover":
                item["price"] = "Rp50.000/pcs"
                item["price_numeric"] = 50000

    new_docs = list(kb_data["documents"]) + [
        {
            "id": "kb_promo_desember",
            "category": "promo",
            "title": "Promo Akhir Tahun Desember",
            "content": "Diskon 10% untuk cuci bed cover selama bulan Desember.",
            "keywords": ["promo", "desember", "diskon", "bed cover"],
            "catalog_ids": ["bed_cover"],
        }
    ]

    sync_resp = client.post(
        "/api/v1/rag/sync",
        json={"catalog": new_catalog, "documents": new_docs, "source": "postgres_express"},
        headers={"X-Internal-Secret": "super-secret-sync-token"},
    )
    assert sync_resp.status_code == 200
    sync_data = sync_resp.json()
    assert sync_data["source"] == "postgres_express"
    assert sync_data["indexed_documents"] == 9
    assert sync_data["cache_hits"] == 8
    assert sync_data["api_embedded"] == 1

    # Verifikasi langsung di price_table, retrieve, dan /rag/status
    price_block = isolated_rag.build_price_table_block(["bed_cover"])
    assert price_block is not None
    assert price_block.groups[0].items[0].price == "Rp50.000/pcs"

    retrieved = isolated_rag.retrieve("ada promo desember gak?", top_k=3)
    assert any(r.doc_id == "kb_promo_desember" for r in retrieved)

    updated_status = client.get("/api/v1/rag/status").json()
    assert updated_status["source"] == "postgres_express"
    assert updated_status["indexed_documents"] == 9


def test_lru_query_embedding_cache_deduplicates_voyage_calls():
    mock_http = _make_fake_voyage_client()
    service = RAGService(
        kb_path="app/data/knowledge_base.json",
        embedding_provider="voyage",
        voyage_api_key="pa-test-voyage-key",
        doc_model="voyage-4-lite",
        query_model="voyage-4-lite",
        http_client=mock_http,
    )
    assert len(mock_http.recorded_calls) == 1  # document index call

    res1 = service.retrieve("bisa cashless e-wallet?", top_k=2)
    assert len(mock_http.recorded_calls) == 2
    assert service.query_cache_hits == 0

    # Panggilan kedua (beda kapitalisasi / spasi) harus hit LRU cache tanpa panggil Voyage API
    res2 = service.retrieve("  Bisa Cashless E-Wallet?  ", top_k=2)
    assert len(mock_http.recorded_calls) == 2
    assert service.query_cache_hits == 1
    assert res1 == res2

