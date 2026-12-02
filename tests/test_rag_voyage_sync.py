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
        json={"source": "unauth_test"},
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


def test_rag_sync_fail_closed_in_non_development(monkeypatch):
    mock_http = _make_fake_voyage_client()
    isolated_rag = RAGService(
        kb_path="app/data/knowledge_base.json",
        embedding_provider="voyage",
        voyage_api_key="pa-test-voyage-key",
        http_client=mock_http,
    )
    monkeypatch.setattr(rag_endpoint, "rag_service", isolated_rag)
    monkeypatch.setattr(settings, "RAG_SYNC_SECRET", "")
    monkeypatch.setattr(settings, "APP_ENV", "production")

    resp_prod = client.post("/api/v1/rag/sync", json={"source": "prod_test"})
    assert resp_prod.status_code == 503

    monkeypatch.setattr(settings, "APP_ENV", "development")
    with open("app/data/knowledge_base.json", "r", encoding="utf-8") as f:
        kb_data = json.load(f)
    resp_dev = client.post("/api/v1/rag/sync", json={"catalog": kb_data["catalog"]})
    assert resp_dev.status_code == 200


def test_rag_sync_schema_rejects_empty_and_duplicate_inputs(monkeypatch):
    isolated_rag = RAGService(
        kb_path="app/data/knowledge_base.json",
        embedding_provider="local_tfidf",
    )
    monkeypatch.setattr(rag_endpoint, "rag_service", isolated_rag)
    monkeypatch.setattr(settings, "RAG_SYNC_SECRET", "sync-secret")
    headers = {"X-Internal-Secret": "sync-secret"}

    # documents=[] ditolak (422)
    assert client.post("/api/v1/rag/sync", json={"documents": []}, headers=headers).status_code == 422

    # catalog.groups=[] ditolak (422)
    assert client.post("/api/v1/rag/sync", json={"catalog": {"groups": []}}, headers=headers).status_code == 422

    # duplikasi item.id lintas grup ditolak (422)
    dup_catalog = {
        "groups": [
            {
                "group_id": "g1",
                "group_label": "Grup 1",
                "items": [{"id": "sama", "label": "Item A", "price": "Rp5.000/kg"}],
            },
            {
                "group_id": "g2",
                "group_label": "Grup 2",
                "items": [{"id": "sama", "label": "Item B", "price": "Rp6.000/kg"}],
            },
        ]
    }
    assert client.post("/api/v1/rag/sync", json={"catalog": dup_catalog}, headers=headers).status_code == 422

    # duplikasi doc.id ditolak (422)
    dup_docs = [
        {"id": "doc_1", "title": "Judul 1", "content": "Konten satu"},
        {"id": "doc_1", "title": "Judul 2", "content": "Konten dua"},
    ]
    assert client.post("/api/v1/rag/sync", json={"documents": dup_docs}, headers=headers).status_code == 422

    # documents melebihi max_length=100 ditolak (422)
    too_many_docs = [
        {"id": f"doc_{i}", "title": f"Judul {i}", "content": f"Konten {i}"}
        for i in range(101)
    ]
    assert client.post("/api/v1/rag/sync", json={"documents": too_many_docs}, headers=headers).status_code == 422


def test_catalog_only_sync_regenerates_tariff_chunks_and_reports_accurate_counts(monkeypatch):
    mock_http = _make_fake_voyage_client()
    isolated_rag = RAGService(
        kb_path="app/data/knowledge_base.json",
        embedding_provider="voyage",
        voyage_api_key="pa-test-voyage-key",
        http_client=mock_http,
    )
    monkeypatch.setattr(rag_endpoint, "rag_service", isolated_rag)
    monkeypatch.setattr(settings, "RAG_SYNC_SECRET", "sync-secret")
    headers = {"X-Internal-Secret": "sync-secret"}

    with open("app/data/knowledge_base.json", "r", encoding="utf-8") as f:
        kb_data = json.load(f)

    # Sync 1: kirim catalog saja dengan harga bed_cover diubah Rp45.000 -> Rp50.000
    updated_catalog = json.loads(json.dumps(kb_data["catalog"]))
    for grp in updated_catalog["groups"]:
        for item in grp["items"]:
            if item["id"] == "bed_cover":
                item["price"] = "Rp50.000/pcs"
                item["price_numeric"] = 50000

    res1 = client.post(
        "/api/v1/rag/sync",
        json={"catalog": updated_catalog, "source": "postgres_express"},
        headers=headers,
    )
    assert res1.status_code == 200
    data1 = res1.json()
    # 4 grup tarif + 5 dokumen FAQ non-tarif = 9 dokumen
    assert data1["indexed_documents"] == 9
    assert data1["catalog_items"] == 14

    # Pastikan price_table dan chunk RAG tarif keduanya memakai harga baru Rp50.000/pcs
    price_block = isolated_rag.build_price_table_block(["bed_cover"])
    assert price_block is not None and price_block.groups[0].items[0].price == "Rp50.000/pcs"
    satuan_chunks = isolated_rag.retrieve("bed cover berapa", top_k=3)
    assert any(c.doc_id == "kb_tarif_satuan" and "Rp50.000/pcs" in c.content for c in satuan_chunks)

    # Dokumen FAQ non-tarif tetap utuh
    doc_ids = {d["id"] for d in isolated_rag.documents}
    assert {"kb_operasional", "kb_pembayaran", "kb_pickup_delivery", "kb_lacak_status", "kb_keluhan_garansi"}.issubset(doc_ids)

    # Sync 2: kirim catalog identik lagi -> harus 100% cache hit (api_embedded == 0, bukan angka stale!)
    res2 = client.post(
        "/api/v1/rag/sync",
        json={"catalog": updated_catalog, "source": "postgres_express"},
        headers=headers,
    )
    assert res2.status_code == 200
    data2 = res2.json()
    assert data2["cache_hits"] == 9
    assert data2["api_embedded"] == 0


def test_rag_sync_upsert_delete_and_cache_pruning(monkeypatch):
    mock_http = _make_fake_voyage_client()
    isolated_rag = RAGService(
        kb_path="app/data/knowledge_base.json",
        embedding_provider="voyage",
        voyage_api_key="pa-test-voyage-key",
        http_client=mock_http,
    )
    monkeypatch.setattr(rag_endpoint, "rag_service", isolated_rag)
    monkeypatch.setattr(settings, "RAG_SYNC_SECRET", "sync-secret")
    headers = {"X-Internal-Secret": "sync-secret"}

    assert len(isolated_rag._doc_embedding_cache) == 8

    # 1. Upsert tambah dokumen promo baru tanpa menghapus 8 dokumen lama
    upsert_add = client.post(
        "/api/v1/rag/sync",
        json={
            "mode": "upsert",
            "documents": [
                {
                    "id": "kb_promo_desember",
                    "category": "promo",
                    "title": "Promo Akhir Tahun",
                    "content": "Diskon 10% cuci bed cover selama Desember.",
                    "keywords": ["promo", "desember", "diskon"],
                    "catalog_ids": ["bed_cover"],
                }
            ],
            "source": "postgres_express",
        },
        headers=headers,
    )
    assert upsert_add.status_code == 200
    assert upsert_add.json()["indexed_documents"] == 9
    assert len(isolated_rag._doc_embedding_cache) == 9

    # 2. Upsert dengan id sama menimpa versi lama (jumlah tetap 9, tidak duplikat)
    upsert_update = client.post(
        "/api/v1/rag/sync",
        json={
            "mode": "upsert",
            "documents": [
                {
                    "id": "kb_promo_desember",
                    "category": "promo",
                    "title": "Promo Akhir Tahun Diperbarui",
                    "content": "Diskon 15% cuci bed cover selama Desember.",
                    "keywords": ["promo", "desember", "diskon"],
                    "catalog_ids": ["bed_cover"],
                }
            ],
            "source": "postgres_express",
        },
        headers=headers,
    )
    assert upsert_update.status_code == 200
    assert upsert_update.json()["indexed_documents"] == 9
    # Cache key lama untuk promo harus ter-prune (tetap 9 entri aktif)
    assert len(isolated_rag._doc_embedding_cache) == 9
    promo_docs = [d for d in isolated_rag.documents if d["id"] == "kb_promo_desember"]
    assert len(promo_docs) == 1 and "15%" in promo_docs[0]["content"]

    # 3. Hapus dokumen promo via delete_document_ids -> cache ikut ter-prune jadi 8
    del_resp = client.post(
        "/api/v1/rag/sync",
        json={"delete_document_ids": ["kb_promo_desember"], "source": "postgres_express"},
        headers=headers,
    )
    assert del_resp.status_code == 200
    assert del_resp.json()["indexed_documents"] == 8
    assert len(isolated_rag._doc_embedding_cache) == 8


def test_rag_sync_is_atomic_on_empty_vocabulary_error(monkeypatch):
    isolated_rag = RAGService(
        kb_path="app/data/knowledge_base.json",
        embedding_provider="local_tfidf",
    )
    monkeypatch.setattr(rag_endpoint, "rag_service", isolated_rag)
    monkeypatch.setattr(settings, "RAG_SYNC_SECRET", "sync-secret")
    headers = {"X-Internal-Secret": "sync-secret"}

    prev_doc_count = len(isolated_rag.documents)
    prev_matrix_shape = isolated_rag.doc_matrix.shape

    resp = client.post(
        "/api/v1/rag/sync",
        json={
            "mode": "replace",
            "documents": [{"id": "bad_doc", "title": "!!!", "content": "???"}],
        },
        headers=headers,
    )
    assert resp.status_code == 400
    assert len(isolated_rag.documents) == prev_doc_count
    assert isolated_rag.doc_matrix.shape == prev_matrix_shape

