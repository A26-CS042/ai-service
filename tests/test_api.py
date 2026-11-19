import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health_check():
    """Memverifikasi endpoint health check mengembalikan status 200 OK."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "version" in data


def test_parse_chat_order():
    """Memverifikasi inferensi parsing chat pemesanan laundry."""
    payload = {"text": "Halo min, mau cuci reguler 5 kg bisa tolong jemput di Jl. Melati No. 4?"}
    response = client.post("/api/v1/parse-chat", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["intent"] == "PEMESANAN"
    assert data["confidence"] > 0
    assert "entities" in data
    assert data["entities"]["service_code"] in ["CKR", "CKE", "CKK"]


def test_parse_chat_invalid_length():
    """Memverifikasi validasi error 400 jika teks chat kurang dari 3 karakter."""
    payload = {"text": "hi"}
    response = client.post("/api/v1/parse-chat", json=payload)
    assert response.status_code == 400


def test_predict_turnaround():
    """Memverifikasi estimasi waktu selesai cucian."""
    payload = {"service_package": "CKR", "weight_kg": 5.0, "queue_count": 2}
    response = client.post("/api/v1/predict-turnaround", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["predicted_hours"] > 0


def test_draft_message():
    """Memverifikasi generator draf pesan konfirmasi WhatsApp."""
    payload = {
        "customer_name": "Budi",
        "service_name": "Cuci Komplit Reguler",
        "total_price": 35000,
        "estimated_completion": "23 Nov 2026, 17:00 WIB",
    }
    response = client.post("/api/v1/draft-message", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "draft_text" in data
    assert "Budi" in data["draft_text"]
