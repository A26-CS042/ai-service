import re
from typing import Tuple
from app.schemas.chat import IntentEnum, ExtractedEntities
from app.services.preprocessor import preprocessor


def rule_based_intent_fallback(normalized_text: str) -> Tuple[IntentEnum, float]:
    """
    Logika fallback darurat berbasis aturan kata kunci ketika model ML utama
    (app/models/weights/intent_model.joblib) belum tersedia atau gagal dimuat.
    """
    lower = normalized_text.lower()

    ood_keywords = [
        "presiden", "pemilu", "koding", "python", "resep", "masak",
        "cuaca", "relativitas", "saham", "sepak bola", "liga", "skor",
    ]
    if any(k in lower for k in ood_keywords):
        return IntentEnum.OUT_OF_DOMAIN, 0.90

    complaint_keywords = [
        "komplain", "rusak", "luntur", "hilang", "robek", "bau",
        "kecewa", "kurang bersih", "noda",
    ]
    if any(k in lower for k in complaint_keywords):
        return IntentEnum.KELUHAN, 0.85

    status_keywords = [
        "status", "sudah selesai", "selesai belum", "kapan selesai",
        "bisa diambil", "siap diambil", "nota", "nomor nota",
    ]
    if any(k in lower for k in status_keywords):
        return IntentEnum.TANYA_STATUS, 0.85

    pricing_keywords = [
        "berapa", "tarif", "harga", "ongkir", "biaya", "paket",
        "layanan", "jam buka", "tutup jam", "buka jam",
    ]
    if any(k in lower for k in pricing_keywords):
        return IntentEnum.TANYA_TARIF, 0.85

    return IntentEnum.PEMESANAN, 0.80


def regex_order_extraction_fallback(text: str) -> ExtractedEntities:
    """
    Logika fallback darurat ekstraksi pesanan menggunakan regex ketika
    panggilan API LLM eksternal tidak aktif atau mengalami batas kuota/timeout.
    """
    lower = text.lower()
    _, weight = preprocessor.preprocess_pipeline(text)

    service_code = "CKR"
    service_name = "Cuci Komplit Reguler"

    if "kilat" in lower:
        service_code = "CKK"
        service_name = "Cuci Komplit Kilat"
    elif "express" in lower or "cepat" in lower:
        service_code = "CKE"
        service_name = "Cuci Komplit Express"
    elif "bed cover" in lower or "bedcover" in lower:
        service_code = "BED_COVER"
        service_name = "Cuci Bed Cover"
    elif "sprei" in lower:
        service_code = "SPREI"
        service_name = "Cuci Sprei"
    elif "sepatu" in lower:
        service_code = "SEPATU"
        service_name = "Cuci Sepatu"
    elif "jas" in lower:
        service_code = "JAS"
        service_name = "Cuci Jas"

    customer_name = None
    name_match = re.search(r"(?:nama\s+saya|atas\s+nama|nama)\s+([A-Za-z]+)", text, re.IGNORECASE)
    if name_match:
        customer_name = name_match.group(1).title()

    pickup_address = None
    addr_match = re.search(r"(?:jl\.|jalan|alamat)\s+([^,.\n]+)", text, re.IGNORECASE)
    if addr_match:
        pickup_address = addr_match.group(0).strip()

    needs_review = weight is None or customer_name is None

    return ExtractedEntities(
        customer_name=customer_name or "Pelanggan WhatsApp (Verifikasi Staf)",
        service_code=service_code,
        service_name=service_name,
        estimated_weight_kg=weight or 3.0,
        pickup_address=pickup_address,
        notes="Dihasilkan oleh fallback parser darurat.",
        needs_manual_review=needs_review,
    )


def static_churn_fallback(
    recency_days: int, frequency_orders: int, monetary_total: float
) -> Tuple[bool, float, str, str]:
    """
    Logika fallback darurat prediksi risiko churn berbasis aturan RFM sederhana
    ketika bobot model Machine Learning dari tim DS belum tersedia.
    """
    if recency_days >= 45:
        prob = 0.82
    elif recency_days >= 30:
        prob = 0.62
    elif recency_days >= 14:
        prob = 0.32
    else:
        prob = 0.12

    if frequency_orders >= 5:
        prob -= 0.10
    if monetary_total >= 250000:
        prob -= 0.05
    if frequency_orders == 1 and recency_days >= 21:
        prob += 0.08

    prob = round(max(0.05, min(0.95, prob)), 4)
    is_churn = prob >= 0.5

    if prob >= 0.7:
        risk_level = "HIGH"
        recommended_action = (
            "Kirim pesan promo atau voucher diskon khusus via WhatsApp untuk menarik transaksi ulang."
        )
    elif prob >= 0.4:
        risk_level = "MEDIUM"
        recommended_action = (
            "Kirim pengingat layanan berkala dan tawarkan opsi antar-jemput gratis."
        )
    else:
        risk_level = "LOW"
        recommended_action = (
            "Pertahankan kualitas layanan dan ketepatan waktu pengerjaan cucian."
        )

    return is_churn, prob, risk_level, recommended_action
