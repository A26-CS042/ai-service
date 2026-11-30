import re
from typing import Optional, Tuple
from app.schemas.chat import (
    IntentEnum,
    ClothingTypeEnum,
    LaundryTypeEnum,
    AdditionalServiceEnum,
    ExtractedEntities,
)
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


def _build_service_name(
    clothing_type: ClothingTypeEnum,
    laundry_type: LaundryTypeEnum,
    additional_service: AdditionalServiceEnum,
) -> str:
    """Membentuk label layanan ringkas dari kombinasi 3 dimensi DS."""
    clothing_labels = {
        ClothingTypeEnum.BIASA: "Biasa",
        ClothingTypeEnum.SATUAN: "Satuan",
        ClothingTypeEnum.BIASA_SATUAN: "Biasa, Satuan",
    }
    laundry_labels = {
        LaundryTypeEnum.REGULER: "Reguler",
        LaundryTypeEnum.EXPRESS: "Express",
        LaundryTypeEnum.KILAT: "Kilat",
        LaundryTypeEnum.KHUSUS: "Khusus",
    }
    additional_labels = {
        AdditionalServiceEnum.SETRIKA: "Setrika",
        AdditionalServiceEnum.SETRIKA_EXPRESS: "Setrika Express",
        AdditionalServiceEnum.SETRIKA_KILAT: "Setrika Kilat",
        AdditionalServiceEnum.TREATMENT: "Treatment",
        AdditionalServiceEnum.LAINNYA: "Lainnya",
    }
    base = f"{clothing_labels[clothing_type]} - {laundry_labels[laundry_type]}"
    if additional_service == AdditionalServiceEnum.TIDAK_ADA:
        return base
    return f"{base} (+ {additional_labels[additional_service]})"


def regex_order_extraction_fallback(text: str) -> ExtractedEntities:
    """
    Logika fallback darurat ekstraksi pesanan menggunakan regex ketika
    panggilan API LLM eksternal tidak aktif atau mengalami batas kuota/timeout.
    Mengikuti struktur 3-dimensi Data Science (clothing_type, laundry_type, additional_service).
    """
    lower = text.lower()
    _, weight = preprocessor.preprocess_pipeline(text)

    satuan_keywords = (
        "bed cover",
        "bedcover",
        "sprei",
        "sepatu",
        "jas",
        "selimut",
        "gorden",
        "satuan",
    )
    has_satuan = any(k in lower for k in satuan_keywords)
    has_kiloan = (weight is not None) or ("biasa" in lower)

    if has_satuan and has_kiloan:
        clothing_type = ClothingTypeEnum.BIASA_SATUAN
    elif has_satuan:
        clothing_type = ClothingTypeEnum.SATUAN
    else:
        clothing_type = ClothingTypeEnum.BIASA

    has_iron = ("setrika" in lower) or ("gosok" in lower)
    has_wash = "cuci" in lower
    iron_only = has_iron and not has_wash

    if iron_only:
        laundry_type = LaundryTypeEnum.KHUSUS
        if "kilat" in lower:
            additional_service = AdditionalServiceEnum.SETRIKA_KILAT
        elif "express" in lower or "cepat" in lower:
            additional_service = AdditionalServiceEnum.SETRIKA_EXPRESS
        else:
            additional_service = AdditionalServiceEnum.SETRIKA
    else:
        if "kilat" in lower:
            laundry_type = LaundryTypeEnum.KILAT
        elif "express" in lower or "cepat" in lower:
            laundry_type = LaundryTypeEnum.EXPRESS
        else:
            laundry_type = LaundryTypeEnum.REGULER

        if "treatment" in lower or "noda" in lower:
            additional_service = AdditionalServiceEnum.TREATMENT
        elif has_iron and not ("cuci komplit" in lower or "cuci gosok" in lower):
            additional_service = AdditionalServiceEnum.SETRIKA
        elif "cuci kering" in lower or "cuci lipat" in lower:
            additional_service = AdditionalServiceEnum.LAINNYA
        else:
            additional_service = AdditionalServiceEnum.TIDAK_ADA

    customer_name = None
    name_match = re.search(r"(?:nama\s+saya|atas\s+nama|nama)\s+([A-Za-z]+)", text, re.IGNORECASE)
    if name_match:
        customer_name = name_match.group(1).title()

    pickup_address = None
    addr_match = re.search(r"(?:jl\.|jalan|alamat)\s+([^,.\n]+)", text, re.IGNORECASE)
    if addr_match:
        pickup_address = addr_match.group(0).strip()

    if clothing_type == ClothingTypeEnum.SATUAN:
        estimated_weight = 0.0
        needs_review = True
    elif clothing_type == ClothingTypeEnum.BIASA_SATUAN:
        estimated_weight = weight or 3.0
        needs_review = True
    else:
        estimated_weight = weight or 3.0
        needs_review = weight is None or customer_name is None

    service_name = _build_service_name(clothing_type, laundry_type, additional_service)

    return ExtractedEntities(
        customer_name=customer_name or "Pelanggan WhatsApp (Verifikasi Staf)",
        clothing_type=clothing_type,
        laundry_type=laundry_type,
        additional_service=additional_service,
        service_name=service_name,
        estimated_weight_kg=estimated_weight,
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


def format_rupiah(amount: int) -> str:
    """Memformat nominal angka ke format Rupiah Indonesia (contoh: Rp35.000)."""
    return f"Rp{amount:,}".replace(",", ".")


def static_draft_message_fallback(
    customer_name: str,
    service_name: str,
    total_price: int,
    estimated_completion: str,
    order_id: Optional[str] = None,
    payment_status: str = "BELUM_LUNAS",
) -> str:
    """Menyusun draf pesan konfirmasi WhatsApp statis tanpa emoji sebagai fallback."""
    normalized_payment = (payment_status or "BELUM_LUNAS").strip().upper()
    order_ref = f" (No. Nota: {order_id})" if order_id else ""
    payment_note = (
        "Sudah Lunas (Terima kasih!)"
        if normalized_payment == "LUNAS"
        else "Belum Lunas (Dapat dibayar via Cash / QRIS / Transfer BCA saat pengambilan/pengantaran)"
    )

    return (
        f"Halo Kak {customer_name}! Terima kasih sudah mempercayakan pakaiannya di JB Laundry{order_ref}.\n\n"
        f"Rincian Pesanan:\n"
        f"- Layanan: {service_name}\n"
        f"- Total Tagihan: {format_rupiah(total_price)}\n"
        f"- Status Pembayaran: {payment_note}\n"
        f"- Estimasi Selesai: {estimated_completion}\n\n"
        f"Jika ada pertanyaan atau perubahan jadwal antar-jemput, silakan balas pesan ini ya Kak. Terima kasih!"
    )


def static_demand_fallback(weekday: int) -> Tuple[float, float, float]:
    """
    Baseline darurat prediksi permintaan harian berdasarkan pola hari (Senin=0..Minggu=6)
    ketika artefak model Demand Forecasting tidak tersedia.
    """
    weekday_baseline = {
        0: (82.0, 15.0, 820000.0),
        1: (68.0, 13.0, 680000.0),
        2: (58.0, 11.0, 580000.0),
        3: (64.0, 12.0, 640000.0),
        4: (75.0, 14.0, 750000.0),
        5: (88.0, 16.0, 880000.0),
        6: (85.0, 15.0, 850000.0),
    }
    return weekday_baseline.get(weekday, (72.0, 13.5, 720000.0))
