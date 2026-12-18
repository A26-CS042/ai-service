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


def _extract_repeat_customer_notes(text: str, lower: str, pickup_address: Optional[str]) -> str:
    """Ekstrak ciri kantong, lokasi titip, atau instruksi perawatan khusus dari chat pelanggan."""
    notes_parts: list[str] = []
    seen_lower: set[str] = set()

    def _add_note(fragment: str) -> None:
        cleaned = re.sub(r"\s+", " ", fragment).strip(" .,;:")
        if not cleaned:
            return
        key = cleaned.lower()
        if key not in seen_lower:
            seen_lower.add(key)
            notes_parts.append(cleaned)

    for bag_match in re.finditer(r"\b((?:\d+\s+)?tas(?:\s+[A-Za-z0-9]+){0,3})", text, re.IGNORECASE):
        bag_phrase = re.sub(r"\s+(?:ya|pak|mas|bu|kak)$", "", bag_match.group(1), flags=re.IGNORECASE)
        if bag_phrase.lower() != "tasnya":
            _add_note(bag_phrase)
        if len(notes_parts) >= 3:
            break

    if pickup_address:
        _add_note(f"Titip/jemput: {pickup_address}")

    if any(kw in lower for kw in ("cuci pisah", "dicuci terpisah", "pisahin")):
        _add_note("Cuci terpisah")
    if any(kw in lower for kw in ("gantung", "digantung")):
        _add_note("Gantung baju/kemeja")
    if "bon" in lower and "foto" in lower:
        _add_note("Kirim foto bon")

    satuan_items = [
        kw for kw in ("bed cover", "bedcover", "sprei", "sarung bantal", "sarung guling", "selimut")
        if kw in lower
    ]
    if satuan_items:
        _add_note(f"Item satuan: {', '.join(dict.fromkeys(satuan_items))}")

    ref_match = re.search(
        r"(sama\s+tempat\s+nya\s+dengan\s+[A-Za-z]+)", text, re.IGNORECASE
    )
    if ref_match:
        _add_note(ref_match.group(1))

    return "; ".join(notes_parts) if notes_parts else "Dihasilkan oleh fallback parser darurat."


def regex_order_extraction_fallback(text: str) -> ExtractedEntities:
    """
    Logika fallback darurat ekstraksi pesanan menggunakan regex ketika
    panggilan API LLM eksternal tidak aktif atau mengalami batas kuota/timeout.
    Mengikuti struktur 3-dimensi Data Science (clothing_type, laundry_type, additional_service).
    """
    lower = text.lower()
    normalized_text, weight = preprocessor.preprocess_pipeline(text)

    satuan_keywords = (
        "bed cover",
        "bedcover",
        "sprei",
        "sarung bantal",
        "sarung guling",
        "sepatu",
        "jas",
        "selimut",
        "gorden",
        "satuan",
    )
    has_satuan = any(k in lower or k in normalized_text for k in satuan_keywords)
    has_kiloan = (
        (weight is not None)
        or ("biasa" in lower)
        or ("kiloan" in normalized_text)
        or (
            ("reguler" in normalized_text or "regular" in lower)
            and any(cue in lower or cue in normalized_text for cue in ("sama", "dan", "ditasnya", "di tas"))
        )
    )

    if has_satuan and has_kiloan:
        clothing_type = ClothingTypeEnum.BIASA_SATUAN
    elif has_satuan:
        clothing_type = ClothingTypeEnum.SATUAN
    else:
        clothing_type = ClothingTypeEnum.BIASA

    has_iron = ("setrika" in normalized_text) or ("gosok" in lower)
    has_wash = ("cuci" in normalized_text) or ("laundry" in normalized_text)
    iron_only = has_iron and not has_wash

    if iron_only:
        laundry_type = LaundryTypeEnum.KHUSUS
        if "kilat" in lower:
            additional_service = AdditionalServiceEnum.SETRIKA_KILAT
        elif (
            "express" in normalized_text
            or "express" in lower
            or "ekspress" in lower
            or "ekspres" in lower
            or "cepat" in normalized_text
        ):
            additional_service = AdditionalServiceEnum.SETRIKA_EXPRESS
        else:
            additional_service = AdditionalServiceEnum.SETRIKA
    else:
        if "kilat" in lower:
            laundry_type = LaundryTypeEnum.KILAT
        elif (
            "express" in normalized_text
            or "express" in lower
            or "ekspress" in lower
            or "ekspres" in lower
            or "cepat" in normalized_text
        ):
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
    else:
        repeat_name_match = re.search(r"\b(?:ka|kak)\s+([A-Z][a-z]{2,})\b", text)
        if repeat_name_match:
            customer_name = repeat_name_match.group(1)
        else:
            dash_name_match = re.search(r"(?:^|[.\n])\s*([A-Z][a-z]{2,})\s*-\s*[A-Z]", text)
            if dash_name_match:
                customer_name = dash_name_match.group(1)

    pickup_address = None
    addr_match = re.search(r"(?:jl\.|jalan|alamat)\s+([^,.\n]+)", text, re.IGNORECASE)
    if addr_match:
        pickup_address = addr_match.group(0).strip()
    else:
        pos_satpam_match = re.search(
            r"\b(pos\s+satpam(?:\s+[A-Za-z0-9][A-Za-z0-9\s-]{0,35})?)",
            text,
            re.IGNORECASE,
        )
        if pos_satpam_match:
            pickup_address = re.sub(
                r"(?:\s+(?:ya|pak|mas|bu|kak))+$", "", pos_satpam_match.group(1).strip(), flags=re.IGNORECASE
            ).strip()
        else:
            door_match = re.search(
                r"\b((?:depan|dpan|dpn)\s+pintu(?:\s+rumah)?)\b", text, re.IGNORECASE
            )
            if door_match:
                pickup_address = re.sub(
                    r"^(?:dpan|dpn)\b", "depan", door_match.group(1).strip(), flags=re.IGNORECASE
                )
            else:
                pos_match = re.search(
                    r"\b(?:titip(?:in)?|taruh|taro|tarok)\s+di\s+(pos(?:\s+[A-Za-z0-9][A-Za-z0-9\s-]{0,30})?)",
                    text,
                    re.IGNORECASE,
                )
                if pos_match:
                    pickup_address = re.sub(
                        r"(?:\s+(?:ya|pak|mas|bu|kak))+$", "", pos_match.group(1).strip(), flags=re.IGNORECASE
                    ).strip()

    if clothing_type == ClothingTypeEnum.SATUAN:
        estimated_weight = 0.0
        needs_review = True
    elif clothing_type == ClothingTypeEnum.BIASA_SATUAN:
        estimated_weight = weight
        needs_review = True
    else:
        estimated_weight = weight
        needs_review = weight is None or customer_name is None

    service_name = _build_service_name(clothing_type, laundry_type, additional_service)
    notes = _extract_repeat_customer_notes(text, lower, pickup_address)

    return ExtractedEntities(
        customer_name=customer_name,
        clothing_type=clothing_type,
        laundry_type=laundry_type,
        additional_service=additional_service,
        service_name=service_name,
        estimated_weight_kg=estimated_weight,
        pickup_address=pickup_address,
        notes=notes,
        needs_manual_review=needs_review,
    )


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
