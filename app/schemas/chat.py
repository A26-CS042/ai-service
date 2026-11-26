from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


class IntentEnum(str, Enum):
    PEMESANAN = "PEMESANAN"
    TANYA_STATUS = "TANYA_STATUS"
    TANYA_TARIF = "TANYA_TARIF"
    KELUHAN = "KELUHAN"
    OUT_OF_DOMAIN = "OUT_OF_DOMAIN"


class ClothingTypeEnum(str, Enum):
    BIASA = "BIASA"
    SATUAN = "SATUAN"
    BIASA_SATUAN = "BIASA_SATUAN"


class LaundryTypeEnum(str, Enum):
    REGULER = "REGULER"
    EXPRESS = "EXPRESS"
    KILAT = "KILAT"
    KHUSUS = "KHUSUS"


class AdditionalServiceEnum(str, Enum):
    TIDAK_ADA = "TIDAK_ADA"
    SETRIKA = "SETRIKA"
    SETRIKA_EXPRESS = "SETRIKA_EXPRESS"
    SETRIKA_KILAT = "SETRIKA_KILAT"
    TREATMENT = "TREATMENT"
    LAINNYA = "LAINNYA"


class ExtractedEntities(BaseModel):
    customer_name: Optional[str] = Field(
        default=None, description="Nama pelanggan hasil ekstraksi chat"
    )
    clothing_type: Optional[ClothingTypeEnum] = Field(
        default=None,
        description="Kategori pakaian DS: BIASA (kiloan), SATUAN, atau BIASA_SATUAN",
    )
    laundry_type: Optional[LaundryTypeEnum] = Field(
        default=None,
        description="Jenis layanan laundry DS: REGULER, EXPRESS, KILAT, atau KHUSUS (non-cuci/setrika saja)",
    )
    additional_service: Optional[AdditionalServiceEnum] = Field(
        default=None,
        description="Layanan tambahan DS: TIDAK_ADA, SETRIKA, SETRIKA_EXPRESS, SETRIKA_KILAT, TREATMENT, atau LAINNYA",
    )
    service_name: Optional[str] = Field(
        default=None, description="Ringkasan label layanan untuk tampilan kasir dan draf WhatsApp"
    )
    estimated_weight_kg: Optional[float] = Field(
        default=None, description="Perkiraan berat cucian kiloan (kg)"
    )
    pickup_address: Optional[str] = Field(
        default=None, description="Alamat penjemputan cucian pelanggan"
    )
    notes: Optional[str] = Field(
        default=None, description="Catatan khusus atau instruksi pelanggan"
    )
    needs_manual_review: bool = Field(
        default=False,
        description="Tanda peringatan jika informasi pesanan ambigu atau belum lengkap",
    )


class ChatParseRequest(BaseModel):
    text: str = Field(
        ...,
        description="Teks mentah pesan percakapan WhatsApp dari pelanggan",
        json_schema_extra={
            "example": "Halo min, mau laundry cuci komplit reguler 5 kg bisa jemput di Jl. Melati No. 12?"
        },
    )


class ChatParseResponse(BaseModel):
    status: str = Field(default="success", description="Status hasil proses")
    intent: IntentEnum = Field(
        ..., description="Klasifikasi intensi komunikasi pelanggan"
    )
    confidence: float = Field(
        ..., description="Skor probabilitas keyakinan model (0.0 - 1.0)"
    )
    entities: ExtractedEntities = Field(
        ..., description="Entitas terstruktur hasil ekstraksi pesanan"
    )
    is_fallback: bool = Field(
        default=False,
        description="Menandakan apakah hasil diperoleh dari parser fallback",
    )
    processing_time_ms: float = Field(
        ..., description="Durasi pemrosesan inferensi dalam milidetik"
    )
