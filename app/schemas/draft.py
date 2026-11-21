from typing import Optional
from pydantic import BaseModel, Field


class DraftMessageRequest(BaseModel):
    customer_name: str = Field(
        ...,
        description="Nama penerima atau pelanggan",
        json_schema_extra={"example": "Budi"},
    )
    order_id: Optional[str] = Field(
        default=None,
        description="Kode ID nota pesanan kasir",
        json_schema_extra={"example": "ORD-202611-001"},
    )
    service_name: str = Field(
        ...,
        description="Nama layanan cucian",
        json_schema_extra={"example": "Cuci Komplit Reguler"},
    )
    total_price: int = Field(
        ...,
        ge=0,
        description="Total tagihan transaksi (Rp)",
        json_schema_extra={"example": 35000},
    )
    estimated_completion: str = Field(
        ...,
        description="Keterangan estimasi selesai",
        json_schema_extra={"example": "23 Nov 2026, 17:00 WIB"},
    )
    payment_status: str = Field(
        default="BELUM_LUNAS",
        description="Status pembayaran: LUNAS atau BELUM_LUNAS",
        json_schema_extra={"example": "LUNAS"},
    )


class DraftMessageResponse(BaseModel):
    status: str = Field(default="success", description="Status pembuatan draf")
    draft_text: str = Field(
        ..., description="Teks pesan WhatsApp konfirmasi yang siap dikirim"
    )
    wa_link: Optional[str] = Field(
        default=None, description="Tautan deep link wa.me jika nomor telepon tersedia"
    )
