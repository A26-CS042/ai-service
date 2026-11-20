from typing import Optional
from pydantic import BaseModel, Field


class TurnaroundRequest(BaseModel):
    service_package: str = Field(
        ...,
        description="Paket layanan cucian: CKR (Reguler), CKE (Express), CKK (Kilat), dll.",
        json_schema_extra={"example": "CKR"},
    )
    weight_kg: float = Field(
        ...,
        gt=0,
        description="Total berat cucian kiloan (wajib > 0 kg)",
        json_schema_extra={"example": 5.0},
    )
    queue_count: int = Field(
        default=0,
        ge=0,
        description="Jumlah pesanan yang sedang aktif/antre pada hari penerimaan",
        json_schema_extra={"example": 4},
    )


class TurnaroundResponse(BaseModel):
    status: str = Field(default="success", description="Status hasil estimasi")
    predicted_hours: float = Field(
        ..., description="Estimasi durasi pengerjaan cucian dalam jam (MAE < 4 jam)"
    )
    estimated_completion_timestamp: Optional[str] = Field(
        default=None, description="Estimasi tanggal dan jam selesai dalam format ISO-8601"
    )
    is_fallback: bool = Field(
        default=False,
        description="Menandakan apakah kalkulasi menggunakan aturan standar fallback",
    )
