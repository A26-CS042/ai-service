from pydantic import BaseModel, Field


class ChurnRequest(BaseModel):
    frequency: int = Field(
        ...,
        ge=1,
        description="Total jumlah transaksi pelanggan pada periode observasi (Frequency)",
        json_schema_extra={"example": 3},
    )
    total_belanja_rp: float = Field(
        ...,
        ge=0,
        description="Total nominal belanja pelanggan dalam Rupiah (Total_Belanja_Rp)",
        json_schema_extra={"example": 180000.0},
    )
    rata_belanja_rp: float = Field(
        ...,
        ge=0,
        description="Rata-rata nominal belanja per transaksi dalam Rupiah (Rata_Belanja_Rp)",
        json_schema_extra={"example": 60000.0},
    )
    total_berat_kg: float = Field(
        ...,
        ge=0,
        description="Total berat cucian kiloan dalam kg (Total_Berat_kg)",
        json_schema_extra={"example": 15.0},
    )
    rata_berat_kg: float = Field(
        ...,
        ge=0,
        description="Rata-rata berat cucian per transaksi dalam kg (Rata_Berat_kg)",
        json_schema_extra={"example": 5.0},
    )
    rasio_express_kilat: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Proporsi transaksi layanan Express atau Kilat (Rasio_Express_Kilat)",
        json_schema_extra={"example": 0.0},
    )
    rasio_satuan: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Proporsi transaksi cucian Satuan (Rasio_Satuan)",
        json_schema_extra={"example": 0.0},
    )
    freq_layanan_tambahan: int = Field(
        default=0,
        ge=0,
        description="Jumlah transaksi dengan layanan tambahan (Freq_Layanan_Tambahan)",
        json_schema_extra={"example": 0},
    )
    rata_jeda_hari: float = Field(
        default=-1.0,
        ge=-1.0,
        description="Rata-rata jeda hari antar kunjungan; bernilai -1.0 jika baru 1x transaksi (Rata_Jeda_Hari)",
        json_schema_extra={"example": 18.5},
    )
    recency_hari: int = Field(
        ...,
        ge=0,
        description="Jumlah hari sejak transaksi terakhir hingga batas observasi (Recency_Hari)",
        json_schema_extra={"example": 35},
    )
    tenure_hari: int = Field(
        ...,
        ge=0,
        description="Rentang hari antara transaksi pertama dan terakhir (Tenure_Hari)",
        json_schema_extra={"example": 40},
    )


class ChurnResponse(BaseModel):
    status: str = Field(default="success", description="Status hasil prediksi")
    is_churn: bool = Field(
        ...,
        description="Prediksi apakah pelanggan berisiko churn (True) atau aktif (False)",
    )
    churn_probability: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Probabilitas risiko churn pelanggan (0.0 hingga 1.0)",
    )
    risk_level: str = Field(
        ..., description="Tingkat risiko churn: LOW, MEDIUM, atau HIGH"
    )
    recommended_action: str = Field(
        ..., description="Rekomendasi tindakan retensi singkat untuk pemilik UMKM"
    )
    is_fallback: bool = Field(
        default=False,
        description="Menandakan status fallback (bernilai False untuk inferensi model aktif; endpoint mengembalikan HTTP 503 bila model tidak tersedia)",
    )
