from typing import List, Optional
from pydantic import BaseModel, Field


class DailyHistoryRecord(BaseModel):
    Tanggal: str = Field(
        ...,
        description="Tanggal riwayat transaksi harian (format YYYY-MM-DD)",
        json_schema_extra={"example": "2026-09-29"},
    )
    Total_Berat_kg: float = Field(
        ...,
        ge=0,
        description="Total berat cucian harian dalam kilogram",
        json_schema_extra={"example": 86.1},
    )
    Total_Transaksi: int = Field(
        ...,
        ge=0,
        description="Jumlah transaksi harian",
        json_schema_extra={"example": 19},
    )
    Total_Omzet_Rp: float = Field(
        ...,
        ge=0,
        description="Total omzet harian dalam Rupiah",
        json_schema_extra={"example": 877000},
    )


class DemandForecastRequest(BaseModel):
    n_days: int = Field(
        default=7,
        ge=1,
        le=7,
        description="Jumlah hari yang diprediksi ke depan (1-7 hari)",
        json_schema_extra={"example": 7},
    )
    history: Optional[List[DailyHistoryRecord]] = Field(
        default=None,
        description="Minimal 14 hari (disarankan 21 hari) riwayat harian terakhir. Jika kosong, memakai dataset historis default.",
    )
    as_of: Optional[str] = Field(
        default=None,
        description="Opsional: paksa tanggal akhir riwayat ke YYYY-MM-DD jika baris hari terakhir belum tercatat.",
        json_schema_extra={"example": "2026-09-29"},
    )


class DailyForecastItem(BaseModel):
    Tanggal: str = Field(..., description="Tanggal prediksi (YYYY-MM-DD)")
    Hari: str = Field(..., description="Nama hari dalam Bahasa Inggris")
    Total_Berat_kg: float = Field(..., ge=0, description="Prediksi berat cucian (kg)")
    Total_Berat_kg_low: float = Field(..., ge=0, description="Batas bawah kuantil 10% berat cucian (kg)")
    Total_Berat_kg_high: float = Field(..., ge=0, description="Batas atas kuantil 90% berat cucian (kg)")
    Total_Transaksi: float = Field(..., ge=0, description="Prediksi jumlah transaksi harian")
    Total_Transaksi_low: float = Field(..., ge=0, description="Batas bawah kuantil 10% jumlah transaksi")
    Total_Transaksi_high: float = Field(..., ge=0, description="Batas atas kuantil 90% jumlah transaksi")
    Total_Omzet_Rp: float = Field(..., ge=0, description="Prediksi omzet harian (Rp)")
    Total_Omzet_Rp_low: float = Field(..., ge=0, description="Batas bawah kuantil 10% omzet (Rp)")
    Total_Omzet_Rp_high: float = Field(..., ge=0, description="Batas atas kuantil 90% omzet (Rp)")


class DemandForecastResponse(BaseModel):
    status: str = Field(default="success", description="Status hasil prediksi")
    horizon_days: int = Field(..., ge=1, le=7, description="Jumlah hari yang diprediksi")
    data_source: str = Field(
        ...,
        description="Sumber data historis: default_csv, database_payload, atau fallback",
    )
    forecasts: List[DailyForecastItem] = Field(
        ..., description="Daftar prediksi harian beserta interval kuantil 10%-90%"
    )
    is_fallback: bool = Field(
        default=False,
        description="Menandakan apakah hasil diperoleh dari baseline fallback",
    )
    processing_time_ms: float = Field(
        ..., description="Durasi pemrosesan inferensi dalam milidetik"
    )
