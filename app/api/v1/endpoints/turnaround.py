import os
from datetime import datetime, timedelta
from fastapi import APIRouter, status
from app.core.config import settings
from app.schemas.turnaround import TurnaroundRequest, TurnaroundResponse

router = APIRouter()


@router.post(
    "/predict-turnaround",
    response_model=TurnaroundResponse,
    status_code=status.HTTP_200_OK,
    summary="Prediksi Estimasi Durasi Pengerjaan Cucian (Model DS)",
    description=(
        "Menyajikan hasil prediksi model regresi Machine Learning (target MAE < 4 jam) "
        "berdasarkan jenis paket layanan, berat cucian (kg), dan beban antrean."
    ),
)
async def predict_turnaround(payload: TurnaroundRequest) -> TurnaroundResponse:
    model_path = settings.TURNAROUND_MODEL_PATH

    # 1. Jika model Machine Learning dari tim DS (.joblib) sudah diekspor dan tersedia
    if os.path.exists(model_path):
        try:
            import joblib

            model = joblib.load(model_path)
            # Prediksi durasi pengerjaan dalam jam
            input_features = [[payload.weight_kg, payload.queue_count]]
            predicted_hours = float(model.predict(input_features)[0])
            predicted_hours = max(1.0, round(predicted_hours, 1))

            finish_time = datetime.now() + timedelta(hours=predicted_hours)
            return TurnaroundResponse(
                status="success",
                predicted_hours=predicted_hours,
                estimated_completion_timestamp=finish_time.isoformat(),
                is_fallback=False,
            )
        except Exception as err:
            print(f"[Turnaround Error] Gagal memproses inferensi model: {err}. Mengaktifkan fallback.")

    # 2. Heuristik Fallback berdasarkan Standar Operasional Resmi JB Laundry
    pkg = payload.service_package.upper()
    if "KILAT" in pkg or "CKK" in pkg:
        base_hours = 12.0
    elif "EXPRESS" in pkg or "CKE" in pkg:
        base_hours = 24.0
    else:
        # Default Reguler: 3 hari (72 jam) atau 48 jam
        base_hours = 48.0

    # Tambahan margin antrean (tiap antrean menambah ~0.5 jam)
    queue_margin = payload.queue_count * 0.5
    # Tambahan margin beban berat cucian (> 10 kg)
    weight_margin = max(0.0, (payload.weight_kg - 10) * 0.2)

    total_hours = round(base_hours + queue_margin + weight_margin, 1)
    estimated_time = datetime.now() + timedelta(hours=total_hours)

    return TurnaroundResponse(
        status="success",
        predicted_hours=total_hours,
        estimated_completion_timestamp=estimated_time.isoformat(),
        is_fallback=True,
    )
