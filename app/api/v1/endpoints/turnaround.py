import os
from datetime import datetime, timedelta
from fastapi import APIRouter, status
from app.core.config import settings
from app.schemas.turnaround import TurnaroundRequest, TurnaroundResponse
from app.services.fallbacks.offline_fallback import static_turnaround_fallback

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
    # TODO(CS042-14): Khamim & Nabil - Ekspor model regresi waktu pengerjaan (.joblib)
    # dari notebook pelatihan DS ke file: app/models/weights/turnaround_model.joblib
    model_path = settings.TURNAROUND_MODEL_PATH

    # 1. Jalankan inferensi jika model dari tim DS sudah tersedia
    if os.path.exists(model_path):
        try:
            import joblib

            model = joblib.load(model_path)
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
            print(f"[Turnaround Error] Gagal inferensi model DS: {err}. Mengaktifkan fallback.")

    # 2. Alihkan ke fallback terisolasi jika berkas model belum tersedia
    total_hours = static_turnaround_fallback(
        payload.service_package, payload.weight_kg, payload.queue_count
    )
    estimated_time = datetime.now() + timedelta(hours=total_hours)

    return TurnaroundResponse(
        status="success",
        predicted_hours=total_hours,
        estimated_completion_timestamp=estimated_time.isoformat(),
        is_fallback=True,
    )
