from fastapi import APIRouter, status
from app.schemas.churn import ChurnRequest, ChurnResponse
from app.services.churn_model import churn_model_service

router = APIRouter()


@router.post(
    "/predict-churn",
    response_model=ChurnResponse,
    status_code=status.HTTP_200_OK,
    summary="Prediksi Risiko Churn Pelanggan (Kolaborasi DS & AI)",
    description=(
        "Menyajikan hasil prediksi model klasifikasi Machine Learning (target F1-Score >= 0.75) "
        "untuk mendeteksi pelanggan berisiko berhenti berlangganan berdasarkan 11 fitur perilaku transaksi DS."
    ),
)
async def predict_churn(payload: ChurnRequest) -> ChurnResponse:
    is_churn, proba, risk_level, recommended_action, is_fallback = (
        churn_model_service.predict(payload)
    )

    return ChurnResponse(
        status="success",
        is_churn=is_churn,
        churn_probability=proba,
        risk_level=risk_level,
        recommended_action=recommended_action,
        is_fallback=is_fallback,
    )
