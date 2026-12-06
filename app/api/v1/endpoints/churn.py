from fastapi import APIRouter, HTTPException, status
from app.schemas.churn import ChurnRequest, ChurnResponse
from app.services.churn_model import ChurnModelUnavailableError, churn_model_service

router = APIRouter()


@router.post(
    "/predict-churn",
    response_model=ChurnResponse,
    status_code=status.HTTP_200_OK,
    responses={
        503: {
            "description": "Model prediksi churn belum tersedia atau gagal menjalankan inferensi."
        }
    },
    summary="Prediksi Risiko Churn Pelanggan (Kolaborasi DS & AI)",
    description=(
        "Menyajikan hasil prediksi model klasifikasi Machine Learning (target F1-Score >= 0.75) "
        "untuk mendeteksi pelanggan berisiko berhenti berlangganan berdasarkan 11 fitur perilaku transaksi DS."
    ),
)
async def predict_churn(payload: ChurnRequest) -> ChurnResponse:
    try:
        is_churn, proba, risk_level, recommended_action, is_fallback = (
            churn_model_service.predict(payload)
        )
    except ChurnModelUnavailableError as err:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(err),
        ) from err

    return ChurnResponse(
        status="success",
        is_churn=is_churn,
        churn_probability=proba,
        risk_level=risk_level,
        recommended_action=recommended_action,
        is_fallback=is_fallback,
    )
