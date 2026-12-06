import time
import pandas as pd
from fastapi import APIRouter, Body, HTTPException, status

from app.schemas.demand import DemandForecastRequest, DemandForecastResponse
from app.services.demand_forecast import (
    DemandModelUnavailableError,
    InvalidHistoryError,
    demand_forecast_service,
)

router = APIRouter()


@router.post(
    "/predict-demand",
    response_model=DemandForecastResponse,
    status_code=status.HTTP_200_OK,
    responses={
        422: {"description": "Payload riwayat atau parameter as_of tidak valid."},
        503: {"description": "Model demand forecasting atau data historis tidak tersedia."},
    },
    summary="Prediksi Permintaan Harian 1-7 Hari ke Depan (Data Science)",
    description=(
        "Menyajikan hasil prediksi model Machine Learning Demand Forecasting "
        "(Total_Berat_kg, Total_Transaksi, dan Total_Omzet_Rp beserta interval kuantil) "
        "untuk 1 hingga 7 hari ke depan."
    ),
)
async def predict_demand(
    payload: DemandForecastRequest = Body(default_factory=DemandForecastRequest),
) -> DemandForecastResponse:
    start_time = time.perf_counter()
    history_df = (
        pd.DataFrame([item.model_dump() for item in payload.history])
        if payload.history
        else None
    )

    try:
        data_source, is_fallback, forecasts = demand_forecast_service.forecast(
            n_days=payload.n_days,
            history_df=history_df,
            as_of=payload.as_of,
        )
    except InvalidHistoryError as err:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(err),
        )
    except DemandModelUnavailableError as err:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(err),
        ) from err

    duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
    return DemandForecastResponse(
        status="success",
        horizon_days=payload.n_days,
        data_source=data_source,
        forecasts=forecasts,
        is_fallback=is_fallback,
        processing_time_ms=duration_ms,
    )
