from contextlib import asynccontextmanager
from datetime import datetime
import logging
from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from app.api.v1.router import api_router
from app.core.config import settings
from app.services.churn_model import churn_model_service
from app.services.demand_forecast import demand_forecast_service
from app.services.intent_classifier import intent_service
from app.services.rag_service import rag_service

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        yield
    finally:
        rag_service.close()


app = FastAPI(
    title=settings.APP_NAME,
    description=(
        "Microservice inferensi cerdas untuk mitra UMKM JB Laundry (Program Asah 2026 - A26-CS042).\n\n"
        "Menyediakan endpoint klasifikasi intensi pesan chat WhatsApp, ekstraksi pesanan terstruktur via LLM, "
        "generator draf pesan nota, serving model klasifikasi churn pelanggan, serta prediksi permintaan harian (Data Science)."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan,
)

# Konfigurasi Middleware CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_request: Request, exc: RequestValidationError):
    """Kembalikan error validasi 422 terstruktur berbahasa Indonesia tanpa meng-echo input mentah."""
    sanitized_errors = [
        {
            "loc": list(err.get("loc", ())),
            "msg": err.get("msg", "Nilai tidak valid"),
            "type": err.get("type", "value_error"),
        }
        for err in exc.errors()
    ]
    return JSONResponse(
        status_code=422,
        content={
            "status": "error",
            "message": "Format permintaan tidak valid. Periksa kembali data yang dikirim.",
            "detail": sanitized_errors,
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, exc: Exception):
    """Kembalikan error 500 ramah pengguna tanpa membocorkan stack trace atau secret internal."""
    logger.exception("Unhandled error in AI microservice: %s", type(exc).__name__)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "status": "error",
            "message": "Layanan AI sedang mengalami kendala. Silakan coba beberapa saat lagi.",
            "detail": "Terjadi kesalahan internal pada server.",
        },
    )


@app.get(
    "/health",
    status_code=status.HTTP_200_OK,
    tags=["Sistem & Pemantauan"],
    summary="Health Check Microservice AI",
)
@app.get(
    "/api/v1/health",
    status_code=status.HTTP_200_OK,
    tags=["Sistem & Pemantauan"],
    summary="Health Check API v1",
)
async def health_check():
    return {
        "status": "healthy",
        "service": settings.APP_NAME,
        "environment": settings.APP_ENV,
        "version": "1.0.0",
        "timestamp": datetime.now().isoformat(),
        "compliance": {
            "main_quest_models": "Intent Classification (ML/DL) + Generative LLM Extraction",
            "backend_gateway": "Strictly connected via Express Gateway",
            "zero_emoji_policy": True,
        },
        "models": {
            "intent_loaded": intent_service.is_loaded,
            "churn_loaded": churn_model_service.is_loaded,
            "demand_loaded": demand_forecast_service.bundle is not None,
        },
    }


# Pasang Rute Standar API v1 (/api/v1/...)
app.include_router(api_router, prefix=settings.API_V1_PREFIX)

# Pasang alias rute tanpa /v1 (/api/ai/... dan /api/ds/...) untuk kompatibilitas langsung dengan Express
app.include_router(api_router, prefix="/api", include_in_schema=False)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=(settings.APP_ENV == "development"),
    )
