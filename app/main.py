from contextlib import asynccontextmanager
from datetime import datetime
from fastapi import FastAPI, status
from fastapi.middleware.cors import CORSMiddleware
from app.api.v1.router import api_router
from app.core.config import settings
from app.services.churn_model import churn_model_service
from app.services.demand_forecast import demand_forecast_service
from app.services.intent_classifier import intent_service
from app.services.rag_service import rag_service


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
