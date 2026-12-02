import os
from typing import List

try:
    from pydantic_settings import BaseSettings, SettingsConfigDict

    class Settings(BaseSettings):
        model_config = SettingsConfigDict(
            env_file=".env",
            case_sensitive=True,
            extra="allow",
        )

        APP_NAME: str = "JB Laundry AI Microservice"
        APP_ENV: str = "development"
        API_V1_PREFIX: str = "/api/v1"
        HOST: str = "0.0.0.0"
        PORT: int = 8000

        CORS_ORIGINS: str = "http://localhost:5000,http://localhost:5173"

        LLM_MODEL: str = os.getenv("LLM_MODEL", "deepseek/deepseek-chat")
        LLM_API_KEY: str = os.getenv("LLM_API_KEY", "")
        LLM_MODE: str = os.getenv("LLM_MODE", "JSON")
        LLM_MAX_RETRIES: int = int(os.getenv("LLM_MAX_RETRIES", "2"))
        LLM_TIMEOUT_SECONDS: int = int(os.getenv("LLM_TIMEOUT_SECONDS", "10"))

        EMBEDDING_PROVIDER: str = os.getenv("EMBEDDING_PROVIDER", "voyage")
        VOYAGE_API_KEY: str = os.getenv("VOYAGE_API_KEY", "")
        EMBEDDING_API_KEY: str = os.getenv("EMBEDDING_API_KEY", "")
        EMBEDDING_DOC_MODEL: str = os.getenv("EMBEDDING_DOC_MODEL", "voyage-4-lite")
        EMBEDDING_QUERY_MODEL: str = os.getenv("EMBEDDING_QUERY_MODEL", "voyage-4-lite")
        EMBEDDING_TIMEOUT_SECONDS: float = float(
            os.getenv("EMBEDDING_TIMEOUT_SECONDS", "5.0")
        )
        RAG_HYBRID_SEMANTIC_WEIGHT: float = float(
            os.getenv("RAG_HYBRID_SEMANTIC_WEIGHT", "0.75")
        )
        RAG_SYNC_SECRET: str = os.getenv("RAG_SYNC_SECRET", "")
        EXPRESS_KB_SYNC_URL: str = os.getenv("EXPRESS_KB_SYNC_URL", "")

        CHURN_MODEL_PATH: str = os.getenv(
            "CHURN_MODEL_PATH", "app/models/weights/churn_model.joblib"
        )
        DEMAND_FORECAST_MODEL_PATH: str = os.getenv(
            "DEMAND_FORECAST_MODEL_PATH",
            "app/models/weights/demand_forecast_model.joblib",
        )
        DEMAND_HISTORY_PATH: str = os.getenv(
            "DEMAND_HISTORY_PATH",
            "data/raw/dataset_forecasting_daily.csv",
        )

        @property
        def cors_origin_list(self) -> List[str]:
            return [origin.strip() for origin in self.CORS_ORIGINS.split(",") if origin.strip()]

        @property
        def resolved_voyage_api_key(self) -> str:
            return self.VOYAGE_API_KEY or self.EMBEDDING_API_KEY

except ImportError:
    class Settings:
        def __init__(self):
            self.APP_NAME = os.getenv("APP_NAME", "JB Laundry AI Microservice")
            self.APP_ENV = os.getenv("APP_ENV", "development")
            self.API_V1_PREFIX = os.getenv("API_V1_PREFIX", "/api/v1")
            self.HOST = os.getenv("HOST", "0.0.0.0")
            self.PORT = int(os.getenv("PORT", "8000"))
            self.CORS_ORIGINS = os.getenv("CORS_ORIGINS", "http://localhost:5000,http://localhost:5173")
            self.LLM_MODEL = os.getenv("LLM_MODEL", "deepseek/deepseek-chat")
            self.LLM_API_KEY = os.getenv("LLM_API_KEY", "")
            self.LLM_MODE = os.getenv("LLM_MODE", "JSON")
            self.LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))
            self.LLM_TIMEOUT_SECONDS = int(os.getenv("LLM_TIMEOUT_SECONDS", "10"))
            self.EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "voyage")
            self.VOYAGE_API_KEY = os.getenv("VOYAGE_API_KEY", "")
            self.EMBEDDING_API_KEY = os.getenv("EMBEDDING_API_KEY", "")
            self.EMBEDDING_DOC_MODEL = os.getenv("EMBEDDING_DOC_MODEL", "voyage-4-lite")
            self.EMBEDDING_QUERY_MODEL = os.getenv("EMBEDDING_QUERY_MODEL", "voyage-4-lite")
            self.EMBEDDING_TIMEOUT_SECONDS = float(
                os.getenv("EMBEDDING_TIMEOUT_SECONDS", "5.0")
            )
            self.RAG_HYBRID_SEMANTIC_WEIGHT = float(
                os.getenv("RAG_HYBRID_SEMANTIC_WEIGHT", "0.75")
            )
            self.RAG_SYNC_SECRET = os.getenv("RAG_SYNC_SECRET", "")
            self.EXPRESS_KB_SYNC_URL = os.getenv("EXPRESS_KB_SYNC_URL", "")
            self.CHURN_MODEL_PATH = os.getenv(
                "CHURN_MODEL_PATH", "app/models/weights/churn_model.joblib"
            )
            self.DEMAND_FORECAST_MODEL_PATH = os.getenv(
                "DEMAND_FORECAST_MODEL_PATH",
                "app/models/weights/demand_forecast_model.joblib",
            )
            self.DEMAND_HISTORY_PATH = os.getenv(
                "DEMAND_HISTORY_PATH",
                "data/raw/dataset_forecasting_daily.csv",
            )

        @property
        def cors_origin_list(self) -> List[str]:
            return [origin.strip() for origin in self.CORS_ORIGINS.split(",") if origin.strip()]

        @property
        def resolved_voyage_api_key(self) -> str:
            return self.VOYAGE_API_KEY or self.EMBEDDING_API_KEY


settings = Settings()
