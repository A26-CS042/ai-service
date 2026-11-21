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

        LLM_API_KEY: str = os.getenv("LLM_API_KEY", "")
        LLM_BASE_URL: str = os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1")
        LLM_MODEL_NAME: str = os.getenv("LLM_MODEL_NAME", "deepseek-chat")
        LLM_TIMEOUT_SECONDS: int = int(os.getenv("LLM_TIMEOUT_SECONDS", "10"))

        TURNAROUND_MODEL_PATH: str = os.getenv(
            "TURNAROUND_MODEL_PATH", "app/models/weights/turnaround_model.joblib"
        )

        @property
        def cors_origin_list(self) -> List[str]:
            return [origin.strip() for origin in self.CORS_ORIGINS.split(",") if origin.strip()]

except ImportError:
    class Settings:
        def __init__(self):
            self.APP_NAME = os.getenv("APP_NAME", "JB Laundry AI Microservice")
            self.APP_ENV = os.getenv("APP_ENV", "development")
            self.API_V1_PREFIX = os.getenv("API_V1_PREFIX", "/api/v1")
            self.HOST = os.getenv("HOST", "0.0.0.0")
            self.PORT = int(os.getenv("PORT", "8000"))
            self.CORS_ORIGINS = os.getenv("CORS_ORIGINS", "http://localhost:5000,http://localhost:5173")
            self.LLM_API_KEY = os.getenv("LLM_API_KEY", "")
            self.LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1")
            self.LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "deepseek-chat")
            self.LLM_TIMEOUT_SECONDS = int(os.getenv("LLM_TIMEOUT_SECONDS", "10"))
            self.TURNAROUND_MODEL_PATH = os.getenv(
                "TURNAROUND_MODEL_PATH", "app/models/weights/turnaround_model.joblib"
            )

        @property
        def cors_origin_list(self) -> List[str]:
            return [origin.strip() for origin in self.CORS_ORIGINS.split(",") if origin.strip()]


settings = Settings()
