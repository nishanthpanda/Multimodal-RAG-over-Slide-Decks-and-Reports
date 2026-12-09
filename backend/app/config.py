from functools import lru_cache
from pathlib import Path
from typing import Literal
from hashlib import sha256

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    ai_provider: Literal["gemini", "groq"] = "gemini"
    google_api_key: str | None = None
    gemini_chat_model: str = "gemini-3.1-flash-lite"
    gemini_embedding_model: str = "models/gemini-embedding-001"
    groq_api_key: str | None = None
    groq_chat_model: str = "qwen/qwen3.8-27b"
    data_dir: Path = Path("./data")
    cors_origins: str = "http://localhost:5173"
    auth_mode: Literal["local", "oidc"] = "local"
    auth_tokens_file: Path = Path("./data/auth-tokens.json")
    oidc_issuer: str = ""
    oidc_audience: str = ""
    oidc_jwks_url: str = ""
    database_url: str = ""
    chroma_host: str = ""
    chroma_port: int = 8000
    max_upload_mb: int = 20
    max_pdf_pages: int = 100
    uploads_per_day: int = 10
    job_timeout_seconds: int = 900
    requests_per_minute: int = 30
    calls_per_day: int = 100
    daily_budget_usd: float = 2.0
    input_usd_per_million: float | None = None
    output_usd_per_million: float | None = None
    call_reservation_usd: float = 0.10
    max_output_tokens: int = 1200
    max_context_chars: int = 24000
    retrieval_k: int = 8
    max_caption_images: int = 30
    max_image_bytes: int = 4000000
    model_timeout_seconds: int = 60
    agent_research_rounds: int = Field(default=3, ge=1, le=4)
    agent_max_tool_calls: int = Field(default=6, ge=1, le=10)
    agent_deadline_seconds: int = Field(default=180, ge=10, le=300)

    @property
    def index_version(self) -> str:
        embedding = self.gemini_embedding_model if self.ai_provider == "gemini" else "chroma-onnx-minilm-v1"
        return "v2_" + sha256(embedding.encode()).hexdigest()[:12]

    @property
    def chat_model(self) -> str:
        return self.groq_chat_model if self.ai_provider == "groq" else self.gemini_chat_model

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def extraction_dir(self) -> Path:
        return self.data_dir / "extracted"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    for directory in (settings.upload_dir, settings.extraction_dir, settings.chroma_dir):
        directory.mkdir(parents=True, exist_ok=True)
    return settings
