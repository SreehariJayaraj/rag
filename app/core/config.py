from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", extra="ignore", hide_input_in_errors=True
    )

    app_name: str = "rag-scratch"
    debug: bool = False

    data_dir: Path = Path("data")
    database_url: str = "postgresql+psycopg://rag:rag@127.0.0.1:5433/rag"

    sarvam_api_key: str = Field(min_length=1)
    sarvam_base_url: str = "https://api.sarvam.ai/v2"
    sarvam_model: str = "sarvam-105b"
    sarvam_embedding_model: str = "embeddinggemma-2"
    # 4096 is the output limit on Sarvam's lowest plan, reasoning tokens included.
    sarvam_max_tokens: int = 4096
    max_upload_mb: int = 20
    max_pages: int = 30


settings = Settings()
