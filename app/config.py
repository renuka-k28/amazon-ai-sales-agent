"""Centralized application configuration loaded from environment variables."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


class Settings:
    """Runtime settings for the Amazon AI Sales Agent."""

    def __init__(self) -> None:
        self.app_name: str = "Amazon AI Sales Agent (FDE)"
        self.app_env: str = os.getenv("APP_ENV", "development")
        self.port: int = int(os.getenv("PORT", "8000"))

        db_rel = os.getenv("DATABASE_PATH", "data/amazon_sales_agent.db")
        db_path = Path(db_rel)
        if not db_path.is_absolute():
            db_path = BASE_DIR / db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.database_path: Path = db_path

        self.gemini_api_key: str = os.getenv("GEMINI_API_KEY", "").strip()
        self.gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-flash-lite-latest").strip()

        self.groq_api_key: str = os.getenv("GROQ_API_KEY", "").strip()
        self.groq_model: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()
        self.groq_fast_model: str = os.getenv("GROQ_FAST_MODEL", "llama-3.1-8b-instant").strip()

        self.openrouter_api_key: str = os.getenv("OPENROUTER_API_KEY", "").strip()
        self.openrouter_model: str = os.getenv(
            "OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free"
        ).strip()

        self.simulate_primary_failure: bool = (
            os.getenv("SIMULATE_PRIMARY_FAILURE", "false").lower() == "true"
        )
        self.auto_report_interval_minutes: int = int(
            os.getenv("AUTO_REPORT_INTERVAL_MINUTES", "60")
        )

    def update_runtime_keys(
        self,
        gemini_api_key: str | None = None,
        groq_api_key: str | None = None,
        openrouter_api_key: str | None = None,
        simulate_primary_failure: bool | None = None,
    ) -> None:
        if gemini_api_key is not None:
            self.gemini_api_key = gemini_api_key.strip()
        if groq_api_key is not None:
            self.groq_api_key = groq_api_key.strip()
        if openrouter_api_key is not None:
            self.openrouter_api_key = openrouter_api_key.strip()
        if simulate_primary_failure is not None:
            self.simulate_primary_failure = simulate_primary_failure


settings = Settings()
