"""Typed configuration via pydantic-settings.

Single source of truth for runtime settings. Reads from environment
variables and an optional .env file.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict

# Bumped whenever the trained artifact changes; surfaced in API responses.
MODEL_VERSION = "0.1.0"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "tabular-credit-risk-model"
    log_level: str = "INFO"
    data_dir: str = "./data"

    # Project-specific settings.
    raw_data_path: str = "./data/raw/german.data"
    model_path: str = "./models/credit_risk_pipeline.joblib"
    metrics_path: str = "./docs/metrics.json"
    random_state: int = 42

    # Decision threshold on P(default). Credit risk is cost-asymmetric, so this is
    # deliberately below 0.5 (a missed default costs more than a false alarm).
    decision_threshold: float = 0.3

    # Upper P(default) bounds for the low/medium risk bands; anything above the
    # medium bound is "high".
    band_low_max: float = 0.2
    band_medium_max: float = 0.5


settings = Settings()
