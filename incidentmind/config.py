"""Central configuration for IncidentMind."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="INCIDENTMIND_",
        case_sensitive=False,
        extra="ignore",
    )

    # Service topology
    n_services: int = Field(default=5, ge=2, le=20)
    service_names: list[str] = Field(
        default_factory=lambda: [
            "api-gateway",
            "auth-service",
            "payment-service",
            "inventory-service",
            "notification-service",
        ]
    )

    # Data generation
    n_logs_min: int = Field(default=10_000, ge=1_000)
    n_logs_max: int = Field(default=20_000, ge=1_000)
    n_deployments: int = Field(default=20, ge=5, le=100)
    n_runbooks: int = Field(default=18, ge=5, le=50)
    n_incidents_train: int = Field(default=20, ge=5)
    n_incidents_val: int = Field(default=10, ge=3)
    n_incidents_test: int = Field(default=10, ge=3)
    time_window_minutes: int = Field(default=5, ge=1, le=60)
    random_seed: int = Field(default=42, ge=0)

    # Paths
    data_dir: Path = Field(default=Path("data"))
    models_dir: Path = Field(default=Path("models"))

    # Log generation
    log_levels: list[str] = Field(default_factory=lambda: ["INFO", "WARN", "ERROR"])
    log_level_weights: list[float] = Field(default_factory=lambda: [0.7, 0.2, 0.1])

    # Metric generation
    metrics_per_service: int = Field(default=4, ge=1, le=10)
    metric_names: list[str] = Field(
        default_factory=lambda: ["latency_p99", "error_rate", "cpu_usage", "memory_usage"]
    )
    days_of_data: int = Field(default=7, ge=1, le=30)
    metric_interval_seconds: int = Field(default=60, ge=10, le=3600)

    # Deployment generation
    deployment_version_prefix: str = Field(default="v")
    deployment_services_min: int = Field(default=1, ge=1)
    deployment_services_max: int = Field(default=3, le=5)

    # Runbook generation
    runbook_sections: list[str] = Field(
        default_factory=lambda: ["symptoms", "causes", "remediation"]
    )

    # LLM (optional)
    gemini_api_key: str | None = Field(default=None)
    gemini_model: str = Field(default="gemini-1.5-flash")


settings = Settings()