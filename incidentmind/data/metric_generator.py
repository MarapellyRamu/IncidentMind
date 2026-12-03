"""Metric generation with JSON schema validation."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from jsonschema import validate

from incidentmind.config import settings

METRIC_SCHEMA = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "required": ["timestamp", "service", "metric", "value"],
    "properties": {
        "timestamp": {"type": "string", "format": "date-time"},
        "service": {"type": "string", "minLength": 1},
        "metric": {"type": "string", "enum": ["latency_p99", "error_rate", "cpu_usage", "memory_usage"]},
        "value": {"type": "number"},
        "unit": {"type": "string"},
    },
}


class MetricGenerator:
    """Generates time-series metrics for microservices."""

    def __init__(self, services: list[str], seed: int | None = None):
        self.services = services
        self.rng = np.random.default_rng(seed or settings.random_seed)

        # Base patterns per service (different characteristics)
        self.service_profiles: dict[str, dict[str, dict[str, float]]] = {}
        for svc in services:
            self.service_profiles[svc] = {
                "latency_p99": {"base": self.rng.uniform(50, 200), "daily_amplitude": self.rng.uniform(10, 50), "noise": self.rng.uniform(5, 20)},
                "error_rate": {"base": self.rng.uniform(0.001, 0.02), "daily_amplitude": self.rng.uniform(0.001, 0.01), "noise": self.rng.uniform(0.0005, 0.005)},
                "cpu_usage": {"base": self.rng.uniform(20, 50), "daily_amplitude": self.rng.uniform(5, 15), "noise": self.rng.uniform(2, 8)},
                "memory_usage": {"base": self.rng.uniform(30, 60), "daily_amplitude": self.rng.uniform(5, 10), "noise": self.rng.uniform(1, 5)},
            }

    def _metric_value(self, profile: dict[str, dict[str, float]], timestamp: np.datetime64, metric: str) -> float:
        """Generate a metric value with daily seasonality and noise."""
        # Convert to hours since start
        hours = (timestamp - np.datetime64("2024-01-01T00:00:00")) / np.timedelta64(1, "h")

        # Daily seasonality (peak at 14:00, trough at 04:00)
        daily_cycle = np.sin(2 * np.pi * (hours - 6) / 24)

        profile_metric = profile[metric]
        value = (
            profile_metric["base"]
            + profile_metric["daily_amplitude"] * daily_cycle
            + self.rng.normal(0, profile_metric["noise"])
        )

        # Ensure positive values
        if metric in ["latency_p99", "cpu_usage", "memory_usage"]:
            value = max(value, 0.1)
        elif metric == "error_rate":
            value = max(value, 0.0)

        return float(value)

    def generate_metrics(
        self,
        days: int | None = None,
        interval_seconds: int | None = None,
    ) -> pd.DataFrame:
        """Generate metrics DataFrame."""
        days = days or settings.days_of_data
        interval_seconds = interval_seconds or settings.metric_interval_seconds

        start_time = np.datetime64("2024-01-01T00:00:00")
        end_time = start_time + np.timedelta64(days, "D")
        timestamps = np.arange(start_time, end_time, np.timedelta64(interval_seconds, "s"), dtype="datetime64[s]")

        records = []
        for ts in timestamps:
            for service in self.services:
                profile = self.service_profiles[service]
                for metric in settings.metric_names:
                    value = self._metric_value(profile, ts, metric)
                    unit = "ms" if metric == "latency_p99" else ("%" if metric in ["error_rate", "cpu_usage", "memory_usage"] else "")
                    records.append({
                        "timestamp": np.datetime64(ts, "ms").astype(str),
                        "service": service,
                        "metric": metric,
                        "value": value,
                        "unit": unit,
                    })

        df = pd.DataFrame(records)
        # Validate each record
        for record in records:
            validate(instance=record, schema=METRIC_SCHEMA)
        return df

    def save_metrics(self, df: pd.DataFrame, output_dir: Path) -> Path:
        """Save metrics to Parquet file."""
        path = output_dir / "metrics.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path, index=False)
        return path

    def checksum(self, df: pd.DataFrame) -> str:
        """Compute SHA256 of canonical representation."""
        canonical = df.to_json(orient="records", date_format="iso")
        return hashlib.sha256(canonical.encode()).hexdigest()


def generate_metrics(
    services: list[str],
    output_dir: Path,
    days: int | None = None,
    seed: int | None = None,
    interval_seconds: int | None = None,
) -> tuple[pd.DataFrame, Path]:
    """Generate and save metrics."""
    generator = MetricGenerator(services, seed)
    df = generator.generate_metrics(days=days, interval_seconds=interval_seconds)
    path = generator.save_metrics(df, output_dir)
    return df, path