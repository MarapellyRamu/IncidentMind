"""Deployment generation with JSON schema validation."""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from jsonschema import validate

from incidentmind.config import settings

DEPLOYMENT_SCHEMA = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "required": ["deployment_id", "timestamp", "version", "services", "status"],
    "properties": {
        "deployment_id": {"type": "string", "minLength": 1},
        "timestamp": {"type": "string", "format": "date-time"},
        "version": {"type": "string", "minLength": 1},
        "services": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        "status": {"type": "string", "enum": ["success", "failed", "rolled_back"]},
        "duration_seconds": {"type": "integer", "minimum": 1},
        "triggered_by": {"type": "string"},
        "metadata": {"type": "object"},
    },
}


class DeploymentGenerator:
    """Generates deployment events for microservices."""

    def __init__(self, services: list[str], seed: int | None = None):
        self.services = services
        self.rng = np.random.default_rng(seed or settings.random_seed)
        self.deployment_counter = 0

    def _semver(self) -> str:
        """Generate a semantic version string."""
        major = self.rng.integers(1, 5)
        minor = self.rng.integers(0, 20)
        patch = self.rng.integers(0, 50)
        return f"{settings.deployment_version_prefix}{major}.{minor}.{patch}"

    def generate_deployment(self, timestamp: np.datetime64) -> dict[str, Any]:
        """Generate a single deployment event."""
        self.deployment_counter += 1
        n_services = self.rng.integers(
            settings.deployment_services_min,
            settings.deployment_services_max + 1,
        )
        service_count: int = min(int(n_services), len(self.services))
        deployed_services = self.rng.choice(self.services, size=service_count, replace=False).tolist()

        status = self.rng.choice(["success", "failed", "rolled_back"], p=[0.85, 0.10, 0.05])

        return {
            "deployment_id": f"deploy-{self.deployment_counter:04d}",
            "timestamp": np.datetime64(timestamp, "ms").astype(str),
            "version": self._semver(),
            "services": deployed_services,
            "status": status,
            "duration_seconds": int(self.rng.integers(30, 600)),
            "triggered_by": self.rng.choice(["ci-pipeline", "manual", "rollback-script", "auto-scaler"]),
            "metadata": {
                "commit_sha": f"{self.rng.integers(0, 16**8):08x}",
                "environment": "production",
            },
        }

    def generate_deployments(
        self,
        n_deployments: int | None = None,
        days: int | None = None,
    ) -> list[dict[str, Any]]:
        """Generate multiple deployment events over a time range."""
        n_deployments = n_deployments or settings.n_deployments
        days = days or settings.days_of_data

        start_time = np.datetime64("2024-01-01T00:00:00")
        end_time = start_time + np.timedelta64(days, "D")
        total_seconds = int((end_time - start_time) / np.timedelta64(1, "s"))

        # Spread deployments somewhat evenly with randomness
        base_interval = total_seconds // max(n_deployments, 1)
        deployments = []

        for i in range(n_deployments):
            # Add jitter to deployment times
            base_time = start_time + np.timedelta64(i * base_interval, "s")
            jitter = self.rng.integers(-base_interval // 4, base_interval // 4 + 1)
            timestamp = base_time + np.timedelta64(jitter, "s")

            # Ensure within bounds
            if timestamp > end_time:
                timestamp = end_time - np.timedelta64(self.rng.integers(1, 3600), "s")

            deployment = self.generate_deployment(timestamp)
            validate(instance=deployment, schema=DEPLOYMENT_SCHEMA)
            deployments.append(deployment)

        # Sort by timestamp
        deployments.sort(key=lambda x: x["timestamp"])
        return deployments

    def save_deployments(self, deployments: list[dict[str, Any]], output_dir: Path) -> Path:
        """Save deployments to JSONL file."""
        path = output_dir / "deployments.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as f:
            for dep in deployments:
                f.write(json.dumps(dep, default=str) + "\n")
        return path

    def checksum(self, deployments: list[dict[str, Any]]) -> str:
        """Compute SHA256 of canonical JSONL representation."""
        canonical = "\n".join(json.dumps(dep, sort_keys=True, default=str) for dep in deployments)
        return hashlib.sha256(canonical.encode()).hexdigest()


def generate_deployments(
    services: list[str],
    output_dir: Path,
    n_deployments: int | None = None,
    seed: int | None = None,
) -> tuple[list[dict[str, Any]], Path]:
    """Generate and save deployments."""
    generator = DeploymentGenerator(services, seed)
    deployments = generator.generate_deployments(n_deployments=n_deployments)
    path = generator.save_deployments(deployments, output_dir)
    return deployments, path