"""Incident scenario generation with JSON schema validation.

Ground truth labels are stored separately and NEVER included in operational data.
"""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from jsonschema import validate

from incidentmind.config import settings
from incidentmind.data.service_topology import ServiceTopology

INCIDENT_SCHEMA = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "required": ["incident_id", "timestamp", "root_cause_service", "root_cause_type", "description", "split"],
    "properties": {
        "incident_id": {"type": "string", "minLength": 1},
        "timestamp": {"type": "string", "format": "date-time"},
        "root_cause_service": {"type": "string", "minLength": 1},
        "root_cause_type": {"type": "string", "enum": ["deployment", "config", "dependency", "resource", "code"]},
        "description": {"type": "string", "minLength": 1},
        "affected_services": {"type": "array", "items": {"type": "string"}},
        "split": {"type": "string", "enum": ["train", "val", "test"]},
        "severity": {"type": "string", "enum": ["low", "medium", "high", "critical"]},
        "duration_minutes": {"type": "integer", "minimum": 1},
        "metadata": {"type": "object"},
    },
}


INCIDENT_TEMPLATES: dict[str, dict[str, str | list[str]]] = {
    "deployment": {
        "description": "Deployment {version} to {service} caused {impact}",
        "types": ["deployment"],
    },
    "config": {
        "description": "Configuration change in {service} caused {impact}",
        "types": ["config"],
    },
    "dependency": {
        "description": "Dependency failure: {service} depends on {upstream} which experienced {impact}",
        "types": ["dependency"],
    },
    "resource": {
        "description": "Resource exhaustion in {service}: {impact}",
        "types": ["resource"],
    },
    "code": {
        "description": "Code regression in {service} introduced {impact}",
        "types": ["code"],
    },
}

IMPACTS = [
    "elevated error rates",
    "increased latency",
    "service unavailability",
    "degraded performance",
    "partial outage",
]


class IncidentScenarioGenerator:
    """Generates labeled incident scenarios for evaluation only."""

    def __init__(self, services: list[str], topology: ServiceTopology, seed: int | None = None):
        self.services = services
        self.topology: ServiceTopology = topology
        self.rng = np.random.default_rng(seed or settings.random_seed)
        self.incident_counter = 0

    def _get_dependencies(self, service: str) -> list[str]:
        """Get upstream dependencies for a service."""
        if hasattr(self.topology, 'get_dependencies'):
            return self.topology.get_dependencies(service)
        return []

    def generate_incident(self, split: str, timestamp: np.datetime64 | None = None) -> dict[str, Any]:
        """Generate a single incident scenario."""
        self.incident_counter += 1

        root_cause_service = str(self.rng.choice(self.services))
        root_cause_type = str(self.rng.choice(["deployment", "config", "dependency", "resource", "code"]))

        # Determine affected services (root cause + dependents)
        affected = [root_cause_service]
        # Add some downstream services randomly
        for svc in self.services:
            if svc != root_cause_service and self.rng.random() < 0.3:
                affected.append(svc)

        impact = self.rng.choice(IMPACTS)
        template = INCIDENT_TEMPLATES[root_cause_type]
        description_template: str = template["description"]  # type: ignore[assignment]

        if root_cause_type == "dependency":
            upstream = self.rng.choice(self._get_dependencies(root_cause_service) or self.services)
            description = description_template.format(
                service=root_cause_service,
                upstream=upstream,
                impact=impact,
            )
        elif root_cause_type == "deployment":
            version = f"v{self.rng.integers(1,5)}.{self.rng.integers(0,20)}.{self.rng.integers(0,50)}"
            description = description_template.format(
                version=version,
                service=root_cause_service,
                impact=impact,
            )
        else:
            description = description_template.format(
                service=root_cause_service,
                impact=impact,
            )

        severity = self.rng.choice(["low", "medium", "high", "critical"], p=[0.1, 0.3, 0.4, 0.2])
        duration = int(self.rng.integers(5, 120))

        if timestamp is None:
            # Random time in the 7-day window
            start = np.datetime64("2024-01-01T00:00:00")
            end = start + np.timedelta64(settings.days_of_data, "D")
            total_seconds = int((end - start) / np.timedelta64(1, "s"))
            timestamp = start + np.timedelta64(self.rng.integers(0, total_seconds), "s")

        incident = {
            "incident_id": f"inc-{self.incident_counter:04d}",
            "timestamp": np.datetime64(timestamp, "ms").astype(str),
            "root_cause_service": root_cause_service,
            "root_cause_type": root_cause_type,
            "description": description,
            "affected_services": affected,
            "split": split,
            "severity": severity,
            "duration_minutes": duration,
            "metadata": {
                "generated_by": "IncidentScenarioGenerator",
                "seed": int(settings.random_seed),
            },
        }

        validate(instance=incident, schema=INCIDENT_SCHEMA)
        return incident

    def generate_incidents(
        self,
        n_train: int | None = None,
        n_val: int | None = None,
        n_test: int | None = None,
    ) -> list[dict[str, Any]]:
        """Generate incidents split into train/val/test."""
        n_train = n_train or settings.n_incidents_train
        n_val = n_val or settings.n_incidents_val
        n_test = n_test or settings.n_incidents_test

        incidents = []

        # Generate timestamps spread across the time window
        start = np.datetime64("2024-01-01T00:00:00")
        end = start + np.timedelta64(settings.days_of_data, "D")

        for split, count in [("train", n_train), ("val", n_val), ("test", n_test)]:
            for _ in range(count):
                timestamp = start + np.timedelta64(
                    self.rng.integers(0, int((end - start) / np.timedelta64(1, "s"))), "s"
                )
                incidents.append(self.generate_incident(split, timestamp))

        # Shuffle within each split to avoid temporal ordering bias
        train_incidents = [i for i in incidents if i["split"] == "train"]
        val_incidents = [i for i in incidents if i["split"] == "val"]
        test_incidents = [i for i in incidents if i["split"] == "test"]

        self.rng.shuffle(train_incidents)
        self.rng.shuffle(val_incidents)
        self.rng.shuffle(test_incidents)

        return train_incidents + val_incidents + test_incidents

    def save_incidents(self, incidents: list[dict[str, Any]], output_dir: Path) -> Path:
        """Save incidents to JSONL file (ground truth only)."""
        path = output_dir / "incidents.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as f:
            for inc in incidents:
                f.write(json.dumps(inc, default=str) + "\n")
        return path

    def checksum(self, incidents: list[dict[str, Any]]) -> str:
        """Compute SHA256 of canonical representation."""
        canonical = "\n".join(json.dumps(inc, sort_keys=True, default=str) for inc in incidents)
        return hashlib.sha256(canonical.encode()).hexdigest()


def generate_incidents(
    services: list[str],
    topology: Any,
    output_dir: Path,
    n_train: int | None = None,
    n_val: int | None = None,
    n_test: int | None = None,
    seed: int | None = None,
) -> tuple[list[dict[str, Any]], Path]:
    """Generate and save incident scenarios (ground truth)."""
    generator = IncidentScenarioGenerator(services, topology, seed)
    incidents = generator.generate_incidents(n_train=n_train, n_val=n_val, n_test=n_test)
    path = generator.save_incidents(incidents, output_dir)
    return incidents, path