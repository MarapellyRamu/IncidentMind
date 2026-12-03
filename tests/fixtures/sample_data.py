"""Reusable sample data fixtures for fast unit tests."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def create_sample_topology() -> dict[str, Any]:
    """Create a minimal valid topology for testing."""
    return {
        "services": [
            {"id": "api-gateway", "name": "API Gateway", "type": "gateway"},
            {"id": "auth-service", "name": "Auth Service", "type": "service"},
            {"id": "payment-service", "name": "Payment Service", "type": "service"},
        ],
        "dependencies": [
            {"source": "api-gateway", "target": "auth-service", "type": "DEPENDS_ON"},
            {"source": "api-gateway", "target": "payment-service", "type": "DEPENDS_ON"},
            {"source": "payment-service", "target": "auth-service", "type": "CALLS"},
        ],
        "metadata": {
            "generated_at": "2024-01-01T00:00:00",
            "seed": 42,
            "n_services": 3,
            "n_dependencies": 3,
        },
    }


def create_sample_logs(n: int = 10) -> list[dict[str, Any]]:
    """Create sample log entries for testing."""
    logs = []
    base_time = np.datetime64("2024-01-01T00:00:00")
    services = ["api-gateway", "auth-service", "payment-service"]
    levels = ["INFO", "WARN", "ERROR"]

    for i in range(n):
        logs.append({
            "timestamp": (base_time + np.timedelta64(i * 60, "s")).astype(str),
            "level": levels[i % 3],
            "service": services[i % 3],
            "message": f"Test log message {i}",
            "trace_id": f"trace-{i:08d}-12345",
            "span_id": f"span-{i:06d}",
            "metadata": {"hostname": f"{services[i % 3]}-1", "pid": 12345},
        })
    return logs


def create_sample_metrics(n_services: int = 3, n_timestamps: int = 10) -> pd.DataFrame:
    """Create sample metrics DataFrame for testing."""
    services = ["api-gateway", "auth-service", "payment-service"][:n_services]
    metrics = ["latency_p99", "error_rate", "cpu_usage", "memory_usage"]
    base_time = np.datetime64("2024-01-01T00:00:00")

    records = []
    for i in range(n_timestamps):
        ts = base_time + np.timedelta64(i * 60, "s")
        for svc in services:
            for metric in metrics:
                if metric == "latency_p99":
                    value, unit = 100.0 + i * 10, "ms"
                elif metric == "error_rate":
                    value, unit = 0.01, "%"
                elif metric == "cpu_usage":
                    value, unit = 30.0, "%"
                else:
                    value, unit = 40.0, "%"
                records.append({
                    "timestamp": np.datetime64(ts, "ms").astype(str),
                    "service": svc,
                    "metric": metric,
                    "value": value,
                    "unit": unit,
                })
    return pd.DataFrame(records)


def create_sample_deployments(n: int = 5) -> list[dict[str, Any]]:
    """Create sample deployment events for testing."""
    deployments = []
    base_time = np.datetime64("2024-01-01T00:00:00")
    services = ["api-gateway", "auth-service", "payment-service"]
    statuses = ["success", "failed", "rolled_back"]

    for i in range(n):
        deployments.append({
            "deployment_id": f"deploy-{i:04d}",
            "timestamp": (base_time + np.timedelta64(i * 3600, "s")).astype(str),
            "version": f"v1.{i}.0",
            "services": [services[i % 3]],
            "status": statuses[i % 3],
            "duration_seconds": 120 + i * 10,
            "triggered_by": "ci-pipeline",
            "metadata": {"commit_sha": f"abc{i:06x}", "environment": "production"},
        })
    return deployments


def create_sample_runbooks(n: int = 5) -> list[dict[str, Any]]:
    """Create sample runbooks for testing."""
    runbooks = []
    services = ["api-gateway", "auth-service", "payment-service"]
    sections = {
        "symptoms": ["High latency", "Error rate spike"],
        "causes": ["Upstream failure", "Resource exhaustion"],
        "remediation": ["Check upstream", "Scale service"],
    }

    for i in range(n):
        svc = services[i % 3]
        runbooks.append({
            "runbook_id": f"rb-{i+1:03d}",
            "title": f"Test Runbook for {svc}",
            "service": svc,
            "sections": sections,
            "tags": ["latency", "errors"],
            "last_updated": "2024-01-01T00:00:00",
        })
    return runbooks


def create_sample_incidents(n: int = 5) -> list[dict[str, Any]]:
    """Create sample incidents for testing."""
    incidents = []
    services = ["api-gateway", "auth-service", "payment-service"]
    types = ["deployment", "config", "dependency", "resource", "code"]
    splits = ["train", "val", "test"]
    severities = ["low", "medium", "high", "critical"]
    base_time = np.datetime64("2024-01-01T00:00:00")

    for i in range(n):
        incidents.append({
            "incident_id": f"inc-{i:04d}",
            "timestamp": (base_time + np.timedelta64(i * 3600, "s")).astype(str),
            "root_cause_service": services[i % 3],
            "root_cause_type": types[i % 5],
            "description": f"Test incident {i} caused by {types[i % 5]}",
            "affected_services": [services[i % 3]],
            "split": splits[i % 3],
            "severity": severities[i % 4],
            "duration_minutes": 30 + i * 10,
            "metadata": {"generated_by": "test", "seed": 42},
        })
    return incidents


def write_jsonl(data: list[dict[str, Any]], path: Path) -> None:
    """Write list of dicts to JSONL file."""
    import json
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for item in data:
            f.write(json.dumps(item, default=str) + "\n")


def write_json(data: dict[str, Any], path: Path) -> None:
    """Write dict to JSON file."""
    import json
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str))