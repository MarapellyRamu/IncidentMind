"""Runbook generation with JSON schema validation."""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from jsonschema import validate

from incidentmind.config import settings

RUNBOOK_SCHEMA = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "required": ["runbook_id", "title", "service", "sections"],
    "properties": {
        "runbook_id": {"type": "string", "minLength": 1},
        "title": {"type": "string", "minLength": 1},
        "service": {"type": "string", "minLength": 1},
        "sections": {
            "type": "object",
            "required": ["symptoms", "causes", "remediation"],
            "properties": {
                "symptoms": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                "causes": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                "remediation": {"type": "array", "items": {"type": "string"}, "minItems": 1},
            },
        },
        "tags": {"type": "array", "items": {"type": "string"}},
        "last_updated": {"type": "string", "format": "date-time"},
    },
}


RUNBOOK_TEMPLATES = {
    "api-gateway": {
        "titles": [
            "High Latency on API Gateway",
            "API Gateway Returning 5xx Errors",
            "Rate Limiting Issues",
            "Upstream Timeout Errors",
            "Request Validation Failures",
        ],
        "symptoms": [
            "Increased p99 latency above 2000ms",
            "Elevated 502/503/504 error rates",
            "Clients receiving rate limit responses (429)",
            "Upstream service timeouts in logs",
            "Request validation errors spiking",
        ],
        "causes": [
            "Upstream service degradation or outage",
            "Rate limiter misconfiguration",
            "Insufficient gateway capacity (CPU/memory)",
            "Network issues between gateway and services",
            "Malformed client requests overwhelming validation",
        ],
        "remediation": [
            "Check upstream service health dashboards",
            "Review and adjust rate limit thresholds",
            "Scale gateway horizontally or vertically",
            "Investigate network connectivity and DNS",
            "Analyze request patterns for anomalies",
        ],
    },
    "auth-service": {
        "titles": [
            "Authentication Service Unavailable",
            "Token Validation Failures",
            "Login Latency Spike",
            "Permission Denied Errors",
            "JWT Signature Verification Errors",
        ],
        "symptoms": [
            "Auth service returning 500/503 errors",
            "Token validation failing for valid tokens",
            "Login requests taking >5 seconds",
            "Increased 403 Forbidden responses",
            "JWT verification errors in logs",
        ],
        "causes": [
            "Auth database connection pool exhaustion",
            "Expired or rotated signing keys not propagated",
            "High login attempt volume (brute force)",
            "Cache layer (Redis) unavailable",
            "Recent auth service deployment with regression",
        ],
        "remediation": [
            "Check auth database connections and pool settings",
            "Verify key rotation completed across all instances",
            "Implement rate limiting on login endpoints",
            "Restart or failover cache layer",
            "Rollback recent auth service deployment",
        ],
    },
    "payment-service": {
        "titles": [
            "Payment Processing Failures",
            "Payment Gateway Timeout",
            "Refund Processing Errors",
            "Webhook Processing Failures",
            "Duplicate Charge Detection",
        ],
        "symptoms": [
            "Payment success rate dropping below 99%",
            "Gateway API timeouts increasing",
            "Refunds stuck in pending state",
            "Webhook delivery failures from gateway",
            "Duplicate charge alerts from customers",
        ],
        "causes": [
            "Payment gateway API degradation",
            "Network issues to payment provider",
            "Idempotency key collision or bug",
            "Webhook endpoint returning errors",
            "Currency conversion service issues",
        ],
        "remediation": [
            "Check payment gateway status page",
            "Verify network connectivity to gateway",
            "Review idempotency key generation logic",
            "Check webhook endpoint health and retry queue",
            "Validate currency service availability",
        ],
    },
    "inventory-service": {
        "titles": [
            "Inventory Service High Latency",
            "Stock Reservation Failures",
            "Low Stock Alerts Not Firing",
            "Inventory Sync Stalled",
            "Product Data Inconsistency",
        ],
        "symptoms": [
            "Stock check p99 latency > 1000ms",
            "Reservation requests timing out",
            "Low stock alerts not triggering",
            "Inventory sync job not completing",
            "Mismatch between DB and cache stock levels",
        ],
        "causes": [
            "Database index fragmentation or missing indexes",
            "Long-running transactions locking stock tables",
            "Alert threshold misconfiguration",
            "Sync job deadlock or resource contention",
            "Cache invalidation race condition",
        ],
        "remediation": [
            "Analyze slow queries and add indexes",
            "Review transaction isolation levels",
            "Verify alert rules and thresholds",
            "Restart sync job, check for deadlocks",
            "Force cache refresh, review invalidation logic",
        ],
    },
    "notification-service": {
        "titles": [
            "Notification Delivery Failures",
            "Email/SMS Queue Backlog",
            "Template Rendering Errors",
            "Provider API Rate Limited",
            "Notification Latency Spike",
        ],
        "symptoms": [
            "Delivery success rate dropping",
            "Queue depth growing beyond threshold",
            "Template errors in logs",
            "Provider (SendGrid/Twilio) returning 429",
            "End-to-end notification latency > 60s",
        ],
        "causes": [
            "Email/SMS provider API issues",
            "Invalid template syntax after deployment",
            "Provider rate limits exceeded",
            "Worker pool exhausted",
            "Queue processing stalled",
        ],
        "remediation": [
            "Check provider status and rate limits",
            "Validate templates in staging before deploy",
            "Implement provider fallback or backoff",
            "Scale notification workers",
            "Clear stuck queue messages, restart workers",
        ],
    },
}


class RunbookGenerator:
    """Generates Markdown runbooks for services."""

    def __init__(self, services: list[str], seed: int | None = None):
        self.services = services
        self.rng = np.random.default_rng(seed or settings.random_seed)

    def generate_runbook(self, service: str, runbook_id: str) -> dict[str, Any]:
        """Generate a single runbook for a service."""
        template = RUNBOOK_TEMPLATES.get(service, RUNBOOK_TEMPLATES["api-gateway"])

        title = self.rng.choice(template["titles"])
        n_symptoms = self.rng.integers(3, 6)
        n_causes = self.rng.integers(3, 6)
        n_remediation = self.rng.integers(3, 6)

        symptoms = self.rng.choice(template["symptoms"], size=n_symptoms, replace=False).tolist()
        causes = self.rng.choice(template["causes"], size=n_causes, replace=False).tolist()
        remediation = self.rng.choice(template["remediation"], size=n_remediation, replace=False).tolist()

        tags = self.rng.choice(
            ["latency", "errors", "availability", "capacity", "configuration", "network", "deployment"],
            size=self.rng.integers(2, 5),
            replace=False,
        ).tolist()

        return {
            "runbook_id": runbook_id,
            "title": title,
            "service": service,
            "sections": {
                "symptoms": symptoms,
                "causes": causes,
                "remediation": remediation,
            },
            "tags": tags,
            "last_updated": np.datetime64("2024-01-01T00:00:00", "s").astype(str),
        }

    def generate_runbooks(self, n_runbooks: int | None = None) -> list[dict[str, Any]]:
        """Generate multiple runbooks distributed across services."""
        n_runbooks = n_runbooks or settings.n_runbooks

        # Distribute runbooks across services
        runbooks_per_service = max(1, n_runbooks // len(self.services))
        extra = n_runbooks % len(self.services)

        runbooks = []
        runbook_counter = 0

        for i, service in enumerate(self.services):
            count = runbooks_per_service + (1 if i < extra else 0)
            for _ in range(count):
                runbook_counter += 1
                runbook_id = f"rb-{runbook_counter:03d}"
                runbook = self.generate_runbook(service, runbook_id)
                validate(instance=runbook, schema=RUNBOOK_SCHEMA)
                runbooks.append(runbook)

        # Shuffle
        self.rng.shuffle(runbooks)
        return runbooks

    def to_markdown(self, runbook: dict[str, Any]) -> str:
        """Convert runbook to Markdown format."""
        lines = [
            f"# {runbook['title']}",
            f"**Runbook ID**: {runbook['runbook_id']}",
            f"**Service**: {runbook['service']}",
            f"**Tags**: {', '.join(runbook['tags'])}",
            f"**Last Updated**: {runbook['last_updated']}",
            "",
            "## Symptoms",
            "",
        ]
        for s in runbook["sections"]["symptoms"]:
            lines.append(f"- {s}")

        lines.extend(["", "## Causes", ""])
        for c in runbook["sections"]["causes"]:
            lines.append(f"- {c}")

        lines.extend(["", "## Remediation", ""])
        for r in runbook["sections"]["remediation"]:
            lines.append(f"- {r}")

        return "\n".join(lines)

    def save_runbooks(self, runbooks: list[dict[str, Any]], output_dir: Path) -> list[Path]:
        """Save runbooks as Markdown files."""
        output_dir.mkdir(parents=True, exist_ok=True)
        paths = []
        for rb in runbooks:
            path = output_dir / f"{rb['runbook_id']}.md"
            path.write_text(self.to_markdown(rb))
            paths.append(path)
        return paths

    def checksum(self, runbooks: list[dict[str, Any]]) -> str:
        """Compute SHA256 of canonical representation."""
        canonical = json.dumps(runbooks, sort_keys=True, default=str)
        return hashlib.sha256(canonical.encode()).hexdigest()


def generate_runbooks(
    services: list[str],
    output_dir: Path,
    n_runbooks: int | None = None,
    seed: int | None = None,
) -> tuple[list[dict[str, Any]], list[Path]]:
    """Generate and save runbooks."""
    generator = RunbookGenerator(services, seed)
    runbooks = generator.generate_runbooks(n_runbooks=n_runbooks)
    paths = generator.save_runbooks(runbooks, output_dir)
    return runbooks, paths