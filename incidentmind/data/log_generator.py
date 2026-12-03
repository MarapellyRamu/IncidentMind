"""Log generation with JSON schema validation."""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from jsonschema import validate

from incidentmind.config import settings

LOG_SCHEMA = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "required": ["timestamp", "level", "service", "message", "trace_id"],
    "properties": {
        "timestamp": {"type": "string", "format": "date-time"},
        "level": {"type": "string", "enum": ["INFO", "WARN", "ERROR"]},
        "service": {"type": "string", "minLength": 1},
        "message": {"type": "string", "minLength": 1},
        "trace_id": {"type": "string", "minLength": 1},
        "span_id": {"type": "string"},
        "metadata": {"type": "object"},
    },
}


LOG_TEMPLATES = {
    "api-gateway": [
        "GET /api/v1/{endpoint} - {status} - {latency}ms",
        "POST /api/v1/{endpoint} - {status} - {latency}ms",
        "Rate limit check for client {client_id}",
        "Request validation failed: {field}",
        "Upstream timeout calling {service}",
    ],
    "auth-service": [
        "Token validation for user {user_id}: {result}",
        "Login attempt for user {user_id}: {result}",
        "JWT token issued for user {user_id}",
        "Token refresh for user {user_id}: {result}",
        "Permission check: user {user_id} accessing {resource}: {result}",
    ],
    "payment-service": [
        "Processing payment {payment_id} for amount {amount} {currency}",
        "Payment {payment_id} {status}: {gateway_response}",
        "Card validation for {payment_id}: {result}",
        "Refund initiated for payment {payment_id}",
        "Webhook received from {gateway}: {event_type}",
    ],
    "inventory-service": [
        "Stock check for product {product_id}: {quantity} available",
        "Reserved {quantity} units of product {product_id} for order {order_id}",
        "Released reservation for order {order_id}",
        "Low stock alert: product {product_id} has {quantity} remaining",
        "Inventory sync completed for {count} products",
    ],
    "notification-service": [
        "Sending email to {recipient}: {template}",
        "Sending SMS to {recipient}: {template}",
        "Push notification sent to user {user_id}: {template}",
        "Notification delivery {status} for {notification_id}",
        "Template {template} rendered for {channel}",
    ],
}

LEVEL_TEMPLATES = {
    "INFO": ["Request completed", "Operation successful", "Cache hit", "Connection established"],
    "WARN": ["Slow query detected", "Retry attempt {attempt}", "Rate limit approaching", "Deprecated API used"],
    "ERROR": ["Connection timeout", "Database error: {error}", "Validation failed", "Upstream service unavailable"],
}


class LogGenerator:
    """Generates structured JSON logs for microservices."""

    def __init__(self, services: list[str], seed: int | None = None):
        self.services = services
        self.rng = np.random.default_rng(seed or settings.random_seed)
        self.trace_counter = 0

    def _new_trace_id(self) -> str:
        self.trace_counter += 1
        return f"trace-{self.trace_counter:08d}-{self.rng.integers(10000, 99999)}"

    def _generate_message(self, service: str, level: str) -> str:
        """Generate a log message for a service and level."""
        templates: list[str] = LOG_TEMPLATES.get(service, LOG_TEMPLATES["api-gateway"])
        base_template = self.rng.choice(templates)

        # Fill in template variables
        replacements: dict[str, Any] = {
            "endpoint": str(self.rng.choice(["users", "orders", "products", "payments", "health"])),
            "status": str(self.rng.choice(["200", "201", "400", "401", "404", "500", "503"])),
            "latency": str(self.rng.integers(10, 5000)),
            "client_id": f"client-{self.rng.integers(1000, 9999)}",
            "field": str(self.rng.choice(["email", "password", "token", "amount", "product_id"])),
            "service": str(self.rng.choice(self.services)),
            "user_id": f"user-{self.rng.integers(10000, 99999)}",
            "result": str(self.rng.choice(["success", "failed", "expired", "invalid"])),
            "resource": str(self.rng.choice(["orders", "payments", "profile", "settings"])),
            "payment_id": f"pay-{self.rng.integers(100000, 999999)}",
            "amount": f"{self.rng.integers(100, 10000) / 100:.2f}",
            "currency": str(self.rng.choice(["USD", "EUR", "GBP"])),
            "gateway_response": str(self.rng.choice(["approved", "declined", "pending", "error"])),
            "product_id": f"prod-{self.rng.integers(1000, 9999)}",
            "quantity": str(self.rng.integers(1, 100)),
            "order_id": f"ord-{self.rng.integers(100000, 999999)}",
            "count": str(self.rng.integers(10, 1000)),
            "recipient": f"user{self.rng.integers(1000, 9999)}@example.com",
            "template": str(self.rng.choice(["welcome", "order_confirmation", "payment_receipt", "alert"])),
            "channel": str(self.rng.choice(["email", "sms", "push"])),
            "notification_id": f"notif-{self.rng.integers(100000, 999999)}",
            "attempt": str(self.rng.integers(1, 4)),
            "error": str(self.rng.choice(["connection refused", "timeout", "deadlock", "constraint violation"])),
        }

        message = base_template
        for key, value in replacements.items():
            message = message.replace(f"{{{key}}}", str(value))

        # Add level-specific suffix occasionally
        if self.rng.random() < 0.3:
            level_suffix: str = str(self.rng.choice(LEVEL_TEMPLATES[level]))
            for key, value in replacements.items():
                level_suffix = level_suffix.replace(f"{{{key}}}", str(value))
            message = f"{message} | {level_suffix}"

        return message  # type: ignore[no-any-return]

    def generate_log_entry(self, timestamp: np.datetime64, service: str) -> dict[str, Any]:
        """Generate a single log entry."""
        level = self.rng.choice(settings.log_levels, p=settings.log_level_weights)
        return {
            "timestamp": np.datetime64(timestamp, "ms").astype(str),
            "level": level,
            "service": service,
            "message": self._generate_message(service, level),
            "trace_id": self._new_trace_id(),
            "span_id": f"span-{self.rng.integers(100000, 999999)}",
            "metadata": {
                "hostname": f"{service}-{self.rng.integers(1, 4)}",
                "pid": self.rng.integers(1000, 99999),
            },
        }

    def generate_logs(
        self,
        n_logs: int | None = None,
        days: int | None = None,
        interval_seconds: int = 1,
    ) -> list[dict[str, Any]]:
        """Generate multiple log entries over a time range."""
        n_logs = n_logs or int(self.rng.integers(settings.n_logs_min, settings.n_logs_max + 1))
        days = days or settings.days_of_data

        start_time = np.datetime64("2024-01-01T00:00:00")
        end_time = start_time + np.timedelta64(days, "D")
        total_seconds = int((end_time - start_time) / np.timedelta64(1, "s"))

        logs = []
        for _ in range(n_logs):
            timestamp = start_time + np.timedelta64(int(self.rng.integers(0, total_seconds)), "s")
            service = self.rng.choice(self.services)
            log_entry = self.generate_log_entry(timestamp, service)
            validate(instance=log_entry, schema=LOG_SCHEMA)
            logs.append(log_entry)

        # Sort by timestamp
        logs.sort(key=lambda x: x["timestamp"])
        return logs

    def save_logs(self, logs: list[dict[str, Any]], output_dir: Path) -> Path:
        """Save logs to JSONL file."""
        path = output_dir / "logs.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as f:
            for log in logs:
                f.write(json.dumps(log, default=str) + "\n")
        return path

    def checksum(self, logs: list[dict[str, Any]]) -> str:
        """Compute SHA256 of canonical JSONL representation."""
        canonical = "\n".join(json.dumps(log, sort_keys=True, default=str) for log in logs)
        return hashlib.sha256(canonical.encode()).hexdigest()


def generate_logs(
    services: list[str],
    output_dir: Path,
    n_logs: int | None = None,
    seed: int | None = None,
) -> tuple[list[dict[str, Any]], Path]:
    """Generate and save logs."""
    generator = LogGenerator(services, seed)
    logs = generator.generate_logs(n_logs=n_logs)
    path = generator.save_logs(logs, output_dir)
    return logs, path