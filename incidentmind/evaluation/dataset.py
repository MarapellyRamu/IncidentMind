"""Ground truth dataset loading for Phase 5 evaluation.

Reads data/ground_truth/incidents.jsonl. This is the ONLY module that
accesses ground truth labels. All other pipeline components must never
see these labels.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypedDict

from incidentmind.config import settings


class GroundTruthIncident(TypedDict, total=True):
    incident_id: str
    timestamp: str
    root_cause_service: str
    root_cause_type: str
    description: str
    affected_services: list[str]
    split: str
    severity: str
    duration_minutes: int
    metadata: dict[str, Any]


_REQUIRED_FIELDS = (
    "incident_id",
    "timestamp",
    "root_cause_service",
    "root_cause_type",
    "description",
    "affected_services",
    "split",
    "severity",
    "duration_minutes",
    "metadata",
)
_VALID_SPLITS = {"train", "val", "test"}
_VALID_ROOT_CAUSE_TYPES = {"deployment", "config", "dependency", "resource", "code"}
_VALID_SEVERITIES = {"low", "medium", "high", "critical"}


def _parse_timestamp(ts_str: str, line_no: int) -> datetime:
    """Parse an ISO-8601 datetime string.

    - ts_str must be a str (non-str raises ValueError)
    - Date-only values (e.g. "2024-01-01") are rejected; a time component is required
    - Naive timestamps are interpreted as UTC
    - Timezone-aware timestamps are converted to UTC via astimezone() —
      never replace(tzinfo=...), which would silently overwrite offsets
    - Invalid timestamps raise ValueError with line number
    """
    if not isinstance(ts_str, str):
        raise ValueError(f"line {line_no}: timestamp must be a string, got {type(ts_str).__name__}")

    # Explicitly require a time component: reject date-only strings like "2024-01-01"
    if "T" not in ts_str and " " not in ts_str:
        raise ValueError(f"line {line_no}: timestamp must include a time component: {ts_str!r}")

    try:
        dt = datetime.fromisoformat(ts_str)
    except ValueError as exc:
        raise ValueError(f"line {line_no}: invalid ISO-8601 timestamp: {ts_str!r}") from exc

    if not isinstance(dt, datetime):
        raise ValueError(f"line {line_no}: timestamp must be a datetime, not a date: {ts_str!r}")

    if dt.tzinfo is not None:
        dt = dt.astimezone(UTC).replace(tzinfo=None)
    return dt


def _validate_incident(incident: dict[str, Any], line_no: int) -> None:
    prefix = f"line {line_no}"

    for field in _REQUIRED_FIELDS:
        if field not in incident or incident[field] is None:
            raise ValueError(f"{prefix}: missing required field: {field}")

    incident_id = incident["incident_id"]
    if not isinstance(incident_id, str) or not incident_id:
        raise ValueError(f"{prefix}: incident_id must be a non-empty string")

    timestamp = incident["timestamp"]
    _parse_timestamp(timestamp, line_no)

    root_cause_service = incident["root_cause_service"]
    if not isinstance(root_cause_service, str) or not root_cause_service:
        raise ValueError(f"{prefix}: root_cause_service must be a non-empty string")

    root_cause_type = incident["root_cause_type"]
    if not isinstance(root_cause_type, str):
        raise ValueError(
            f"{prefix}: root_cause_type must be a string, got {type(root_cause_type).__name__}"
        )
    if root_cause_type not in _VALID_ROOT_CAUSE_TYPES:
        raise ValueError(
            f"{prefix}: root_cause_type must be one of {_VALID_ROOT_CAUSE_TYPES}, "
            f"got {root_cause_type!r}"
        )

    description = incident["description"]
    if not isinstance(description, str):
        raise ValueError(f"{prefix}: description must be a string")

    affected_services = incident["affected_services"]
    if not isinstance(affected_services, list):
        raise ValueError(f"{prefix}: affected_services must be a list")
    for i, svc in enumerate(affected_services):
        if not isinstance(svc, str) or not svc:
            raise ValueError(
                f"{prefix}: affected_services[{i}] must be a non-empty string"
            )

    split = incident["split"]
    if not isinstance(split, str):
        raise ValueError(f"{prefix}: split must be a string, got {type(split).__name__}")
    if split not in _VALID_SPLITS:
        raise ValueError(f"{prefix}: split must be one of {_VALID_SPLITS}, got {split!r}")

    severity = incident["severity"]
    if not isinstance(severity, str):
        raise ValueError(
            f"{prefix}: severity must be a string, got {type(severity).__name__}"
        )
    if severity not in _VALID_SEVERITIES:
        raise ValueError(
            f"{prefix}: severity must be one of {_VALID_SEVERITIES}, got {severity!r}"
        )

    duration_minutes = incident["duration_minutes"]
    if isinstance(duration_minutes, bool) or not isinstance(duration_minutes, int):
        raise ValueError(f"{prefix}: duration_minutes must be an integer")
    if duration_minutes < 0:
        raise ValueError(f"{prefix}: duration_minutes must be non-negative")

    metadata = incident["metadata"]
    if not isinstance(metadata, dict):
        raise ValueError(f"{prefix}: metadata must be a dict")


def load_ground_truth(path: Path | None = None) -> list[GroundTruthIncident]:
    """Load all ground truth incidents from JSONL with validation.

    Default path uses settings.data_dir / ground_truth / incidents.jsonl.
    Rejects duplicate incident_ids.
    """
    if path is None:
        path = settings.data_dir / "ground_truth" / "incidents.jsonl"
    incidents: list[GroundTruthIncident] = []
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                incident = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"line {line_no}: invalid JSON: {exc}") from exc
            if not isinstance(incident, dict):
                raise ValueError(
                    f"line {line_no}: expected JSON object, got {type(incident).__name__}"
                )
            _validate_incident(incident, line_no)

            inc_id = incident["incident_id"]
            if inc_id in seen_ids:
                raise ValueError(f"line {line_no}: duplicate incident_id: {inc_id}")
            seen_ids.add(inc_id)

            incidents.append(incident)  # type: ignore[arg-type]
    return incidents


def filter_by_split(
    incidents: list[GroundTruthIncident], split: str
) -> list[GroundTruthIncident]:
    """Return incidents for a given split ('train', 'val', or 'test')."""
    if not isinstance(split, str):
        raise ValueError(f"split must be a string, got {type(split).__name__}")
    if split not in _VALID_SPLITS:
        raise ValueError(f"split must be one of {_VALID_SPLITS}, got {split!r}")
    return [inc for inc in incidents if inc.get("split") == split]
