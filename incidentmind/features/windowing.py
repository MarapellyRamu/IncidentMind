"""Time-windowing utilities for IncidentMind feature engineering."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from itertools import chain
from typing import TypedDict


class LogRecord(TypedDict):
    timestamp: str
    service: str
    message: str


class MetricRecord(TypedDict):
    timestamp: str
    service: str


class DeploymentRecord(TypedDict):
    timestamp: str
    services: list[str]


@dataclass(frozen=True)
class WindowKey:
    start_iso: str
    service: str


@dataclass(frozen=True)
class Window:
    key: WindowKey
    start_ts: datetime
    end_ts: datetime
    logs: list[str]
    metrics: list[Mapping[str, object]]
    deployments: list[Mapping[str, object]]


def _parse_timestamp(ts_str: str) -> datetime:
    """Parse an ISO-format timestamp string to a naive UTC datetime.

    Timezone-aware timestamps are converted to UTC and stripped of tzinfo.
    Timezone-naive timestamps are returned as-is.
    """
    dt = datetime.fromisoformat(ts_str)
    if dt.tzinfo is not None:
        dt = dt.astimezone(UTC).replace(tzinfo=None)
    return dt


def _check_timestamp_consistency(
    records: list[LogRecord | MetricRecord | DeploymentRecord]
) -> None:
    """Raise ValueError if records mix timezone-aware and naive timestamps."""
    saw_aware = False
    saw_naive = False
    for record in records:
        dt = datetime.fromisoformat(record["timestamp"])
        if dt.tzinfo is not None:
            saw_aware = True
        else:
            saw_naive = True
        if saw_aware and saw_naive:
            raise ValueError(
                "Mixed timezone-aware and timezone-naive timestamps are not supported"
            )


def compute_global_timeline(
    logs: list[LogRecord],
    metrics: list[MetricRecord],
    deployments: list[DeploymentRecord],
) -> tuple[datetime, datetime]:
    """Return (global_min, global_max) across all three data sources.

    All timestamps are normalized to naive UTC. Raises ValueError if timestamps
    are mixed aware/naive or if no timestamps exist.
    """
    all_records: list[LogRecord | MetricRecord | DeploymentRecord] = list(
        chain(logs, metrics, deployments)
    )
    _check_timestamp_consistency(all_records)

    timestamps: list[datetime] = []
    for record in all_records:
        timestamps.append(_parse_timestamp(record["timestamp"]))

    if not timestamps:
        raise ValueError("No timestamps found in any data source")

    return min(timestamps), max(timestamps)


def _floor_to_5min(ts: datetime) -> datetime:
    """Floor a datetime to the nearest 5-minute boundary."""
    minutes = ts.minute - (ts.minute % 5)
    return ts.replace(minute=minutes, second=0, microsecond=0)


def make_5min_windows(
    logs: list[LogRecord],
    metrics: list[MetricRecord],
    deployments: list[DeploymentRecord],
    services: list[str],
) -> list[Window]:
    """Group all operational records into 5-minute service-level windows.

    Each record is assigned to exactly one window: the 5-minute interval
    [floor_to_5min(ts), floor_to_5min(ts) + 5min) that contains its timestamp.
    No record can appear in a window whose start_ts > ts or end_ts <= ts.

    Each deployment is assigned to every service listed in its `services` field.

    The final partial window is included if global_max does not align to a
    5-minute boundary.

    Returns all windows across all services, including empty ones (no records).
    """
    global_min, global_max = compute_global_timeline(logs, metrics, deployments)

    # Build window start times from floored global_min to global_max, stepping by 5 minutes
    window_starts: list[datetime] = []
    current = _floor_to_5min(global_min)
    while current <= global_max:
        window_starts.append(current)
        current += timedelta(minutes=5)

    # Initialize empty windows for every (window_start, service) combination
    windows_by_key: dict[WindowKey, Window] = {}
    for start in window_starts:
        for service in services:
            key = WindowKey(start_iso=start.isoformat(), service=service)
            windows_by_key[key] = Window(
                key=key,
                start_ts=start,
                end_ts=start + timedelta(minutes=5),
                logs=[],
                metrics=[],
                deployments=[],
            )

    # Assign logs to windows: exactly one window per log
    for log_record in logs:
        ts = _parse_timestamp(log_record["timestamp"])
        service = log_record["service"]
        window_start = _floor_to_5min(ts)
        key = WindowKey(start_iso=window_start.isoformat(), service=service)
        if key in windows_by_key:
            windows_by_key[key].logs.append(log_record["message"])

    # Assign metrics to windows: exactly one window per metric record
    for metric_record in metrics:
        ts = _parse_timestamp(metric_record["timestamp"])
        service = metric_record["service"]
        window_start = _floor_to_5min(ts)
        key = WindowKey(start_iso=window_start.isoformat(), service=service)
        if key in windows_by_key:
            windows_by_key[key].metrics.append(metric_record)

    # Assign deployments to windows: one per service in deployment's services list
    for deployment_record in deployments:
        ts = _parse_timestamp(deployment_record["timestamp"])
        for service in deployment_record["services"]:
            window_start = _floor_to_5min(ts)
            key = WindowKey(start_iso=window_start.isoformat(), service=service)
            if key in windows_by_key:
                windows_by_key[key].deployments.append(deployment_record)

    return list(windows_by_key.values())


def chronological_split(
    windows: list[Window],
    train_pct: float = 0.5,
    val_pct: float = 0.25,
) -> tuple[list[Window], list[Window], list[Window]]:
    """Split windows chronologically into train/validation/test.

    Splits are based on unique window start timestamps (as datetime values),
    with identical boundaries applied to all services. Train gets the earliest
    train_pct fraction, validation gets the next val_pct fraction, and test
    gets the remainder.

    Raises ValueError if train_pct or val_pct is non-positive, non-finite,
    or if train_pct + val_pct >= 1.0 (no data would remain for test).
    """
    if not math.isfinite(train_pct) or not math.isfinite(val_pct):
        raise ValueError("train_pct and val_pct must be finite numbers")
    if train_pct <= 0 or val_pct <= 0:
        raise ValueError("train_pct and val_pct must be positive")
    if train_pct + val_pct >= 1.0:
        raise ValueError("train_pct + val_pct must be less than 1.0 so test data remains")

    # Sort unique window start timestamps using datetime values, not ISO strings
    unique_starts = sorted({w.start_ts for w in windows})
    n = len(unique_starts)

    train_end = int(n * train_pct)
    val_end = train_end + int(n * val_pct)

    train_starts = set(unique_starts[:train_end])
    val_starts = set(unique_starts[train_end:val_end])
    test_starts = set(unique_starts[val_end:])

    train_windows = [w for w in windows if w.start_ts in train_starts]
    val_windows = [w for w in windows if w.start_ts in val_starts]
    test_windows = [w for w in windows if w.start_ts in test_starts]

    return train_windows, val_windows, test_windows
