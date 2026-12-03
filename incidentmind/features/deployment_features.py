"""Stateless deployment feature extraction for IncidentMind feature engineering.

Computes deployment count, status breakdown, and duration statistics over the
trailing interval [target.end_ts - trailing_hours, target.end_ts) using records
from history_windows. No fitting or learning is performed.

Validation policy:
- deployment_id must be a non-empty string (whitespace-only rejected).
- timestamp must be a parseable ISO string.
- services must be a non-empty list of non-empty strings.
- status must be one of: "success", "failed", "rolled_back".
- duration_seconds must be an int (not bool), >= 1.
- Each record's services must contain its containing Window's service.
- Duplicate (service, deployment_id, timestamp) with identical status/duration: skipped.
- Duplicate (service, deployment_id, timestamp) with conflicting values: ValueError.
- Any violation raises ValueError before feature statistics are computed.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import TypedDict

import numpy as np

from incidentmind.features.windowing import Window

_VALID_STATUSES = frozenset({"success", "failed", "rolled_back"})


class _DeploymentEntry(TypedDict):
    status: str
    duration_seconds: int


def _parse_timestamp(ts_str: str) -> datetime:
    """Parse an ISO-format timestamp string to a naive UTC datetime.

    Timezone-aware timestamps are converted to UTC and stripped of tzinfo.
    Timezone-naive timestamps are returned as-is.
    """
    dt = datetime.fromisoformat(ts_str)
    if dt.tzinfo is not None:
        dt = dt.astimezone(UTC).replace(tzinfo=None)
    return dt


class DeploymentFeatureExtractor:
    """Stateless deployment feature extraction from trailing time windows.

    Computes deployment count, status breakdown, and duration statistics over
    [target.end_ts - trailing_hours, target.end_ts) using records from
    history_windows. No fitting or learning is performed.
    """

    def __init__(self, trailing_hours: int = 1) -> None:
        if not isinstance(trailing_hours, int) or isinstance(trailing_hours, bool):
            raise TypeError("trailing_hours must be an integer")
        if trailing_hours <= 0:
            raise ValueError("trailing_hours must be positive")
        self.trailing_hours = trailing_hours

    @property
    def feature_names(self) -> list[str]:
        """Return the 7 deployment feature names."""
        return [
            "deployment_count",
            "deployment_success_count",
            "deployment_failed_count",
            "deployment_rolled_back_count",
            "deployment_duration_mean",
            "deployment_duration_max",
            "deployment_duration_min",
        ]

    @property
    def n_features(self) -> int:
        """Return number of features (always 7)."""
        return len(self.feature_names)

    def transform(
        self,
        windows: list[Window],
        history_windows: list[Window] | None = None,
    ) -> np.ndarray:
        """Compute deployment features for each target window.

        Args:
            windows: Target windows to compute features for.
            history_windows: Source of deployment records. If None, uses `windows`.

        Returns:
            Dense numpy array of shape (len(windows), 7).
        """
        if history_windows is None:
            history_windows = windows

        if not windows:
            return np.zeros((0, self.n_features), dtype=float)

        index: dict[str, tuple[list[datetime], list[_DeploymentEntry]]] = {}
        dedupe_map: dict[tuple[str, str, datetime], tuple[str, int]] = {}
        self._build_index(history_windows, index, dedupe_map)

        rows: list[list[float]] = []
        trailing_delta = timedelta(hours=self.trailing_hours)
        for window in windows:
            trailing_start = window.end_ts - trailing_delta
            row: list[float] = self._stats_for_window(
                index, window.key.service, trailing_start, window.end_ts
            )
            rows.append(row)

        return np.array(rows, dtype=float)

    def _build_index(
        self,
        history_windows: list[Window],
        index: dict[str, tuple[list[datetime], list[_DeploymentEntry]]],
        dedupe_map: dict[tuple[str, str, datetime], tuple[str, int]],
    ) -> None:
        """Index deployment records by service with sorted timestamps.

        Validates record fields and service containment.
        Skips identical duplicates; raises ValueError on conflicting duplicates.
        """
        for hw in history_windows:
            for record in hw.deployments:
                deployment_id = self._get_deployment_id(record)
                ts = self._get_timestamp(record)
                services = self._get_services(record)
                status = self._get_status(record)
                duration = self._get_duration(record)

                service = hw.key.service
                if service not in services:
                    raise ValueError(
                        f"Deployment {deployment_id!r} does not include service "
                        f"{service!r} in its services list"
                    )

                dedupe_key = (service, deployment_id, ts)
                if dedupe_key in dedupe_map:
                    existing_status, existing_duration = dedupe_map[dedupe_key]
                    if (
                        existing_status != status
                        or existing_duration != duration
                    ):
                        raise ValueError(
                            f"Conflicting duplicate deployment {deployment_id!r} "
                            f"for service {service!r}: "
                            f"existing status={existing_status!r} "
                            f"duration={existing_duration!r}, "
                            f"new status={status!r} duration={duration!r}"
                        )
                    # Identical duplicate: skip
                    continue

                dedupe_map[dedupe_key] = (status, duration)
                if service not in index:
                    index[service] = ([], [])
                index[service][0].append(ts)
                index[service][1].append(
                    {
                        "status": status,
                        "duration_seconds": duration,
                    }
                )

        for service in index:
            timestamps, records = index[service]
            combined = sorted(zip(timestamps, records, strict=True), key=lambda pair: pair[0])
            timestamps_sorted = [p[0] for p in combined]
            records_sorted = [p[1] for p in combined]
            index[service] = (timestamps_sorted, records_sorted)

    def _stats_for_window(
        self,
        index: dict[str, tuple[list[datetime], list[_DeploymentEntry]]],
        service: str,
        start_ts: datetime,
        end_ts: datetime,
    ) -> list[float]:
        """Compute 7 deployment features for a single service window."""
        if service not in index:
            return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

        timestamps, records = index[service]
        lo = bisect_left(timestamps, start_ts)
        hi = bisect_left(timestamps, end_ts)
        window_records = records[lo:hi]

        if not window_records:
            return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

        count = len(window_records)
        success_count = sum(1 for r in window_records if r["status"] == "success")
        failed_count = sum(1 for r in window_records if r["status"] == "failed")
        rolled_back_count = sum(1 for r in window_records if r["status"] == "rolled_back")
        durations = [r["duration_seconds"] for r in window_records]

        return [
            float(count),
            float(success_count),
            float(failed_count),
            float(rolled_back_count),
            float(sum(durations) / len(durations)),
            float(max(durations)),
            float(min(durations)),
        ]

    def _get_deployment_id(self, record: Mapping[str, object]) -> str:
        did = record.get("deployment_id")
        if not isinstance(did, str):
            raise ValueError(
                f"Deployment deployment_id must be a string, got {type(did).__name__}"
            )
        if not did.strip():
            raise ValueError("Deployment deployment_id must not be empty or whitespace-only")
        return did

    def _get_timestamp(self, record: Mapping[str, object]) -> datetime:
        ts = record.get("timestamp")
        if not isinstance(ts, str):
            raise ValueError(
                f"Deployment timestamp must be a string, got {type(ts).__name__}"
            )
        return _parse_timestamp(ts)

    def _get_services(self, record: Mapping[str, object]) -> list[str]:
        services = record.get("services")
        if not isinstance(services, list) or not services:
            raise ValueError(
                f"Deployment services must be a non-empty list, got {type(services).__name__}"
            )
        for s in services:
            if not isinstance(s, str) or not s.strip():
                raise ValueError(
                    "Deployment services must be non-empty strings"
                )
        return services

    def _get_status(self, record: Mapping[str, object]) -> str:
        status = record.get("status")
        if status not in _VALID_STATUSES:
            raise ValueError(
                f"Deployment status must be one of {sorted(_VALID_STATUSES)}, "
                f"got {status!r}"
            )
        return status

    def _get_duration(self, record: Mapping[str, object]) -> int:
        duration = record.get("duration_seconds")
        if isinstance(duration, bool) or not isinstance(duration, int):
            raise ValueError(
                f"Deployment duration_seconds must be an int, "
                f"got {type(duration).__name__}"
            )
        if duration < 1:
            raise ValueError("Deployment duration_seconds must be >= 1")
        return duration
