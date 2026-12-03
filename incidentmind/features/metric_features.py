"""Stateless metric feature extraction for IncidentMind feature engineering.

Computes mean/std/min/max/count for each configured metric over the trailing
interval [target.end_ts - trailing_hours, target.end_ts) using records from
history_windows. No fitting or learning is performed.

Validation policy:
- Every record's timestamp must be a parseable ISO string.
- Every record's metric must be a string in settings.metric_names.
- Every record's value must be int or float (not bool) and finite.
- Every record's service must match its containing Window.key.service.
- Any violation raises ValueError before feature statistics are computed.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta

import numpy as np

from incidentmind.config import settings
from incidentmind.features.windowing import Window


def _parse_timestamp(ts_str: str) -> datetime:
    """Parse an ISO-format timestamp string to a naive UTC datetime.

    Timezone-aware timestamps are converted to UTC and stripped of tzinfo.
    Timezone-naive timestamps are returned as-is.
    """
    dt = datetime.fromisoformat(ts_str)
    if dt.tzinfo is not None:
        dt = dt.astimezone(UTC).replace(tzinfo=None)
    return dt


class MetricFeatureExtractor:
    """Stateless metric feature extraction from trailing time windows.

    Computes mean/std/min/max/count for each configured metric over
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
        """Return the 20 feature names: {metric}_{stat} pairs."""
        names: list[str] = []
        for metric in settings.metric_names:
            for stat in ("mean", "std", "min", "max", "count"):
                names.append(f"{metric}_{stat}")
        return names

    @property
    def n_features(self) -> int:
        """Return number of features (always 20)."""
        return len(self.feature_names)

    def transform(
        self,
        windows: list[Window],
        history_windows: list[Window] | None = None,
    ) -> np.ndarray:
        """Compute metric features for each target window.

        Args:
            windows: Target windows to compute features for.
            history_windows: Source of metric records. If None, uses `windows`.

        Returns:
            Dense numpy array of shape (len(windows), 20).
        """
        if history_windows is None:
            history_windows = windows

        if not windows:
            return np.zeros((0, self.n_features), dtype=float)

        index: dict[tuple[str, str], tuple[list[datetime], list[float]]] = {}
        self._build_index(history_windows, index)

        rows: list[list[float]] = []
        trailing_delta = timedelta(hours=self.trailing_hours)
        for window in windows:
            trailing_start = window.end_ts - trailing_delta
            row: list[float] = []
            for metric in settings.metric_names:
                values = self._values_in_range(
                    index, window.key.service, metric, trailing_start, window.end_ts
                )
                row.extend(self._stats(values))
            rows.append(row)

        return np.array(rows, dtype=float)

    def _build_index(
        self,
        history_windows: list[Window],
        index: dict[tuple[str, str], tuple[list[datetime], list[float]]],
    ) -> None:
        """Index records by (service, metric) with sorted timestamps.

        Validates service consistency and record field types.
        """
        for hw in history_windows:
            for record in hw.metrics:
                service = self._get_service(record)
                if service != hw.key.service:
                    raise ValueError(
                        f"Record service {service!r} does not match "
                        f"window service {hw.key.service!r}"
                    )
                metric = self._get_metric(record)
                ts = self._get_timestamp(record)
                value = self._get_value(record)
                key = (service, metric)
                if key not in index:
                    index[key] = ([], [])
                index[key][0].append(ts)
                index[key][1].append(value)

        for key in index:
            timestamps, values = index[key]
            combined = sorted(zip(timestamps, values, strict=True), key=lambda pair: pair[0])
            timestamps_sorted = [p[0] for p in combined]
            values_sorted = [p[1] for p in combined]
            index[key] = (timestamps_sorted, values_sorted)

    def _values_in_range(
        self,
        index: dict[tuple[str, str], tuple[list[datetime], list[float]]],
        service: str,
        metric: str,
        start_ts: datetime,
        end_ts: datetime,
    ) -> list[float]:
        """Return values for (service, metric) with timestamps in [start_ts, end_ts)."""
        key = (service, metric)
        if key not in index:
            return []
        timestamps, values = index[key]
        lo = bisect_left(timestamps, start_ts)
        hi = bisect_left(timestamps, end_ts)
        return values[lo:hi]

    def _stats(self, values: list[float]) -> list[float]:
        """Compute [mean, std(ddof=0), min, max, count] for a value list."""
        if not values:
            return [0.0, 0.0, 0.0, 0.0, 0.0]
        arr = np.asarray(values, dtype=float)
        return [
            float(np.mean(arr)),
            float(np.std(arr, ddof=0)),
            float(np.min(arr)),
            float(np.max(arr)),
            float(len(values)),
        ]

    def _get_service(self, record: Mapping[str, object]) -> str:
        service = record.get("service")
        if not isinstance(service, str):
            raise ValueError(
                f"Record service must be a string, got {type(service).__name__}"
            )
        return service

    def _get_metric(self, record: Mapping[str, object]) -> str:
        metric = record.get("metric")
        if not isinstance(metric, str):
            raise ValueError(
                f"Record metric must be a string, got {type(metric).__name__}"
            )
        if metric not in settings.metric_names:
            raise ValueError(
                f"Record metric {metric!r} is not in configured metric names"
            )
        return metric

    def _get_timestamp(self, record: Mapping[str, object]) -> datetime:
        ts = record.get("timestamp")
        if not isinstance(ts, str):
            raise ValueError(
                f"Record timestamp must be a string, got {type(ts).__name__}"
            )
        return _parse_timestamp(ts)

    def _get_value(self, record: Mapping[str, object]) -> float:
        value = record.get("value")
        if isinstance(value, bool):
            raise ValueError("Record value must be int or float, not bool")
        if not isinstance(value, (int, float)):
            raise ValueError(
                f"Record value must be int or float, got {type(value).__name__}"
            )
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError("Record value must be finite")
        return fval
