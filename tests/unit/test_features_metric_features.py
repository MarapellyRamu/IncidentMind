"""Unit tests for stateless metric feature extraction."""

from collections.abc import Mapping
from datetime import datetime, timedelta

import numpy as np
import pytest

from incidentmind.config import settings
from incidentmind.features.metric_features import MetricFeatureExtractor
from incidentmind.features.windowing import Window, WindowKey


def _make_record(
    timestamp: str,
    service: str,
    metric: str,
    value: object,
    unit: str = "%",
) -> dict[str, object]:
    return {
        "timestamp": timestamp,
        "service": service,
        "metric": metric,
        "value": value,
        "unit": unit,
    }


def _make_window(
    metrics: list[Mapping[str, object]],
    service: str = "api-gateway",
    start_minute: int = 0,
) -> Window:
    base = datetime(2024, 1, 1, 0, 0, 0)
    start_dt = base + timedelta(minutes=start_minute)
    end_dt = start_dt + timedelta(minutes=5)
    start_iso = start_dt.isoformat()
    return Window(
        key=WindowKey(start_iso=start_iso, service=service),
        start_ts=start_dt,
        end_ts=end_dt,
        logs=[],
        metrics=list(metrics),
        deployments=[],
    )


def test_feature_names_count_and_format() -> None:
    extractor = MetricFeatureExtractor()
    names = extractor.feature_names
    assert len(names) == 20
    assert all("_" in name for name in names)
    for metric in settings.metric_names:
        for stat in ("mean", "std", "min", "max", "count"):
            assert f"{metric}_{stat}" in names


def test_n_features_equals_20() -> None:
    extractor = MetricFeatureExtractor()
    assert extractor.n_features == 20


def test_transform_returns_correct_shape() -> None:
    windows = [
        _make_window(
            [
                _make_record(
                    "2024-01-01T00:00:00",
                    "api-gateway",
                    "cpu_usage",
                    50.0,
                )
            ],
            start_minute=0,
        ),
        _make_window(
            [
                _make_record(
                    "2024-01-01T00:05:00",
                    "api-gateway",
                    "cpu_usage",
                    60.0,
                )
            ],
            start_minute=5,
        ),
    ]
    extractor = MetricFeatureExtractor()
    matrix = extractor.transform(windows)
    assert matrix.shape == (2, 20)


def test_mean_calculation() -> None:
    metrics = [
        _make_record("2024-01-01T00:05:00", "api-gateway", "cpu_usage", 10.0),
        _make_record("2024-01-01T00:06:00", "api-gateway", "cpu_usage", 20.0),
        _make_record("2024-01-01T00:07:00", "api-gateway", "cpu_usage", 30.0),
    ]
    window = _make_window(metrics, start_minute=5)
    extractor = MetricFeatureExtractor()
    matrix = extractor.transform([window], history_windows=[window])
    cpu_mean_idx = 2 * 5
    assert matrix[0, cpu_mean_idx] == 20.0


def test_std_population_ddof_zero() -> None:
    metrics = [
        _make_record("2024-01-01T00:05:00", "api-gateway", "cpu_usage", 10.0),
        _make_record("2024-01-01T00:06:00", "api-gateway", "cpu_usage", 20.0),
        _make_record("2024-01-01T00:07:00", "api-gateway", "cpu_usage", 30.0),
    ]
    window = _make_window(metrics, start_minute=5)
    extractor = MetricFeatureExtractor()
    matrix = extractor.transform([window], history_windows=[window])
    cpu_std_idx = 2 * 5 + 1
    expected = float(np.std([10.0, 20.0, 30.0], ddof=0))
    assert matrix[0, cpu_std_idx] == expected


def test_min_max_calculation() -> None:
    metrics = [
        _make_record("2024-01-01T00:05:00", "api-gateway", "cpu_usage", 10.0),
        _make_record("2024-01-01T00:06:00", "api-gateway", "cpu_usage", 20.0),
        _make_record("2024-01-01T00:07:00", "api-gateway", "cpu_usage", 30.0),
    ]
    window = _make_window(metrics, start_minute=5)
    extractor = MetricFeatureExtractor()
    matrix = extractor.transform([window], history_windows=[window])
    cpu_min_idx = 2 * 5 + 2
    cpu_max_idx = 2 * 5 + 3
    assert matrix[0, cpu_min_idx] == 10.0
    assert matrix[0, cpu_max_idx] == 30.0


def test_count_calculation() -> None:
    metrics = [
        _make_record("2024-01-01T00:05:00", "api-gateway", "cpu_usage", 10.0),
        _make_record("2024-01-01T00:06:00", "api-gateway", "cpu_usage", 20.0),
        _make_record("2024-01-01T00:07:00", "api-gateway", "cpu_usage", 30.0),
    ]
    window = _make_window(metrics, start_minute=5)
    extractor = MetricFeatureExtractor()
    matrix = extractor.transform([window], history_windows=[window])
    cpu_count_idx = 2 * 5 + 4
    assert matrix[0, cpu_count_idx] == 3.0


def test_trailing_hour_excludes_before_start() -> None:
    # Target: start_minute=5 → end_ts=00:10, trailing start=23:10 previous day.
    # Record at 23:09:59 → history window starting at floor_to_5min(23:09:59) = 23:05.
    # start_minute=-55 → 2023-12-31T23:05. end = 23:10. Record fits in [23:05, 23:10).
    early_metric = _make_record(
        "2023-12-31T23:09:59", "api-gateway", "cpu_usage", 999.0
    )
    window = _make_window([], start_minute=5)
    extractor = MetricFeatureExtractor()
    history = [_make_window([early_metric], start_minute=-55)]
    matrix = extractor.transform([window], history_windows=history)
    cpu_mean_idx = 2 * 5
    assert matrix[0, cpu_mean_idx] == 0.0


def test_trailing_hour_includes_start_boundary() -> None:
    # Target: start_minute=5 → end_ts=00:10, trailing start=23:10 previous day.
    # Record exactly at 23:10:00 → history window starting at 23:10.
    # start_minute=-50 → 2023-12-31T23:10. end = 23:15. Record fits in [23:10, 23:15).
    boundary_metric = _make_record(
        "2023-12-31T23:10:00", "api-gateway", "cpu_usage", 42.0
    )
    window = _make_window([], start_minute=5)
    extractor = MetricFeatureExtractor()
    history = [_make_window([boundary_metric], start_minute=-50)]
    matrix = extractor.transform([window], history_windows=history)
    cpu_mean_idx = 2 * 5
    assert matrix[0, cpu_mean_idx] == 42.0


def test_trailing_hour_excludes_at_end() -> None:
    # Target: start_minute=5 → end_ts=00:10.
    # Record exactly at 00:10:00 → history window starting at 00:10.
    # start_minute=10 → 00:10. end = 00:15. Record fits in [00:10, 00:15).
    end_metric = _make_record(
        "2024-01-01T00:10:00", "api-gateway", "cpu_usage", 999.0
    )
    window = _make_window([], start_minute=5)
    extractor = MetricFeatureExtractor()
    history = [_make_window([end_metric], start_minute=10)]
    matrix = extractor.transform([window], history_windows=history)
    cpu_mean_idx = 2 * 5
    assert matrix[0, cpu_mean_idx] == 0.0


def test_future_history_never_leaks() -> None:
    # Target early_window: start_minute=0 → end_ts=00:05, trailing [23:05 prev day, 00:05).
    # Future metric at 01:00:00 → history window starting at 01:00.
    # start_minute=60 → 01:00. end = 01:05. Record fits in [01:00, 01:05).
    future_metric = _make_record(
        "2024-01-01T01:00:00", "api-gateway", "cpu_usage", 999.0
    )
    early_window = _make_window([], start_minute=0)
    late_window = _make_window([future_metric], start_minute=60)
    extractor = MetricFeatureExtractor()
    matrix = extractor.transform(
        [early_window], history_windows=[early_window, late_window]
    )
    cpu_mean_idx = 2 * 5
    assert matrix[0, cpu_mean_idx] == 0.0


def test_empty_trailing_interval_zeros() -> None:
    window = _make_window([], start_minute=5)
    extractor = MetricFeatureExtractor()
    matrix = extractor.transform([window], history_windows=[window])
    assert np.all(matrix == 0.0)


def test_empty_window_metrics_zeros() -> None:
    window = _make_window([], start_minute=5)
    extractor = MetricFeatureExtractor()
    matrix = extractor.transform([window])
    assert np.all(matrix == 0.0)


def test_history_none_uses_windows() -> None:
    # Window start_minute=0 covers [00:00, 00:05). Record at 00:02:00 fits.
    metrics = [
        _make_record("2024-01-01T00:02:00", "api-gateway", "cpu_usage", 10.0),
    ]
    window = _make_window(metrics, start_minute=0)
    extractor = MetricFeatureExtractor()
    matrix1 = extractor.transform([window])
    matrix2 = extractor.transform([window], history_windows=[window])
    np.testing.assert_array_equal(matrix1, matrix2)


def test_deterministic_across_runs() -> None:
    # Window start_minute=0 covers [00:00, 00:05). Records fit.
    metrics = [
        _make_record("2024-01-01T00:02:00", "api-gateway", "cpu_usage", 10.0),
        _make_record("2024-01-01T00:03:00", "api-gateway", "cpu_usage", 20.0),
    ]
    window = _make_window(metrics, start_minute=0)
    extractor1 = MetricFeatureExtractor()
    extractor2 = MetricFeatureExtractor()
    matrix1 = extractor1.transform([window], history_windows=[window])
    matrix2 = extractor2.transform([window], history_windows=[window])
    np.testing.assert_array_equal(matrix1, matrix2)


def test_trailing_hours_zero_rejected() -> None:
    with pytest.raises(ValueError, match="trailing_hours must be positive"):
        MetricFeatureExtractor(trailing_hours=0)


def test_trailing_hours_negative_rejected() -> None:
    with pytest.raises(ValueError, match="trailing_hours must be positive"):
        MetricFeatureExtractor(trailing_hours=-1)


def test_trailing_hours_non_int_rejected() -> None:
    with pytest.raises(TypeError, match="trailing_hours must be an integer"):
        MetricFeatureExtractor(trailing_hours=1.5)


def test_trailing_hours_bool_rejected() -> None:
    with pytest.raises(TypeError, match="trailing_hours must be an integer"):
        MetricFeatureExtractor(trailing_hours=True)


def test_malformed_timestamp_raises_valueerror() -> None:
    # Window start_minute=0 covers [00:00, 00:05). Record at 00:02:00 fits.
    bad_record: dict[str, object] = _make_record(
        "not-a-timestamp", "api-gateway", "cpu_usage", 10.0
    )
    window = _make_window([bad_record], start_minute=0)
    extractor = MetricFeatureExtractor()
    with pytest.raises(ValueError):
        extractor.transform([window], history_windows=[window])


def test_malformed_value_raises_valueerror() -> None:
    # Window start_minute=0 covers [00:00, 00:05). Record at 00:02:00 fits.
    bad_record: dict[str, object] = _make_record(
        "2024-01-01T00:02:00", "api-gateway", "cpu_usage", "not_a_number"
    )
    window = _make_window([bad_record], start_minute=0)
    extractor = MetricFeatureExtractor()
    with pytest.raises(ValueError):
        extractor.transform([window], history_windows=[window])


def test_bool_value_raises_valueerror() -> None:
    # Window start_minute=0 covers [00:00, 00:05). Record at 00:02:00 fits.
    bad_record: dict[str, object] = _make_record(
        "2024-01-01T00:02:00", "api-gateway", "cpu_usage", True
    )
    window = _make_window([bad_record], start_minute=0)
    extractor = MetricFeatureExtractor()
    with pytest.raises(ValueError):
        extractor.transform([window], history_windows=[window])


def test_nan_value_raises_valueerror() -> None:
    # Window start_minute=0 covers [00:00, 00:05). Record at 00:02:00 fits.
    bad_record: dict[str, object] = _make_record(
        "2024-01-01T00:02:00", "api-gateway", "cpu_usage", float("nan")
    )
    window = _make_window([bad_record], start_minute=0)
    extractor = MetricFeatureExtractor()
    with pytest.raises(ValueError):
        extractor.transform([window], history_windows=[window])


def test_infinity_value_raises_valueerror() -> None:
    # Window start_minute=0 covers [00:00, 00:05). Record at 00:02:00 fits.
    bad_record: dict[str, object] = _make_record(
        "2024-01-01T00:02:00", "api-gateway", "cpu_usage", float("inf")
    )
    window = _make_window([bad_record], start_minute=0)
    extractor = MetricFeatureExtractor()
    with pytest.raises(ValueError):
        extractor.transform([window], history_windows=[window])


def test_negative_infinity_value_raises_valueerror() -> None:
    # Window start_minute=0 covers [00:00, 00:05). Record at 00:02:00 fits.
    bad_record: dict[str, object] = _make_record(
        "2024-01-01T00:02:00", "api-gateway", "cpu_usage", float("-inf")
    )
    window = _make_window([bad_record], start_minute=0)
    extractor = MetricFeatureExtractor()
    with pytest.raises(ValueError):
        extractor.transform([window], history_windows=[window])


def test_service_mismatch_raises_valueerror() -> None:
    # Window start_minute=0 covers [00:00, 00:05). Record at 00:02:00 fits.
    # Record says "auth-service" but window says "api-gateway".
    mismatched_record = _make_record(
        "2024-01-01T00:02:00", "auth-service", "cpu_usage", 10.0
    )
    window = _make_window([mismatched_record], service="api-gateway", start_minute=0)
    extractor = MetricFeatureExtractor()
    with pytest.raises(ValueError, match="does not match"):
        extractor.transform([window], history_windows=[window])


def test_multiple_metrics_same_service() -> None:
    # Window start_minute=0 covers [00:00, 00:05). Records fit.
    metrics = [
        _make_record("2024-01-01T00:02:00", "api-gateway", "cpu_usage", 10.0),
        _make_record("2024-01-01T00:03:00", "api-gateway", "memory_usage", 50.0),
    ]
    window = _make_window(metrics, start_minute=0)
    extractor = MetricFeatureExtractor()
    matrix = extractor.transform([window], history_windows=[window])
    cpu_mean_idx = 2 * 5
    memory_mean_idx = 3 * 5
    assert matrix[0, cpu_mean_idx] == 10.0
    assert matrix[0, memory_mean_idx] == 50.0


def test_transform_empty_windows_returns_shape_zero_twenty() -> None:
    extractor = MetricFeatureExtractor()
    matrix = extractor.transform([])
    assert matrix.shape == (0, 20)
    assert matrix.dtype == np.float64
