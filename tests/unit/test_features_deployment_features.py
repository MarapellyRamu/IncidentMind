"""Unit tests for stateless deployment feature extraction."""

from collections.abc import Mapping
from datetime import datetime, timedelta

import numpy as np
import pytest

from incidentmind.features.deployment_features import DeploymentFeatureExtractor
from incidentmind.features.windowing import Window, WindowKey


def _make_record(
    timestamp: str,
    services: list[str],
    status: str = "success",
    duration_seconds: int = 60,
    deployment_id: str = "deploy-0001",
    version: str = "v1.0.0",
) -> dict[str, object]:
    return {
        "deployment_id": deployment_id,
        "timestamp": timestamp,
        "version": version,
        "services": list(services),
        "status": status,
        "duration_seconds": duration_seconds,
    }


def _make_window(
    deployments: list[Mapping[str, object]],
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
        metrics=[],
        deployments=list(deployments),
    )


def test_feature_names_count_and_format() -> None:
    extractor = DeploymentFeatureExtractor()
    names = extractor.feature_names
    assert len(names) == 7
    expected = [
        "deployment_count",
        "deployment_success_count",
        "deployment_failed_count",
        "deployment_rolled_back_count",
        "deployment_duration_mean",
        "deployment_duration_max",
        "deployment_duration_min",
    ]
    assert names == expected


def test_n_features_equals_7() -> None:
    extractor = DeploymentFeatureExtractor()
    assert extractor.n_features == 7


def test_transform_returns_correct_shape() -> None:
    windows = [
        _make_window(
            [_make_record("2024-01-01T00:00:00", ["api-gateway"])],
            start_minute=0,
        ),
        _make_window(
            [_make_record("2024-01-01T00:05:00", ["api-gateway"])],
            start_minute=5,
        ),
    ]
    extractor = DeploymentFeatureExtractor()
    matrix = extractor.transform(windows)
    assert matrix.shape == (2, 7)


def test_deployment_count_single() -> None:
    deps = [
        _make_record("2024-01-01T00:02:00", ["api-gateway"], "success", 60),
        _make_record("2024-01-01T00:03:00", ["api-gateway"], "success", 120),
    ]
    window = _make_window(deps, start_minute=5)
    extractor = DeploymentFeatureExtractor()
    matrix = extractor.transform([window], history_windows=[window])
    assert matrix[0, 0] == 2.0


def test_status_breakdown_counts() -> None:
    deps = [
        _make_record("2024-01-01T00:02:00", ["api-gateway"], "success", 60),
        _make_record("2024-01-01T00:03:00", ["api-gateway"], "failed", 120),
        _make_record("2024-01-01T00:04:00", ["api-gateway"], "rolled_back", 180),
    ]
    window = _make_window(deps, start_minute=5)
    extractor = DeploymentFeatureExtractor()
    matrix = extractor.transform([window], history_windows=[window])
    assert matrix[0, 1] == 1.0  # success
    assert matrix[0, 2] == 1.0  # failed
    assert matrix[0, 3] == 1.0  # rolled_back


def test_duration_mean_max_min() -> None:
    deps = [
        _make_record("2024-01-01T00:02:00", ["api-gateway"], "success", 60),
        _make_record("2024-01-01T00:03:00", ["api-gateway"], "success", 120),
        _make_record("2024-01-01T00:04:00", ["api-gateway"], "success", 180),
    ]
    window = _make_window(deps, start_minute=5)
    extractor = DeploymentFeatureExtractor()
    matrix = extractor.transform([window], history_windows=[window])
    assert matrix[0, 4] == 120.0  # mean
    assert matrix[0, 5] == 180.0  # max
    assert matrix[0, 6] == 60.0   # min


def test_trailing_hour_excludes_before_start() -> None:
    # Target: start_minute=5 → end_ts=00:10, trailing start=23:10 previous day.
    # Record at 23:09:59 → history window starting at floor_to_5min(23:09:59) = 23:05.
    early_dep = _make_record(
        "2023-12-31T23:09:59", ["api-gateway"], "success", 60,
    )
    window = _make_window([], start_minute=5)
    extractor = DeploymentFeatureExtractor()
    history = [_make_window([early_dep], start_minute=-55)]
    matrix = extractor.transform([window], history_windows=history)
    assert matrix[0, 0] == 0.0


def test_trailing_hour_includes_start_boundary() -> None:
    # Target: start_minute=5 → end_ts=00:10, trailing start=23:10 previous day.
    # Record exactly at 23:10:00 → history window starting at 23:10.
    boundary_dep = _make_record(
        "2023-12-31T23:10:00", ["api-gateway"], "success", 42,
    )
    window = _make_window([], start_minute=5)
    extractor = DeploymentFeatureExtractor()
    history = [_make_window([boundary_dep], start_minute=-50)]
    matrix = extractor.transform([window], history_windows=history)
    assert matrix[0, 0] == 1.0


def test_trailing_hour_excludes_at_end() -> None:
    # Target: start_minute=5 → end_ts=00:10.
    # Record exactly at 00:10:00 → history window starting at 00:10.
    end_dep = _make_record(
        "2024-01-01T00:10:00", ["api-gateway"], "success", 999,
    )
    window = _make_window([], start_minute=5)
    extractor = DeploymentFeatureExtractor()
    history = [_make_window([end_dep], start_minute=10)]
    matrix = extractor.transform([window], history_windows=history)
    assert matrix[0, 0] == 0.0


def test_future_history_never_leaks() -> None:
    # Target early_window: start_minute=0 → end_ts=00:05, trailing [23:05 prev day, 00:05).
    # Future deployment at 01:00:00 → history window starting at 01:00.
    future_dep = _make_record(
        "2024-01-01T01:00:00", ["api-gateway"], "success", 999,
    )
    early_window = _make_window([], start_minute=0)
    late_window = _make_window([future_dep], start_minute=60)
    extractor = DeploymentFeatureExtractor()
    matrix = extractor.transform(
        [early_window], history_windows=[early_window, late_window]
    )
    assert matrix[0, 0] == 0.0


def test_duplicate_deployment_id_counted_once() -> None:
    # Same deployment_id in two history windows with identical data: counted once.
    dep = _make_record("2024-01-01T00:02:00", ["api-gateway"], "success", 60)
    window1 = _make_window([dep], start_minute=0)
    window2 = _make_window([dep], start_minute=5)
    target = _make_window([], start_minute=10)
    extractor = DeploymentFeatureExtractor()
    matrix = extractor.transform(
        [target], history_windows=[window1, window2]
    )
    assert matrix[0, 0] == 1.0


def test_conflicting_duplicate_deployment_id_raises_valueerror() -> None:
    # Same deployment_id with different status: ValueError.
    dep1 = _make_record("2024-01-01T00:02:00", ["api-gateway"], "success", 60)
    dep2 = _make_record("2024-01-01T00:02:00", ["api-gateway"], "failed", 120)
    window1 = _make_window([dep1], start_minute=0)
    window2 = _make_window([dep2], start_minute=5)
    target = _make_window([], start_minute=10)
    extractor = DeploymentFeatureExtractor()
    with pytest.raises(ValueError, match="Conflicting duplicate"):
        extractor.transform([target], history_windows=[window1, window2])


def test_empty_trailing_interval_zeros() -> None:
    window = _make_window([], start_minute=5)
    extractor = DeploymentFeatureExtractor()
    matrix = extractor.transform([window], history_windows=[window])
    assert np.all(matrix == 0.0)


def test_empty_window_deployments_zeros() -> None:
    window = _make_window([], start_minute=5)
    extractor = DeploymentFeatureExtractor()
    matrix = extractor.transform([window])
    assert np.all(matrix == 0.0)


def test_history_none_uses_windows() -> None:
    deps = [
        _make_record("2024-01-01T00:02:00", ["api-gateway"], "success", 60),
    ]
    window = _make_window(deps, start_minute=0)
    extractor = DeploymentFeatureExtractor()
    matrix1 = extractor.transform([window])
    matrix2 = extractor.transform([window], history_windows=[window])
    np.testing.assert_array_equal(matrix1, matrix2)


def test_deterministic_across_runs() -> None:
    deps = [
        _make_record("2024-01-01T00:02:00", ["api-gateway"], "success", 60),
        _make_record("2024-01-01T00:03:00", ["api-gateway"], "failed", 120),
    ]
    window = _make_window(deps, start_minute=0)
    extractor1 = DeploymentFeatureExtractor()
    extractor2 = DeploymentFeatureExtractor()
    matrix1 = extractor1.transform([window], history_windows=[window])
    matrix2 = extractor2.transform([window], history_windows=[window])
    np.testing.assert_array_equal(matrix1, matrix2)


def test_trailing_hours_zero_rejected() -> None:
    with pytest.raises(ValueError, match="trailing_hours must be positive"):
        DeploymentFeatureExtractor(trailing_hours=0)


def test_trailing_hours_negative_rejected() -> None:
    with pytest.raises(ValueError, match="trailing_hours must be positive"):
        DeploymentFeatureExtractor(trailing_hours=-1)


def test_trailing_hours_non_int_rejected() -> None:
    with pytest.raises(TypeError, match="trailing_hours must be an integer"):
        DeploymentFeatureExtractor(trailing_hours=1.5)


def test_trailing_hours_bool_rejected() -> None:
    with pytest.raises(TypeError, match="trailing_hours must be an integer"):
        DeploymentFeatureExtractor(trailing_hours=True)


def test_malformed_deployment_id_raises_valueerror() -> None:
    bad_record = _make_record(
        "2024-01-01T00:02:00", ["api-gateway"], deployment_id="",
    )
    window = _make_window([bad_record], start_minute=0)
    extractor = DeploymentFeatureExtractor()
    with pytest.raises(ValueError):
        extractor.transform([window], history_windows=[window])


def test_whitespace_only_deployment_id_raises_valueerror() -> None:
    bad_record = _make_record(
        "2024-01-01T00:02:00", ["api-gateway"], deployment_id="   ",
    )
    window = _make_window([bad_record], start_minute=0)
    extractor = DeploymentFeatureExtractor()
    with pytest.raises(ValueError):
        extractor.transform([window], history_windows=[window])


def test_malformed_timestamp_raises_valueerror() -> None:
    bad_record = _make_record(
        "not-a-timestamp", ["api-gateway"],
    )
    window = _make_window([bad_record], start_minute=0)
    extractor = DeploymentFeatureExtractor()
    with pytest.raises(ValueError):
        extractor.transform([window], history_windows=[window])


def test_malformed_services_raises_valueerror() -> None:
    bad_record = _make_record(
        "2024-01-01T00:02:00", [],
    )
    window = _make_window([bad_record], start_minute=0)
    extractor = DeploymentFeatureExtractor()
    with pytest.raises(ValueError):
        extractor.transform([window], history_windows=[window])


def test_whitespace_only_service_name_raises_valueerror() -> None:
    bad_record = _make_record(
        "2024-01-01T00:02:00", ["   "],
    )
    window = _make_window([bad_record], service="api-gateway", start_minute=0)
    extractor = DeploymentFeatureExtractor()
    with pytest.raises(ValueError):
        extractor.transform([window], history_windows=[window])


def test_malformed_status_raises_valueerror() -> None:
    bad_record = _make_record(
        "2024-01-01T00:02:00", ["api-gateway"], status="unknown",
    )
    window = _make_window([bad_record], start_minute=0)
    extractor = DeploymentFeatureExtractor()
    with pytest.raises(ValueError):
        extractor.transform([window], history_windows=[window])


def test_malformed_duration_raises_valueerror() -> None:
    bad_record = _make_record(
        "2024-01-01T00:02:00", ["api-gateway"], duration_seconds=0,
    )
    window = _make_window([bad_record], start_minute=0)
    extractor = DeploymentFeatureExtractor()
    with pytest.raises(ValueError):
        extractor.transform([window], history_windows=[window])


def test_bool_duration_raises_valueerror() -> None:
    bad_record = _make_record(
        "2024-01-01T00:02:00", ["api-gateway"], duration_seconds=True,
    )
    window = _make_window([bad_record], start_minute=0)
    extractor = DeploymentFeatureExtractor()
    with pytest.raises(ValueError):
        extractor.transform([window], history_windows=[window])


def test_service_mismatch_raises_valueerror() -> None:
    # Deployment does not include the window's service.
    mismatched = _make_record(
        "2024-01-01T00:02:00", ["auth-service"], "success", 60,
    )
    window = _make_window([mismatched], service="api-gateway", start_minute=0)
    extractor = DeploymentFeatureExtractor()
    with pytest.raises(ValueError, match="does not include service"):
        extractor.transform([window], history_windows=[window])


def test_transform_empty_windows_returns_shape_zero_seven() -> None:
    extractor = DeploymentFeatureExtractor()
    matrix = extractor.transform([])
    assert matrix.shape == (0, 7)
    assert matrix.dtype == np.float64
