"""Unit tests for stateless feature integration."""

from collections.abc import Mapping
from datetime import datetime, timedelta

import numpy as np
import pytest

from incidentmind.features.integration import FeatureIntegrator
from incidentmind.features.windowing import Window, WindowKey


def _make_metric_record(
    timestamp: str,
    service: str,
    metric: str = "cpu_usage",
    value: object = 50.0,
    unit: str = "%",
) -> dict[str, object]:
    return {
        "timestamp": timestamp,
        "service": service,
        "metric": metric,
        "value": value,
        "unit": unit,
    }


def _make_deployment_record(
    timestamp: str,
    services: list[str],
    status: str = "success",
    duration_seconds: int = 60,
    deployment_id: str = "deploy-0001",
) -> dict[str, object]:
    return {
        "deployment_id": deployment_id,
        "timestamp": timestamp,
        "services": list(services),
        "status": status,
        "duration_seconds": duration_seconds,
    }


def _make_window(
    logs: list[str] | None = None,
    metrics: list[Mapping[str, object]] | None = None,
    deployments: list[Mapping[str, object]] | None = None,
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
        logs=list(logs) if logs is not None else [],
        metrics=list(metrics) if metrics is not None else [],
        deployments=list(deployments) if deployments is not None else [],
    )


def test_feature_matrix_shape() -> None:
    """Output matrix has shape (n_windows, n_features) using actual fitted count."""
    train_windows = [
        _make_window(logs=["error connection timeout", "error database error"]),
        _make_window(
            logs=["info request completed", "info cache hit"], start_minute=5
        ),
    ]
    integrator = FeatureIntegrator(max_log_features=50)
    integrator.fit(train_windows)
    matrix = integrator.transform(train_windows)
    assert matrix.shape[0] == 2
    assert matrix.shape[1] == integrator.n_features
    assert matrix.dtype == np.float64


def test_column_ordering() -> None:
    """feature_names order: log vocab, then metric stats, then deployment."""
    train_windows = [_make_window(logs=["error connection timeout"])]
    integrator = FeatureIntegrator()
    integrator.fit(train_windows)
    names = integrator.feature_names
    n_log = len(integrator._log_extractor.feature_names)
    n_metric = len(integrator._metric_extractor.feature_names)
    n_deploy = len(integrator._deployment_extractor.feature_names)
    assert names[:n_log] == integrator._log_extractor.feature_names
    assert (
        names[n_log : n_log + n_metric]
        == integrator._metric_extractor.feature_names
    )
    assert names[n_log + n_metric :] == integrator._deployment_extractor.feature_names
    assert len(names) == n_log + n_metric + n_deploy


def test_train_val_test_leakage_prevention() -> None:
    """TF-IDF vocabulary fitted on train only; no val/test tokens appear."""
    train_windows = [_make_window(logs=["alpha token appears in training"])]
    val_windows = [_make_window(logs=["validationtokenxyz appears only in validation"])]
    integrator = FeatureIntegrator()
    integrator.fit(train_windows)
    assert "validationtokenxyz" not in integrator.feature_names
    val_matrix = integrator.transform(val_windows)
    assert val_matrix.shape[1] == integrator.n_features


def test_trailing_window_no_future_leakage() -> None:
    """Future metric records in history_windows excluded from target row."""
    target = _make_window(
        metrics=[
            _make_metric_record(
                "2024-01-01T00:02:00", "api-gateway", "cpu_usage", 10.0
            )
        ],
        start_minute=0,
    )
    future_history = _make_window(
        metrics=[
            _make_metric_record(
                "2024-01-01T01:00:00", "api-gateway", "cpu_usage", 999.0
            )
        ],
        start_minute=60,
    )
    integrator = FeatureIntegrator()
    integrator.fit([target])
    matrix = integrator.transform([target], history_windows=[target, future_history])
    # cpu_mean index = n_log_features + 2*5 (cpu_usage is metric index 2)
    cpu_mean_idx = integrator._log_extractor.n_features + 2 * 5
    assert matrix[0, cpu_mean_idx] == 10.0


def test_empty_windows_zeros() -> None:
    """Window with no records produces all-zero feature row."""
    train_windows = [_make_window(logs=["some log message"])]
    integrator = FeatureIntegrator()
    integrator.fit(train_windows)
    empty_window = _make_window()
    matrix = integrator.transform([empty_window])
    assert matrix.shape == (1, integrator.n_features)
    assert np.all(matrix == 0.0)


def test_empty_windows_list_shape() -> None:
    """transform([]) returns shape (0, n_features)."""
    train_windows = [_make_window(logs=["some log message"])]
    integrator = FeatureIntegrator()
    integrator.fit(train_windows)
    matrix = integrator.transform([])
    assert matrix.shape == (0, integrator.n_features)
    assert matrix.dtype == np.float64


def test_deterministic_across_runs() -> None:
    """Same input produces identical matrix across integrator instances."""
    train_windows = [_make_window(logs=["error connection timeout"])]
    integrator1 = FeatureIntegrator()
    integrator2 = FeatureIntegrator()
    integrator1.fit(train_windows)
    integrator2.fit(train_windows)
    matrix1 = integrator1.transform(train_windows)
    matrix2 = integrator2.transform(train_windows)
    np.testing.assert_array_equal(matrix1, matrix2)
    assert integrator1.feature_names == integrator2.feature_names


def test_split_consistency() -> None:
    """Train/val/test produce consistent dimensionality with correct history windows.

    Each split is transformed with its own history_windows (train only; train+val;
    train+val+test). A future metric in the test window must not leak into the
    validation matrix because validation's history excludes the test window.
    """
    train_window = _make_window(
        logs=["error connection timeout"],
        start_minute=0,
    )
    val_window = _make_window(
        logs=["warn slow query"],
        start_minute=5,
    )
    test_window = _make_window(
        logs=["info request completed"],
        metrics=[
            _make_metric_record(
                "2024-01-01T01:00:00", "api-gateway", "cpu_usage", 999.0
            )
        ],
        start_minute=60,
    )
    integrator = FeatureIntegrator()
    integrator.fit([train_window])

    train_matrix = integrator.transform(
        [train_window], history_windows=[train_window]
    )
    val_matrix = integrator.transform(
        [val_window], history_windows=[train_window, val_window]
    )
    test_matrix = integrator.transform(
        [test_window], history_windows=[train_window, val_window, test_window]
    )

    assert train_matrix.shape[1] == val_matrix.shape[1] == test_matrix.shape[1]
    assert train_matrix.shape[1] == integrator.n_features

    # cpu_mean index = n_log_features + 2*5
    cpu_mean_idx = integrator._log_extractor.n_features + 2 * 5
    # Validation window has no cpu_usage metric; future test metric must not leak.
    assert val_matrix[0, cpu_mean_idx] == 0.0
    # Test window sees its own metric at 01:00 within trailing [00:05, 01:05).
    assert test_matrix[0, cpu_mean_idx] == 999.0


def test_log_extractor_empty_vocab_integration() -> None:
    """Empty training vocabulary yields zero-width log block; metric/deployment
    feature values remain correct."""
    train_windows = [_make_window(logs=[]), _make_window(logs=[])]
    target_window = _make_window(
        logs=["some log message"],
        metrics=[
            _make_metric_record(
                "2024-01-01T00:02:00", "api-gateway", "cpu_usage", 42.0
            )
        ],
        deployments=[
            _make_deployment_record(
                "2024-01-01T00:02:00", ["api-gateway"], "success", 120
            )
        ],
    )
    integrator = FeatureIntegrator()
    integrator.fit(train_windows)
    assert integrator._log_extractor.n_features == 0
    matrix = integrator.transform([target_window])
    assert matrix.shape == (1, 0 + 20 + 7)
    # cpu_mean at index 0 + 2*5 = 10 (log block is 0 wide)
    cpu_mean_idx = 0 + 2 * 5
    assert matrix[0, cpu_mean_idx] == 42.0
    # deployment_count at index 0 + 20 + 0 = 20
    deploy_count_idx = 0 + 20 + 0
    assert matrix[0, deploy_count_idx] == 1.0


def test_transform_before_fit_raises_value_error() -> None:
    """Transform must not run before fitting the training vocabulary."""
    integrator = FeatureIntegrator()
    with pytest.raises(ValueError, match="fitted"):
        integrator.transform([])
