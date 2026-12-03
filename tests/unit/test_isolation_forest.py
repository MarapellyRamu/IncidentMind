"""Unit tests for Isolation Forest anomaly detection."""

from collections.abc import Mapping
from datetime import datetime, timedelta

import numpy as np
import pytest

from incidentmind.config import settings
from incidentmind.features.integration import FeatureIntegrator
from incidentmind.features.windowing import Window, WindowKey
from incidentmind.models.isolation_forest import IsolationForestDetector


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


def test_fit_predict_returns_correct_shape() -> None:
    """predict returns shape (n_samples,) on fitted model."""
    X = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    detector = IsolationForestDetector(random_state=42)
    detector.fit(X)
    result = detector.predict(X)
    assert result.shape == (3,)
    assert np.issubdtype(result.dtype, np.integer)


def test_predict_labels_are_minus_one_or_one() -> None:
    """All predictions are -1 or 1."""
    X = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    detector = IsolationForestDetector(random_state=42)
    detector.fit(X)
    result = detector.predict(X)
    assert np.all((result == -1) | (result == 1))


def test_predict_before_fit_raises_value_error() -> None:
    """predict before fit raises ValueError matching 'fitted'."""
    detector = IsolationForestDetector()
    with pytest.raises(ValueError, match="fitted"):
        detector.predict(np.array([[1.0, 2.0, 3.0]]))


def test_anomaly_score_before_fit_raises_value_error() -> None:
    """anomaly_score before fit raises ValueError matching 'fitted'."""
    detector = IsolationForestDetector()
    with pytest.raises(ValueError, match="fitted"):
        detector.anomaly_score(np.array([[1.0, 2.0, 3.0]]))


def test_n_features_before_fit_raises_value_error() -> None:
    """n_features_ before fit raises ValueError."""
    detector = IsolationForestDetector()
    with pytest.raises(ValueError, match="fitted"):
        _ = detector.n_features_


def test_anomaly_scores_are_finite() -> None:
    """All anomaly_score outputs are finite floats."""
    X = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    detector = IsolationForestDetector(random_state=42)
    detector.fit(X)
    scores = detector.anomaly_score(X)
    assert np.all(np.isfinite(scores))
    assert np.issubdtype(scores.dtype, np.floating)


def test_random_state_resolves_to_settings_seed() -> None:
    """random_state=None resolves to settings.random_seed (42)."""
    X = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    d1 = IsolationForestDetector(random_state=None)
    d2 = IsolationForestDetector(random_state=settings.random_seed)
    d1.fit(X)
    d2.fit(X)
    np.testing.assert_array_equal(d1.predict(X), d2.predict(X))
    np.testing.assert_array_equal(d1.anomaly_score(X), d2.anomaly_score(X))


def test_explicit_random_state_determinism() -> None:
    """Same explicit random_state produces identical predictions."""
    X = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    d1 = IsolationForestDetector(random_state=123)
    d2 = IsolationForestDetector(random_state=123)
    d1.fit(X)
    d2.fit(X)
    np.testing.assert_array_equal(d1.predict(X), d2.predict(X))


def test_contamination_configuration() -> None:
    """Contamination parameter is accepted and stored."""
    detector = IsolationForestDetector(contamination=0.2)
    assert detector.contamination == 0.2


def test_empty_predict_returns_empty_int_array() -> None:
    """Empty predict input returns empty integer array after feature validation."""
    detector = IsolationForestDetector()
    X = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    detector.fit(X)
    empty = np.empty((0, 3))
    result = detector.predict(empty)
    assert result.shape == (0,)
    assert np.issubdtype(result.dtype, np.integer)


def test_empty_anomaly_score_returns_empty_float_array() -> None:
    """Empty anomaly_score input returns empty float array after feature validation."""
    detector = IsolationForestDetector()
    X = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    detector.fit(X)
    empty = np.empty((0, 3))
    result = detector.anomaly_score(empty)
    assert result.shape == (0,)
    assert np.issubdtype(result.dtype, np.floating)


def test_rejects_1d_input() -> None:
    """1D input raises ValueError for predict and anomaly_score."""
    detector = IsolationForestDetector()
    X = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    detector.fit(X)
    with pytest.raises(ValueError, match="2D"):
        detector.predict(np.array([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError, match="2D"):
        detector.anomaly_score(np.array([1.0, 2.0, 3.0]))


def test_rejects_mismatched_feature_count() -> None:
    """Mismatched feature count raises ValueError, including on empty matrices."""
    detector = IsolationForestDetector()
    X = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    detector.fit(X)
    with pytest.raises(ValueError, match="features"):
        detector.predict(np.array([[1.0, 2.0]]))
    with pytest.raises(ValueError, match="features"):
        detector.anomaly_score(np.array([[1.0, 2.0]]))
    with pytest.raises(ValueError, match="features"):
        detector.predict(np.empty((0, 2)))
    with pytest.raises(ValueError, match="features"):
        detector.anomaly_score(np.empty((0, 2)))


def test_fit_rejects_nan() -> None:
    """fit on NaN matrix raises ValueError."""
    detector = IsolationForestDetector()
    nan_X = np.array([[1.0, np.nan, 3.0]])
    with pytest.raises(ValueError, match="NaN"):
        detector.fit(nan_X)


def test_predict_rejects_nan() -> None:
    """predict on NaN matrix raises ValueError."""
    detector = IsolationForestDetector()
    X = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    detector.fit(X)
    nan_X = np.array([[1.0, np.nan, 3.0]])
    with pytest.raises(ValueError, match="NaN"):
        detector.predict(nan_X)


def test_anomaly_score_rejects_nan() -> None:
    """anomaly_score on NaN matrix raises ValueError."""
    detector = IsolationForestDetector()
    X = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    detector.fit(X)
    nan_X = np.array([[1.0, np.nan, 3.0]])
    with pytest.raises(ValueError, match="NaN"):
        detector.anomaly_score(nan_X)


def test_fit_rejects_infinity() -> None:
    """fit on infinity matrix raises ValueError."""
    detector = IsolationForestDetector()
    inf_X = np.array([[1.0, np.inf, 3.0]])
    with pytest.raises(ValueError, match="infinity"):
        detector.fit(inf_X)


def test_predict_rejects_infinity() -> None:
    """predict on infinity matrix raises ValueError."""
    detector = IsolationForestDetector()
    X = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    detector.fit(X)
    inf_X = np.array([[1.0, np.inf, 3.0]])
    with pytest.raises(ValueError, match="infinity"):
        detector.predict(inf_X)


def test_anomaly_score_rejects_infinity() -> None:
    """anomaly_score on infinity matrix raises ValueError."""
    detector = IsolationForestDetector()
    X = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    detector.fit(X)
    inf_X = np.array([[1.0, np.inf, 3.0]])
    with pytest.raises(ValueError, match="infinity"):
        detector.anomaly_score(inf_X)


def test_fit_rejects_empty_training_matrix() -> None:
    """fit on empty (0, n) matrix raises ValueError."""
    detector = IsolationForestDetector()
    empty = np.empty((0, 3))
    with pytest.raises(ValueError, match="empty"):
        detector.fit(empty)


def test_fit_rejects_different_feature_count_after_fit() -> None:
    """Refitting with different feature count raises ValueError."""
    detector = IsolationForestDetector()
    X1 = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    detector.fit(X1)
    X2 = np.array([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(ValueError, match="features"):
        detector.fit(X2)


def test_training_only_no_val_test_influence() -> None:
    """Fit on training data only; val/test queries never alter the model."""
    train_windows = [
        _make_window(logs=["error connection timeout"], start_minute=0),
        _make_window(logs=["error database timeout"], start_minute=5),
    ]
    integrator = FeatureIntegrator()
    integrator.fit(train_windows)
    train_matrix = integrator.transform(train_windows)

    reference_matrix = integrator.transform(train_windows)
    val_window = _make_window(logs=["warn slow query"], start_minute=10)
    val_matrix = integrator.transform(
        [val_window], history_windows=[train_windows[0], val_window]
    )
    test_window = _make_window(logs=["info request completed"], start_minute=15)
    test_matrix = integrator.transform(
        [test_window], history_windows=[train_windows[0], test_window]
    )

    detector = IsolationForestDetector()
    detector.fit(train_matrix)

    ref_pred_before = detector.predict(reference_matrix)
    ref_score_before = detector.anomaly_score(reference_matrix)

    # Query validation and test matrices (no refit).
    detector.predict(val_matrix)
    detector.anomaly_score(val_matrix)
    detector.predict(test_matrix)
    detector.anomaly_score(test_matrix)

    # Reference predictions and scores must be unchanged.
    np.testing.assert_array_equal(
        detector.predict(reference_matrix), ref_pred_before
    )
    np.testing.assert_array_equal(
        detector.anomaly_score(reference_matrix), ref_score_before
    )


def test_anomalous_sample_gets_lower_score() -> None:
    """An obvious outlier receives a lower anomaly score than normal samples."""
    normal = np.ones((20, 3))
    outlier = np.full((1, 3), 1000.0)
    X = np.vstack([normal, outlier])
    detector = IsolationForestDetector(random_state=42)
    detector.fit(X)
    normal_scores = detector.anomaly_score(normal)
    outlier_score = detector.anomaly_score(outlier)
    assert outlier_score[0] < float(np.mean(normal_scores))
