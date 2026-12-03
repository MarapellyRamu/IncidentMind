"""Unit tests for IncidentCorrelator (Phase 3 Batch 2)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from incidentmind.correlation.incident_correlator import (
    IncidentCorrelator,
    _compute_event_id,
    _normalize_value,
)
from incidentmind.data.service_topology import generate_topology
from incidentmind.features.windowing import Window, WindowKey
from incidentmind.graph.service_dependency_graph import ServiceDependencyGraph


def _make_window(
    service: str,
    start_minute: int,
    *,
    logs: list[str] | None = None,
    metrics: list[dict[str, object]] | None = None,
    deployments: list[dict[str, object]] | None = None,
) -> Window:
    base = datetime(2024, 1, 1, tzinfo=UTC)
    start_ts = base + timedelta(minutes=start_minute)
    end_ts = start_ts + timedelta(minutes=5)
    start_iso = start_ts.isoformat()
    key = WindowKey(service=service, start_iso=start_iso)
    return Window(
        key=key,
        start_ts=start_ts,
        end_ts=end_ts,
        logs=list(logs or []),
        metrics=list(metrics or []),
        deployments=list(deployments or []),
    )


def _metric_record(
    service: str,
    value: float = 0.5,
    metric: str = "latency_p99",
    unit: str = "ms",
) -> dict[str, object]:
    return {
        "timestamp": "2024-01-01T00:00:00+00:00",
        "service": service,
        "metric": metric,
        "value": value,
        "unit": unit,
    }


class FakeIntegrator:
    """Maps windows to stable feature rows keyed by WindowKey."""

    def __init__(
        self, row_by_key: dict[WindowKey, list[float]] | None = None
    ) -> None:
        self.row_by_key = dict(row_by_key or {})
        self._fitted = False
        self.fit_calls = 0
        self.fit_windows: list[Window] | None = None

    def fit(self, train_windows: list[Window]) -> FakeIntegrator:
        self.fit_calls += 1
        self.fit_windows = list(train_windows)
        self._fitted = True
        return self

    def transform(
        self,
        windows: list[Window],
        history_windows: list[Window] | None = None,
    ) -> np.ndarray:
        if not self._fitted:
            raise ValueError("FakeIntegrator is not fitted")
        rows: list[list[float]] = []
        for w in windows:
            key = WindowKey(service=w.key.service, start_iso=w.key.start_iso)
            rows.append(self.row_by_key[key])
        return np.array(rows, dtype=float)


class FakeDetector:
    """Deterministic detector keyed by feature-row identity, not row position."""

    def __init__(
        self,
        row_mappings: dict[tuple[float, ...], tuple[int, float]] | None = None,
    ) -> None:
        self.row_mappings = dict(row_mappings or {})
        self._fitted = False
        self.fit_calls = 0
        self.fit_X: np.ndarray | None = None

    def fit(
        self, X: np.ndarray, y: np.ndarray | None = None
    ) -> FakeDetector:
        self.fit_calls += 1
        self.fit_X = np.array(X, dtype=float, copy=True)
        self._fitted = True
        return self

    def predict(self, X: np.ndarray) -> list[int]:
        if not self._fitted:
            raise ValueError("FakeDetector is not fitted")
        return [self.row_mappings[tuple(row)][0] for row in X]

    def anomaly_score(self, X: np.ndarray) -> list[float]:
        if not self._fitted:
            raise ValueError("FakeDetector is not fitted")
        return [self.row_mappings[tuple(row)][1] for row in X]


def _make_graph() -> ServiceDependencyGraph:
    return ServiceDependencyGraph(generate_topology(seed=42))


def test_normalize_value_rejects_non_finite() -> None:
    with pytest.raises(ValueError):
        _normalize_value(float("inf"))

    with pytest.raises(ValueError):
        _normalize_value(float("nan"))


def test_normalize_value_rejects_non_string_mapping_keys() -> None:
    with pytest.raises(ValueError):
        _normalize_value({1: "value"})


def test_normalize_value_unsupported_type() -> None:
    with pytest.raises(ValueError):
        _normalize_value(object())


def test_compute_event_id_deterministic() -> None:
    w1 = _make_window("api-gateway", 0)
    w2 = _make_window("api-gateway", 0)
    assert _compute_event_id(w1, 0.85) == _compute_event_id(w2, 0.85)
    assert len(_compute_event_id(w1, 0.85)) == 16
    assert _compute_event_id(w1, 0.85) != _compute_event_id(w1, 0.92)


def test_training_only_fit_no_refit() -> None:
    ts_a = 0
    ts_b = 3
    ts_train = 60

    features_a = [0.1, 0.2, 0.3, 0.4]
    features_b = [0.5, 0.6, 0.7, 0.8]
    features_train = [0.0, 0.0, 0.0, 0.0]

    row_mappings = {
        tuple(features_a): (-1, 0.85),
        tuple(features_b): (-1, 0.92),
    }

    window_a = _make_window("api-gateway", ts_a)
    window_b = _make_window("payment-service", ts_b)
    train_windows = [_make_window("api-gateway", ts_train)]

    integrator = FakeIntegrator(row_by_key={
        WindowKey(
            service=window_a.key.service, start_iso=window_a.key.start_iso
        ): features_a,
        WindowKey(
            service=window_b.key.service, start_iso=window_b.key.start_iso
        ): features_b,
        WindowKey(
            service=train_windows[0].key.service,
            start_iso=train_windows[0].key.start_iso,
        ): features_train,
    })
    detector = FakeDetector(row_mappings=row_mappings)
    graph = _make_graph()

    correlator = IncidentCorrelator(dependency_graph=graph)
    correlator.fit(train_windows, integrator, detector)

    with pytest.raises(ValueError, match="already fitted"):
        correlator.fit(train_windows, integrator, detector)

    assert integrator.fit_calls == 1
    assert detector.fit_calls == 1
    assert integrator.fit_windows == train_windows
    expected_X = np.array([features_train], dtype=float)
    assert detector.fit_X is not None
    np.testing.assert_array_equal(detector.fit_X, expected_X)

    result_a = correlator.correlate([window_a, window_b])
    result_b = correlator.correlate([window_b, window_a])

    assert integrator.fit_calls == 1
    assert detector.fit_calls == 1
    assert len(result_a) == 1
    assert len(result_b) == 1


def test_threshold_classification_and_default_label() -> None:
    ts = 0
    ts_train = 60

    features_anomaly = [0.1, 0.2, 0.3, 0.4]
    features_normal = [0.5, 0.6, 0.7, 0.8]
    features_train = [0.0, 0.0, 0.0, 0.0]

    row_mappings = {
        tuple(features_anomaly): (-1, 0.85),
        tuple(features_normal): (1, 0.1),
    }

    window_anomaly = _make_window("api-gateway", ts)
    window_normal = _make_window("payment-service", ts)
    train_windows = [_make_window("api-gateway", ts_train)]

    integrator = FakeIntegrator(row_by_key={
        WindowKey(
            service=window_anomaly.key.service,
            start_iso=window_anomaly.key.start_iso,
        ): features_anomaly,
        WindowKey(
            service=window_normal.key.service, start_iso=window_normal.key.start_iso
        ): features_normal,
        WindowKey(
            service=train_windows[0].key.service,
            start_iso=train_windows[0].key.start_iso,
        ): features_train,
    })
    detector = FakeDetector(row_mappings=row_mappings)
    graph = _make_graph()

    correlator = IncidentCorrelator(dependency_graph=graph)
    correlator.fit(train_windows, integrator, detector)

    result_default = correlator.correlate([window_anomaly, window_normal])
    assert len(result_default) == 1
    assert len(result_default[0].anomaly_events) == 1
    assert result_default[0].anomaly_events[0].service == "api-gateway"
    assert result_default[0].anomaly_events[0].is_anomaly is True

    correlator_threshold = IncidentCorrelator(
        dependency_graph=graph, anomaly_score_threshold=0.2
    )
    correlator_threshold.fit(train_windows, integrator, detector)
    result_threshold = correlator_threshold.correlate(
        [window_anomaly, window_normal]
    )
    assert len(result_threshold) == 1
    assert len(result_threshold[0].anomaly_events) == 1
    assert result_threshold[0].anomaly_events[0].service == "payment-service"

    correlator_threshold2 = IncidentCorrelator(
        dependency_graph=graph, anomaly_score_threshold=0.9
    )
    correlator_threshold2.fit(train_windows, integrator, detector)
    result_threshold2 = correlator_threshold2.correlate(
        [window_anomaly, window_normal]
    )
    assert len(result_threshold2) == 1
    assert len(result_threshold2[0].anomaly_events) == 2


def test_possible_origin_disqualified_by_downstream_anomaly() -> None:
    ts_a = 0
    ts_b = 3
    ts_train = 60

    features_a = [0.1, 0.2, 0.3, 0.4]
    features_b = [0.5, 0.6, 0.7, 0.8]
    features_train = [0.0, 0.0, 0.0, 0.0]

    row_mappings = {
        tuple(features_a): (-1, 0.85),
        tuple(features_b): (-1, 0.92),
    }

    window_a = _make_window("api-gateway", ts_a)
    window_b = _make_window("payment-service", ts_b)
    train_windows = [_make_window("api-gateway", ts_train)]

    integrator = FakeIntegrator(row_by_key={
        WindowKey(
            service=window_a.key.service, start_iso=window_a.key.start_iso
        ): features_a,
        WindowKey(
            service=window_b.key.service, start_iso=window_b.key.start_iso
        ): features_b,
        WindowKey(
            service=train_windows[0].key.service,
            start_iso=train_windows[0].key.start_iso,
        ): features_train,
    })
    detector = FakeDetector(row_mappings=row_mappings)
    graph = _make_graph()

    correlator = IncidentCorrelator(dependency_graph=graph)
    correlator.fit(train_windows, integrator, detector)

    result = correlator.correlate([window_a, window_b])
    assert len(result) == 1
    candidate = result[0]
    assert candidate.possible_originating_services == ["payment-service"]


def test_possible_origin_chain_disqualifies_middle() -> None:
    ts_a = 0
    ts_b = 3
    ts_train = 60

    features_a = [0.1, 0.2, 0.3, 0.4]
    features_b = [0.5, 0.6, 0.7, 0.8]
    features_train = [0.0, 0.0, 0.0, 0.0]

    row_mappings = {
        tuple(features_a): (-1, 0.85),
        tuple(features_b): (-1, 0.92),
    }

    window_a = _make_window("payment-service", ts_a)
    window_b = _make_window("inventory-service", ts_b)
    train_windows = [_make_window("payment-service", ts_train)]

    integrator = FakeIntegrator(row_by_key={
        WindowKey(
            service=window_a.key.service, start_iso=window_a.key.start_iso
        ): features_a,
        WindowKey(
            service=window_b.key.service, start_iso=window_b.key.start_iso
        ): features_b,
        WindowKey(
            service=train_windows[0].key.service,
            start_iso=train_windows[0].key.start_iso,
        ): features_train,
    })
    detector = FakeDetector(row_mappings=row_mappings)
    graph = _make_graph()

    correlator = IncidentCorrelator(dependency_graph=graph)
    correlator.fit(train_windows, integrator, detector)

    result = correlator.correlate([window_a, window_b])
    assert len(result) == 1
    candidate = result[0]
    assert candidate.possible_originating_services == ["inventory-service"]


def test_confidence_formula_components() -> None:
    ts_a = 0
    ts_b = 3
    ts_train = 60

    features_a = [0.1, 0.2, 0.3, 0.4]
    features_b = [0.5, 0.6, 0.7, 0.8]
    features_train = [0.0, 0.0, 0.0, 0.0]

    row_mappings = {
        tuple(features_a): (-1, 0.85),
        tuple(features_b): (-1, 0.92),
    }

    window_a = _make_window("api-gateway", ts_a)
    window_b = _make_window("payment-service", ts_b)
    train_windows = [_make_window("api-gateway", ts_train)]

    integrator = FakeIntegrator(row_by_key={
        WindowKey(
            service=window_a.key.service, start_iso=window_a.key.start_iso
        ): features_a,
        WindowKey(
            service=window_b.key.service, start_iso=window_b.key.start_iso
        ): features_b,
        WindowKey(
            service=train_windows[0].key.service,
            start_iso=train_windows[0].key.start_iso,
        ): features_train,
    })
    detector = FakeDetector(row_mappings=row_mappings)
    graph = _make_graph()

    correlator = IncidentCorrelator(dependency_graph=graph)
    correlator.fit(train_windows, integrator, detector)

    result = correlator.correlate([window_a, window_b])
    assert len(result) == 1
    candidate = result[0]

    severity = 0.5
    service_coverage = 2 / 5
    event_count = 2 / 10
    origin = 1.0
    expected = round(
        0.4 * severity
        + 0.2 * service_coverage
        + 0.2 * event_count
        + 0.2 * origin,
        4,
    )
    assert candidate.confidence_score == expected
    assert 0.0 <= candidate.confidence_score <= 1.0


def test_confidence_equal_scores_severity_half() -> None:
    ts_a = 0
    ts_b = 3
    ts_train = 60

    features_a = [0.1, 0.2, 0.3, 0.4]
    features_b = [0.5, 0.6, 0.7, 0.8]
    features_train = [0.0, 0.0, 0.0, 0.0]

    row_mappings = {
        tuple(features_a): (-1, 0.85),
        tuple(features_b): (-1, 0.85),
    }

    window_a = _make_window("api-gateway", ts_a)
    window_b = _make_window("payment-service", ts_b)
    train_windows = [_make_window("api-gateway", ts_train)]

    integrator = FakeIntegrator(row_by_key={
        WindowKey(
            service=window_a.key.service, start_iso=window_a.key.start_iso
        ): features_a,
        WindowKey(
            service=window_b.key.service, start_iso=window_b.key.start_iso
        ): features_b,
        WindowKey(
            service=train_windows[0].key.service,
            start_iso=train_windows[0].key.start_iso,
        ): features_train,
    })
    detector = FakeDetector(row_mappings=row_mappings)
    graph = _make_graph()

    correlator = IncidentCorrelator(dependency_graph=graph)
    correlator.fit(train_windows, integrator, detector)

    result = correlator.correlate([window_a, window_b])
    assert len(result) == 1
    candidate = result[0]

    expected = round(0.4 * 0.5 + 0.2 * 0.4 + 0.2 * 0.2 + 0.2 * 1.0, 4)
    assert candidate.confidence_score == expected


def test_confidence_event_count_cap() -> None:
    ts_train = 60
    features_train = [0.0, 0.0, 0.0, 0.0]

    services = ["api-gateway" if i % 2 == 0 else "payment-service" for i in range(11)]
    features_list = [
        [0.1 + i * 0.01, 0.2 + i * 0.01, 0.3 + i * 0.01, 0.4 + i * 0.01]
        for i in range(11)
    ]

    row_mappings = {
        tuple(features): (-1, 0.8 + i * 0.01)
        for i, features in enumerate(features_list)
    }

    windows = [_make_window(services[i], i) for i in range(11)]
    train_windows = [_make_window("api-gateway", ts_train)]

    row_by_key: dict[WindowKey, list[float]] = {}
    for i, w in enumerate(windows):
        row_by_key[WindowKey(service=w.key.service, start_iso=w.key.start_iso)] = features_list[i]
    row_by_key[WindowKey(
        service=train_windows[0].key.service,
        start_iso=train_windows[0].key.start_iso,
    )] = features_train

    integrator = FakeIntegrator(row_by_key=row_by_key)
    detector = FakeDetector(row_mappings=row_mappings)
    graph = _make_graph()

    correlator = IncidentCorrelator(
        dependency_graph=graph, max_events_for_confidence=10
    )
    correlator.fit(train_windows, integrator, detector)

    result = correlator.correlate(windows)
    assert len(result) == 1
    candidate = result[0]
    assert len(candidate.anomaly_events) == 11

    # Event count contribution capped at 1.0.
    severity = 0.5
    service_coverage = 2 / 5
    event_count = min(11 / 10, 1.0)
    origin = 1.0
    expected = round(
        0.4 * severity
        + 0.2 * service_coverage
        + 0.2 * event_count
        + 0.2 * origin,
        4,
    )
    assert candidate.confidence_score == expected


def test_duplicate_collapse_same_content_and_score() -> None:
    ts = 0
    ts_train = 60

    features_a = [0.1, 0.2, 0.3, 0.4]
    features_train = [0.0, 0.0, 0.0, 0.0]

    row_mappings = {
        tuple(features_a): (-1, 0.85),
    }

    window_a1 = _make_window("api-gateway", ts)
    window_a2 = _make_window("api-gateway", ts)
    train_windows = [_make_window("api-gateway", ts_train)]

    integrator = FakeIntegrator(row_by_key={
        WindowKey(
            service=window_a1.key.service, start_iso=window_a1.key.start_iso
        ): features_a,
        WindowKey(
            service=window_a2.key.service, start_iso=window_a2.key.start_iso
        ): features_a,
        WindowKey(
            service=train_windows[0].key.service,
            start_iso=train_windows[0].key.start_iso,
        ): features_train,
    })
    detector = FakeDetector(row_mappings=row_mappings)
    graph = _make_graph()

    correlator = IncidentCorrelator(dependency_graph=graph)
    correlator.fit(train_windows, integrator, detector)

    result = correlator.correlate([window_a1, window_a2])
    assert len(result) == 1
    assert len(result[0].anomaly_events) == 1


def test_distinct_content_preserved() -> None:
    ts = 0
    ts_train = 60

    features_a = [0.1, 0.2, 0.3, 0.4]
    features_b = [0.5, 0.6, 0.7, 0.8]
    features_train = [0.0, 0.0, 0.0, 0.0]

    row_mappings = {
        tuple(features_a): (-1, 0.85),
        tuple(features_b): (-1, 0.92),
    }

    window_a = _make_window("api-gateway", ts)
    window_b = _make_window("payment-service", ts)
    train_windows = [_make_window("api-gateway", ts_train)]

    integrator = FakeIntegrator(row_by_key={
        WindowKey(
            service=window_a.key.service, start_iso=window_a.key.start_iso
        ): features_a,
        WindowKey(
            service=window_b.key.service, start_iso=window_b.key.start_iso
        ): features_b,
        WindowKey(
            service=train_windows[0].key.service,
            start_iso=train_windows[0].key.start_iso,
        ): features_train,
    })
    detector = FakeDetector(row_mappings=row_mappings)
    graph = _make_graph()

    correlator = IncidentCorrelator(dependency_graph=graph)
    correlator.fit(train_windows, integrator, detector)

    result = correlator.correlate([window_a, window_b])
    assert len(result) == 1
    assert len(result[0].anomaly_events) == 2
    event_ids = {ev.event_id for ev in result[0].anomaly_events}
    assert len(event_ids) == 2


def test_distinct_score_preserved() -> None:
    w = _make_window("api-gateway", 0)
    eid_a = _compute_event_id(w, 0.85)
    eid_b = _compute_event_id(w, 0.92)
    assert eid_a != eid_b


def test_empty_input_returns_empty() -> None:
    ts_train = 60
    features_train = [0.0, 0.0, 0.0, 0.0]

    train_windows = [_make_window("api-gateway", ts_train)]
    integrator = FakeIntegrator(row_by_key={
        WindowKey(
            service=train_windows[0].key.service,
            start_iso=train_windows[0].key.start_iso,
        ): features_train,
    })
    detector = FakeDetector(row_mappings={tuple(features_train): (1, 0.1)})
    graph = _make_graph()

    correlator = IncidentCorrelator(dependency_graph=graph)
    correlator.fit(train_windows, integrator, detector)

    result = correlator.correlate([])
    assert result == []


def test_unfitted_raises() -> None:
    ts = 0

    window = _make_window("api-gateway", ts)
    graph = _make_graph()

    correlator = IncidentCorrelator(dependency_graph=graph)

    with pytest.raises(ValueError):
        correlator.correlate([window])


def test_non_finite_detector_score_raises() -> None:
    ts = 0
    ts_train = 60

    features = [0.1, 0.2, 0.3, 0.4]
    features_train = [0.0, 0.0, 0.0, 0.0]

    window = _make_window("api-gateway", ts)
    train_windows = [_make_window("api-gateway", ts_train)]

    integrator = FakeIntegrator(row_by_key={
        WindowKey(
            service=window.key.service, start_iso=window.key.start_iso
        ): features,
        WindowKey(
            service=train_windows[0].key.service,
            start_iso=train_windows[0].key.start_iso,
        ): features_train,
    })
    detector = FakeDetector(row_mappings={tuple(features): (-1, float("inf"))})
    graph = _make_graph()

    correlator = IncidentCorrelator(dependency_graph=graph)
    correlator.fit(train_windows, integrator, detector)

    with pytest.raises(ValueError):
        correlator.correlate([window])


def test_non_finite_metric_value_raises() -> None:
    ts = 0
    ts_train = 60

    features = [0.1, 0.2, 0.3, 0.4]
    features_train = [0.0, 0.0, 0.0, 0.0]

    window = _make_window(
        "api-gateway",
        ts,
        metrics=[_metric_record("api-gateway", value=float("inf"))],
    )
    train_windows = [_make_window("api-gateway", ts_train)]

    integrator = FakeIntegrator(row_by_key={
        WindowKey(
            service=window.key.service, start_iso=window.key.start_iso
        ): features,
        WindowKey(
            service=train_windows[0].key.service,
            start_iso=train_windows[0].key.start_iso,
        ): features_train,
    })
    detector = FakeDetector(row_mappings={tuple(features): (-1, 0.85)})
    graph = _make_graph()

    correlator = IncidentCorrelator(dependency_graph=graph)
    correlator.fit(train_windows, integrator, detector)

    with pytest.raises(ValueError):
        correlator.correlate([window])


def test_constructor_validation() -> None:
    graph = _make_graph()

    with pytest.raises(ValueError):
        IncidentCorrelator(dependency_graph=graph, time_window_minutes=True)

    with pytest.raises(ValueError):
        IncidentCorrelator(dependency_graph=graph, time_window_minutes=5.5)

    with pytest.raises(ValueError):
        IncidentCorrelator(dependency_graph=graph, time_window_minutes=0)

    with pytest.raises(ValueError):
        IncidentCorrelator(dependency_graph=graph, anomaly_score_threshold=True)

    with pytest.raises(ValueError):
        IncidentCorrelator(dependency_graph=graph, anomaly_score_threshold="high")

    with pytest.raises(ValueError):
        IncidentCorrelator(
            dependency_graph=graph, anomaly_score_threshold=float("inf")
        )

    with pytest.raises(ValueError):
        IncidentCorrelator(
            dependency_graph=graph, max_events_for_confidence=True
        )

    with pytest.raises(ValueError):
        IncidentCorrelator(dependency_graph=graph, max_events_for_confidence=0)


def test_deterministic_reordered_input() -> None:
    ts_a = 0
    ts_b = 3
    ts_train = 60

    features_a = [0.1, 0.2, 0.3, 0.4]
    features_b = [0.5, 0.6, 0.7, 0.8]
    features_train = [0.0, 0.0, 0.0, 0.0]

    row_mappings = {
        tuple(features_a): (-1, 0.85),
        tuple(features_b): (-1, 0.92),
    }

    window_a = _make_window("api-gateway", ts_a)
    window_b = _make_window("payment-service", ts_b)
    train_windows = [_make_window("api-gateway", ts_train)]

    integrator = FakeIntegrator(row_by_key={
        WindowKey(
            service=window_a.key.service, start_iso=window_a.key.start_iso
        ): features_a,
        WindowKey(
            service=window_b.key.service, start_iso=window_b.key.start_iso
        ): features_b,
        WindowKey(
            service=train_windows[0].key.service,
            start_iso=train_windows[0].key.start_iso,
        ): features_train,
    })
    detector = FakeDetector(row_mappings=row_mappings)
    graph = _make_graph()

    correlator = IncidentCorrelator(dependency_graph=graph)
    correlator.fit(train_windows, integrator, detector)

    result_a = correlator.correlate([window_a, window_b])
    result_b = correlator.correlate([window_b, window_a])

    assert len(result_a) == 1
    assert len(result_b) == 1

    cand_a = result_a[0]
    cand_b = result_b[0]

    assert cand_a.incident_id == cand_b.incident_id
    assert cand_a.confidence_score == cand_b.confidence_score
    assert cand_a.affected_services == cand_b.affected_services
    assert cand_a.possible_originating_services == cand_b.possible_originating_services

    event_ids_a = [ev.event_id for ev in cand_a.anomaly_events]
    event_ids_b = [ev.event_id for ev in cand_b.anomaly_events]
    assert event_ids_a == event_ids_b

    assert set(cand_a.evidence.keys()) == set(cand_b.evidence.keys())
    for service in cand_a.evidence:
        assert len(cand_a.evidence[service]) == len(cand_b.evidence[service])
        starts_a = sorted(w.start_ts for w in cand_a.evidence[service])
        starts_b = sorted(w.start_ts for w in cand_b.evidence[service])
        assert starts_a == starts_b


def test_direct_dependency_edges_and_time_window_boundaries() -> None:
    ts_train = 60
    features_train = [0.0, 0.0, 0.0, 0.0]

    features_a = [0.1, 0.2, 0.3, 0.4]
    features_b = [0.5, 0.6, 0.7, 0.8]
    row_mappings = {
        tuple(features_a): (-1, 0.85),
        tuple(features_b): (-1, 0.92),
    }

    window_a = _make_window("api-gateway", 0)
    window_b = _make_window("payment-service", 4)
    train_windows = [_make_window("api-gateway", ts_train)]

    integrator = FakeIntegrator(row_by_key={
        WindowKey(
            service=window_a.key.service, start_iso=window_a.key.start_iso
        ): features_a,
        WindowKey(
            service=window_b.key.service, start_iso=window_b.key.start_iso
        ): features_b,
        WindowKey(
            service=train_windows[0].key.service,
            start_iso=train_windows[0].key.start_iso,
        ): features_train,
    })
    detector = FakeDetector(row_mappings=row_mappings)
    graph = _make_graph()

    correlator = IncidentCorrelator(dependency_graph=graph)
    correlator.fit(train_windows, integrator, detector)

    result = correlator.correlate([window_a, window_b])
    assert len(result) == 1
    assert len(result[0].anomaly_events) == 2

    window_c = _make_window("api-gateway", 0)
    window_d = _make_window("payment-service", 5)

    integrator2 = FakeIntegrator(row_by_key={
        WindowKey(
            service=window_c.key.service, start_iso=window_c.key.start_iso
        ): features_a,
        WindowKey(
            service=window_d.key.service, start_iso=window_d.key.start_iso
        ): features_b,
        WindowKey(
            service=train_windows[0].key.service,
            start_iso=train_windows[0].key.start_iso,
        ): features_train,
    })
    detector2 = FakeDetector(row_mappings=row_mappings)
    correlator2 = IncidentCorrelator(dependency_graph=graph)
    correlator2.fit(train_windows, integrator2, detector2)

    result2 = correlator2.correlate([window_c, window_d])
    assert len(result2) == 1
    assert len(result2[0].anomaly_events) == 2

    window_e = _make_window("api-gateway", 0)
    window_f = _make_window("payment-service", 6)

    integrator3 = FakeIntegrator(row_by_key={
        WindowKey(
            service=window_e.key.service, start_iso=window_e.key.start_iso
        ): features_a,
        WindowKey(
            service=window_f.key.service, start_iso=window_f.key.start_iso
        ): features_b,
        WindowKey(
            service=train_windows[0].key.service,
            start_iso=train_windows[0].key.start_iso,
        ): features_train,
    })
    detector3 = FakeDetector(row_mappings=row_mappings)
    correlator3 = IncidentCorrelator(dependency_graph=graph)
    correlator3.fit(train_windows, integrator3, detector3)

    result3 = correlator3.correlate([window_e, window_f])
    assert len(result3) == 2
    assert all(len(c.anomaly_events) == 1 for c in result3)
    event_ids = {ev.event_id for c in result3 for ev in c.anomaly_events}
    assert len(event_ids) == 2

    window_g = _make_window("auth-service", 0)
    window_h = _make_window("notification-service", 0)

    features_c = [0.9, 0.9, 0.9, 0.9]
    row_mappings_no_edge = {
        tuple(features_a): (-1, 0.85),
        tuple(features_c): (-1, 0.92),
    }

    integrator4 = FakeIntegrator(row_by_key={
        WindowKey(
            service=window_g.key.service, start_iso=window_g.key.start_iso
        ): features_a,
        WindowKey(
            service=window_h.key.service, start_iso=window_h.key.start_iso
        ): features_c,
        WindowKey(
            service=train_windows[0].key.service,
            start_iso=train_windows[0].key.start_iso,
        ): features_train,
    })
    detector4 = FakeDetector(row_mappings=row_mappings_no_edge)
    correlator4 = IncidentCorrelator(dependency_graph=graph)
    correlator4.fit(train_windows, integrator4, detector4)

    result4 = correlator4.correlate([window_g, window_h])
    assert len(result4) == 2
    assert all(len(c.anomaly_events) == 1 for c in result4)
    event_ids = {ev.event_id for c in result4 for ev in c.anomaly_events}
    assert len(event_ids) == 2


def test_connected_chain_exceeds_pairwise_window() -> None:
    ts_train = 60
    features_train = [0.0, 0.0, 0.0, 0.0]

    features_a = [0.1, 0.2, 0.3, 0.4]
    features_b = [0.5, 0.6, 0.7, 0.8]
    features_c = [0.9, 0.1, 0.2, 0.3]
    row_mappings = {
        tuple(features_a): (-1, 0.85),
        tuple(features_b): (-1, 0.92),
        tuple(features_c): (-1, 0.88),
    }

    window_a = _make_window("api-gateway", 0)
    window_b = _make_window("payment-service", 4)
    window_c = _make_window("inventory-service", 8)

    train_windows = [_make_window("api-gateway", ts_train)]

    row_by_key: dict[WindowKey, list[float]] = {}
    for w, feats in [
        (window_a, features_a),
        (window_b, features_b),
        (window_c, features_c),
    ]:
        row_by_key[WindowKey(
            service=w.key.service, start_iso=w.key.start_iso,
        )] = feats
    row_by_key[WindowKey(
        service=train_windows[0].key.service,
        start_iso=train_windows[0].key.start_iso,
    )] = features_train

    integrator = FakeIntegrator(row_by_key=row_by_key)
    detector = FakeDetector(row_mappings=row_mappings)
    graph = _make_graph()

    correlator = IncidentCorrelator(dependency_graph=graph)
    correlator.fit(train_windows, integrator, detector)

    result = correlator.correlate([window_a, window_b, window_c])
    assert len(result) == 1
    assert len(result[0].anomaly_events) == 3
    assert result[0].affected_services == [
        "api-gateway",
        "inventory-service",
        "payment-service",
    ]


def test_confidence_uses_operational_anomaly_evidence() -> None:
    ts = 0
    ts_train = 60

    features_a = [0.1, 0.2, 0.3, 0.4]
    features_train = [0.0, 0.0, 0.0, 0.0]

    row_mappings = {
        tuple(features_a): (-1, 0.85),
    }

    window = _make_window("api-gateway", ts)
    train_windows = [_make_window("api-gateway", ts_train)]

    integrator = FakeIntegrator(row_by_key={
        WindowKey(
            service=window.key.service, start_iso=window.key.start_iso,
        ): features_a,
        WindowKey(
            service=train_windows[0].key.service,
            start_iso=train_windows[0].key.start_iso,
        ): features_train,
    })
    detector = FakeDetector(row_mappings=row_mappings)
    graph = _make_graph()

    correlator = IncidentCorrelator(dependency_graph=graph)
    correlator.fit(train_windows, integrator, detector)

    result = correlator.correlate([window])
    assert len(result) == 1
    assert result[0].anomaly_events[0].is_anomaly is True
    assert result[0].anomaly_events[0].anomaly_score == 0.85

    confidence = result[0].confidence_score
    assert confidence == round(
        0.4 * 0.5 + 0.2 * 0.2 + 0.2 * 0.1 + 0.2 * 1.0, 4
    )
    assert confidence == 0.46


def test_evidence_preserves_multiple_events_per_service() -> None:
    ts_a = 0
    ts_b = 3
    ts_train = 60

    features_a = [0.1, 0.2, 0.3, 0.4]
    features_b = [0.5, 0.6, 0.7, 0.8]
    features_train = [0.0, 0.0, 0.0, 0.0]

    row_mappings = {
        tuple(features_a): (-1, 0.85),
        tuple(features_b): (-1, 0.92),
    }

    window_a1 = _make_window("api-gateway", ts_a)
    window_a2 = _make_window("api-gateway", ts_a + 1)
    window_b = _make_window("payment-service", ts_b)
    train_windows = [_make_window("api-gateway", ts_train)]

    row_by_key: dict[WindowKey, list[float]] = {}
    for w, feats in [
        (window_a1, features_a),
        (window_a2, features_a),
        (window_b, features_b),
    ]:
        row_by_key[WindowKey(
            service=w.key.service, start_iso=w.key.start_iso,
        )] = feats
    row_by_key[WindowKey(
        service=train_windows[0].key.service,
        start_iso=train_windows[0].key.start_iso,
    )] = features_train

    integrator = FakeIntegrator(row_by_key=row_by_key)
    detector = FakeDetector(row_mappings=row_mappings)
    graph = _make_graph()

    correlator = IncidentCorrelator(dependency_graph=graph)
    correlator.fit(train_windows, integrator, detector)

    result = correlator.correlate([window_a1, window_a2, window_b])
    assert len(result) == 1
    candidate = result[0]
    assert len(candidate.evidence["api-gateway"]) == 2
    assert len(candidate.evidence["payment-service"]) == 1
    assert candidate.evidence["api-gateway"][0] is window_a1
    assert candidate.evidence["api-gateway"][1] is window_a2
    assert candidate.evidence["payment-service"][0] is window_b


def test_mixed_timezone_awareness_raises() -> None:
    ts_train = 60
    features_train = [0.0, 0.0, 0.0, 0.0]

    features_a = [0.1, 0.2, 0.3, 0.4]
    row_mappings = {tuple(features_a): (-1, 0.85)}

    window_aware = Window(
        key=WindowKey(service="api-gateway", start_iso="2024-01-01T00:00:00+00:00"),
        start_ts=datetime(2024, 1, 1, tzinfo=UTC),
        end_ts=datetime(2024, 1, 1, tzinfo=UTC) + timedelta(minutes=5),
        logs=[],
        metrics=[],
        deployments=[],
    )
    window_naive = Window(
        key=WindowKey(service="payment-service", start_iso="2024-01-01T00:05:00"),
        start_ts=datetime(2024, 1, 1),
        end_ts=datetime(2024, 1, 1) + timedelta(minutes=5),
        logs=[],
        metrics=[],
        deployments=[],
    )
    train_windows = [_make_window("api-gateway", ts_train)]

    row_by_key: dict[WindowKey, list[float]] = {
        WindowKey(
            service=window_aware.key.service,
            start_iso=window_aware.key.start_iso,
        ): features_a,
        WindowKey(
            service=window_naive.key.service,
            start_iso=window_naive.key.start_iso,
        ): features_a,
        WindowKey(
            service=train_windows[0].key.service,
            start_iso=train_windows[0].key.start_iso,
        ): features_train,
    }
    integrator = FakeIntegrator(row_by_key=row_by_key)
    detector = FakeDetector(row_mappings=row_mappings)
    graph = _make_graph()

    correlator = IncidentCorrelator(dependency_graph=graph)
    correlator.fit(train_windows, integrator, detector)

    with pytest.raises(ValueError):
        correlator.correlate([window_aware, window_naive])


def test_inconsistent_window_timezone_raises() -> None:
    ts_train = 60
    features_train = [0.0, 0.0, 0.0, 0.0]

    features_a = [0.1, 0.2, 0.3, 0.4]
    row_mappings = {tuple(features_a): (-1, 0.85)}

    window_mixed = Window(
        key=WindowKey(service="api-gateway", start_iso="2024-01-01T00:00:00+00:00"),
        start_ts=datetime(2024, 1, 1, tzinfo=UTC),
        end_ts=datetime(2024, 1, 1) + timedelta(minutes=5),
        logs=[],
        metrics=[],
        deployments=[],
    )
    train_windows = [_make_window("api-gateway", ts_train)]

    row_by_key: dict[WindowKey, list[float]] = {
        WindowKey(
            service=window_mixed.key.service,
            start_iso=window_mixed.key.start_iso,
        ): features_a,
        WindowKey(
            service=train_windows[0].key.service,
            start_iso=train_windows[0].key.start_iso,
        ): features_train,
    }
    integrator = FakeIntegrator(row_by_key=row_by_key)
    detector = FakeDetector(row_mappings=row_mappings)
    graph = _make_graph()

    correlator = IncidentCorrelator(dependency_graph=graph)
    correlator.fit(train_windows, integrator, detector)

    with pytest.raises(ValueError):
        correlator.correlate([window_mixed])
