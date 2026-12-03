"""Unit tests for feature windowing."""

from datetime import UTC, datetime, timedelta, timezone

import pytest

from incidentmind.features.windowing import (
    Window,
    WindowKey,
    chronological_split,
    compute_global_timeline,
    make_5min_windows,
)


def test_global_timeline_across_sources():
    """Global timeline spans min to max across logs, metrics, and deployments."""
    logs = [
        {"timestamp": "2024-01-01T00:00:00", "service": "api-gateway", "message": "test"},
    ]
    metrics = [
        {
            "timestamp": "2024-01-02T00:00:00",
            "service": "api-gateway",
            "metric": "cpu_usage",
            "value": 50.0,
            "unit": "%",
        },
    ]
    deployments = [
        {"timestamp": "2024-01-03T00:00:00", "services": ["api-gateway"], "status": "success"},
    ]

    min_ts, max_ts = compute_global_timeline(logs, metrics, deployments)
    assert min_ts == datetime(2024, 1, 1, 0, 0, 0)
    assert max_ts == datetime(2024, 1, 3, 0, 0, 0)


def test_windows_cover_full_timeline():
    """Every 5-minute window from global_min to global_max is created."""
    logs = [
        {"timestamp": "2024-01-01T00:00:00", "service": "api-gateway", "message": "test"},
        {"timestamp": "2024-01-01T00:07:00", "service": "api-gateway", "message": "test2"},
    ]
    metrics = []
    deployments = []
    services = ["api-gateway"]

    windows = make_5min_windows(logs, metrics, deployments, services)
    starts = {w.key.start_iso for w in windows}
    assert "2024-01-01T00:00:00" in starts
    assert "2024-01-01T00:05:00" in starts


def test_no_future_data_in_windows():
    """Each log, metric, and deployment appears only in the
    [start_ts, end_ts) window containing its timestamp.
    No record leaks into an earlier or later window."""
    logs = [
        {"timestamp": "2024-01-01T00:02:00", "service": "api-gateway", "message": "early-log"},
        {"timestamp": "2024-01-01T00:05:30", "service": "api-gateway", "message": "late-log"},
    ]
    metrics = [
        {
            "timestamp": "2024-01-01T00:02:00",
            "service": "api-gateway",
            "metric": "cpu_usage",
            "value": 50.0,
            "unit": "%",
        },
        {
            "timestamp": "2024-01-01T00:05:30",
            "service": "api-gateway",
            "metric": "cpu_usage",
            "value": 60.0,
            "unit": "%",
        },
    ]
    deployments = [
        {
            "timestamp": "2024-01-01T00:02:00",
            "services": ["api-gateway"],
            "status": "success",
        },
        {
            "timestamp": "2024-01-01T00:05:30",
            "services": ["api-gateway"],
            "status": "failed",
        },
    ]
    services = ["api-gateway"]

    windows = make_5min_windows(logs, metrics, deployments, services)

    # Window 00:00:00–00:05:00 should contain the 00:02:00 records only
    w00 = [w for w in windows if w.key.start_iso == "2024-01-01T00:00:00"][0]
    assert len(w00.logs) == 1
    assert w00.logs[0] == "early-log"
    assert len(w00.metrics) == 1
    assert w00.metrics[0]["value"] == 50.0
    assert len(w00.deployments) == 1
    assert w00.deployments[0]["status"] == "success"
    assert w00.start_ts == datetime(2024, 1, 1, 0, 0, 0)
    assert w00.end_ts == datetime(2024, 1, 1, 0, 5, 0)

    # Window 00:05:00–00:10:00 should contain the 00:05:30 records only
    w05 = [w for w in windows if w.key.start_iso == "2024-01-01T00:05:00"][0]
    assert len(w05.logs) == 1
    assert w05.logs[0] == "late-log"
    assert len(w05.metrics) == 1
    assert w05.metrics[0]["value"] == 60.0
    assert len(w05.deployments) == 1
    assert w05.deployments[0]["status"] == "failed"
    assert w05.start_ts == datetime(2024, 1, 1, 0, 5, 0)
    assert w05.end_ts == datetime(2024, 1, 1, 0, 10, 0)

    # No other windows should have any records
    for w in windows:
        if w.key.start_iso not in ("2024-01-01T00:00:00", "2024-01-01T00:05:00"):
            assert len(w.logs) == 0
            assert len(w.metrics) == 0
            assert len(w.deployments) == 0


def test_chronological_split_50_25_25():
    """Split assigns 50% train, 25% val, 25% test by unique window starts."""
    windows = []
    for i in range(25):
        start = f"2024-01-01T00:{i:02d}:00"
        dt = datetime.fromisoformat(start)
        for svc in [
            "api-gateway",
            "auth-service",
            "payment-service",
            "inventory-service",
            "notification-service",
        ]:
            windows.append(
                Window(
                    key=WindowKey(start_iso=start, service=svc),
                    start_ts=dt,
                    end_ts=dt + timedelta(minutes=5),
                    logs=[],
                    metrics=[],
                    deployments=[],
                )
            )

    train, val, test = chronological_split(windows)
    unique_starts = sorted({w.start_ts for w in windows})
    n = len(unique_starts)
    train_end = int(n * 0.5)
    val_end = train_end + int(n * 0.25)

    assert len(train) == train_end * 5
    assert len(val) == (val_end - train_end) * 5
    assert len(test) == (n - val_end) * 5


def test_identical_boundaries_all_services():
    """Split boundaries are identical across all 5 services."""
    windows = []
    for i in range(20):
        start = f"2024-01-01T00:{i:02d}:00"
        dt = datetime.fromisoformat(start)
        for svc in [
            "api-gateway",
            "auth-service",
            "payment-service",
            "inventory-service",
            "notification-service",
        ]:
            windows.append(
                Window(
                    key=WindowKey(start_iso=start, service=svc),
                    start_ts=dt,
                    end_ts=dt + timedelta(minutes=5),
                    logs=[],
                    metrics=[],
                    deployments=[],
                )
            )

    train, val, test = chronological_split(windows)
    train_starts = {w.start_ts for w in train}
    val_starts = {w.start_ts for w in val}
    test_starts = {w.start_ts for w in test}

    services = [
        "api-gateway",
        "auth-service",
        "payment-service",
        "inventory-service",
        "notification-service",
    ]
    for svc in services:
        train_svc_starts = {w.start_ts for w in train if w.key.service == svc}
        val_svc_starts = {w.start_ts for w in val if w.key.service == svc}
        test_svc_starts = {w.start_ts for w in test if w.key.service == svc}
        assert train_svc_starts == train_starts
        assert val_svc_starts == val_starts
        assert test_svc_starts == test_starts


def test_final_partial_window_included():
    """A timestamp at 00:07:30 lands in the 00:05 window whose end is 00:10."""
    logs = [
        {"timestamp": "2024-01-01T00:00:00", "service": "api-gateway", "message": "early"},
        {"timestamp": "2024-01-01T00:07:30", "service": "api-gateway", "message": "late"},
    ]
    metrics = []
    deployments = []
    services = ["api-gateway"]

    windows = make_5min_windows(logs, metrics, deployments, services)
    starts = {w.key.start_iso for w in windows}
    assert "2024-01-01T00:00:00" in starts
    assert "2024-01-01T00:05:00" in starts

    # The 00:05 window should contain the 00:07:30 log
    w05 = [w for w in windows if w.key.start_iso == "2024-01-01T00:05:00"][0]
    assert w05.start_ts == datetime(2024, 1, 1, 0, 5, 0)
    assert w05.end_ts == datetime(2024, 1, 1, 0, 10, 0)
    assert len(w05.logs) == 1
    assert w05.logs[0] == "late"


def test_deployments_assigned_to_all_services_in_list():
    """A deployment with multiple services appears in each service's window."""
    logs = []
    metrics = []
    deployments = [
        {
            "timestamp": "2024-01-01T00:00:00",
            "services": ["api-gateway", "payment-service"],
            "status": "success",
        },
    ]
    services = [
        "api-gateway",
        "auth-service",
        "payment-service",
        "inventory-service",
        "notification-service",
    ]

    windows = make_5min_windows(logs, metrics, deployments, services)

    gw = [
        w
        for w in windows
        if w.key.service == "api-gateway" and w.key.start_iso == "2024-01-01T00:00:00"
    ][0]
    pay = [
        w
        for w in windows
        if w.key.service == "payment-service" and w.key.start_iso == "2024-01-01T00:00:00"
    ][0]
    auth = [
        w
        for w in windows
        if w.key.service == "auth-service" and w.key.start_iso == "2024-01-01T00:00:00"
    ][0]

    assert len(gw.deployments) == 1
    assert len(pay.deployments) == 1
    assert len(auth.deployments) == 0


def test_empty_windows_preserved():
    """Windows with no records still appear in the output."""
    logs = [
        {"timestamp": "2024-01-01T00:00:00", "service": "api-gateway", "message": "test"},
    ]
    metrics = []
    deployments = []
    services = ["api-gateway", "auth-service"]

    windows = make_5min_windows(logs, metrics, deployments, services)

    gw = [
        w
        for w in windows
        if w.key.service == "api-gateway" and w.key.start_iso == "2024-01-01T00:00:00"
    ][0]
    assert len(gw.logs) == 1

    auth = [
        w
        for w in windows
        if w.key.service == "auth-service" and w.key.start_iso == "2024-01-01T00:00:00"
    ][0]
    assert len(auth.logs) == 0
    assert len(auth.metrics) == 0
    assert len(auth.deployments) == 0


def test_chronological_split_sorts_by_datetime_not_lexicographic():
    """chronological_split sorts by actual datetime values, not ISO string order.

    Uses timezone-aware timestamps with different UTC offsets where lexical
    ISO ordering differs from chronological ordering:
    - dt_c: 2024-01-01T01:00:00+05:00 = 2023-12-31T20:00:00 UTC
    - dt_d: 2024-01-01T00:00:00+00:00 = 2024-01-01T00:00:00 UTC
    Chronologically dt_c < dt_d, but lexicographically dt_d.isoformat() < dt_c.isoformat().
    """
    tz_plus_5 = timezone(timedelta(hours=5))
    dt_c = datetime(2024, 1, 1, 1, 0, 0, tzinfo=tz_plus_5)   # 2023-12-31T20:00:00 UTC
    dt_d = datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC)  # 2024-01-01T00:00:00 UTC

    # Lexicographically: "2024-01-01T00:..." < "2024-01-01T01:..." so dt_d < dt_c
    # Chronologically: 20:00 UTC Dec 31 < 00:00 UTC Jan 1, so dt_c < dt_d
    assert dt_d.isoformat() < dt_c.isoformat()  # lexical order puts dt_d first
    assert dt_c < dt_d  # chronological order puts dt_c first

    windows = [
        Window(
            key=WindowKey(start_iso=dt_c.isoformat(), service="api-gateway"),
            start_ts=dt_c,
            end_ts=dt_c + timedelta(minutes=5),
            logs=[], metrics=[], deployments=[],
        ),
        Window(
            key=WindowKey(start_iso=dt_d.isoformat(), service="api-gateway"),
            start_ts=dt_d,
            end_ts=dt_d + timedelta(minutes=5),
            logs=[], metrics=[], deployments=[],
        ),
    ]

    train, val, test = chronological_split(windows)
    # With 2 windows: train_pct=0.5 → train_end=1, val_pct=0.25 → val_end=1+0=1
    # Train gets the chronologically earliest window (dt_c)
    assert len(train) == 1
    assert train[0].start_ts == dt_c
    assert len(test) == 1
    assert test[0].start_ts == dt_d


def test_chronological_split_rejects_invalid_percentages():
    """chronological_split raises ValueError for invalid percentage arguments,
    including non-finite values (NaN, infinity)."""
    windows = [
        Window(
            key=WindowKey(start_iso="2024-01-01T00:00:00", service="api-gateway"),
            start_ts=datetime(2024, 1, 1, 0, 0, 0),
            end_ts=datetime(2024, 1, 1, 0, 5, 0),
            logs=[], metrics=[], deployments=[],
        ),
        Window(
            key=WindowKey(start_iso="2024-01-01T00:05:00", service="api-gateway"),
            start_ts=datetime(2024, 1, 1, 0, 5, 0),
            end_ts=datetime(2024, 1, 1, 0, 10, 0),
            logs=[], metrics=[], deployments=[],
        ),
    ]

    invalid_cases = [
        (0, 0.25),           # train_pct zero
        (-0.1, 0.25),        # train_pct negative
        (0.5, 0),            # val_pct zero
        (0.5, -0.1),         # val_pct negative
        (0.5, 0.5),          # train+val = 1.0, no test data
        (0.8, 0.3),          # train+val = 1.1 > 1.0
        (float("nan"), 0.25),  # train_pct NaN
        (0.25, float("nan")),  # val_pct NaN
        (float("inf"), 0.25),  # train_pct positive infinity
        (0.25, float("inf")),  # val_pct positive infinity
        (float("-inf"), 0.25), # train_pct negative infinity
        (0.25, float("-inf")), # val_pct negative infinity
    ]

    for bad_train, bad_val in invalid_cases:
        with pytest.raises(ValueError):
            chronological_split(windows, train_pct=bad_train, val_pct=bad_val)
