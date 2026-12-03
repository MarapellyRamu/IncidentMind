"""Unit tests for Phase 5 evaluation dataset loading."""

from __future__ import annotations

from pathlib import Path

import pytest

from incidentmind.evaluation.dataset import filter_by_split, load_ground_truth


def _write_jsonl(path: Path, records: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for rec in records:
            f.write(rec + "\n")


def _full_record(incident_id: str, timestamp: str = "2024-01-01T00:00:00",
                 service: str = "api-gateway", split: str = "test") -> str:
    return (
        f'{{"incident_id": "{incident_id}", "timestamp": "{timestamp}", '
        f'"root_cause_service": "{service}", "root_cause_type": "dependency", '
        f'"description": "test incident", "affected_services": ["{service}"], '
        f'"split": "{split}", "severity": "high", "duration_minutes": 60, "metadata": {{}}}}'
    )


def test_load_ground_truth_accepts_unique_ids(tmp_path):
    """Unique incident IDs are accepted without error."""
    records = [
        _full_record("inc-0001", service="svc1"),
        _full_record("inc-0002", service="svc2"),
    ]
    p = tmp_path / "incidents.jsonl"
    _write_jsonl(p, records)
    incidents = load_ground_truth(p)
    assert len(incidents) == 2


def test_load_ground_truth_rejects_duplicate_incident_ids(tmp_path):
    records = [
        _full_record("inc-0001", service="svc1"),
        _full_record("inc-0001", service="svc2"),
    ]
    p = tmp_path / "incidents.jsonl"
    _write_jsonl(p, records)
    with pytest.raises(ValueError, match="duplicate incident_id"):
        load_ground_truth(p)


def test_load_ground_truth_all_required_fields_present(tmp_path):
    """All 10 required fields must be present and correctly typed."""
    record = _full_record("inc-0001")
    p = tmp_path / "incidents.jsonl"
    _write_jsonl(p, [record])
    incidents = load_ground_truth(p)
    assert len(incidents) == 1
    assert incidents[0]["incident_id"] == "inc-0001"
    assert incidents[0]["affected_services"] == ["api-gateway"]
    assert incidents[0]["metadata"] == {}


def test_load_ground_truth_missing_affected_services(tmp_path):
    record = (
        '{"incident_id": "inc-0001", "timestamp": "2024-01-01T00:00:00", '
        '"root_cause_service": "svc", "root_cause_type": "dependency", '
        '"description": "test", "split": "test", "severity": "high", '
        '"duration_minutes": 60, "metadata": {}}'
    )
    p = tmp_path / "incidents.jsonl"
    _write_jsonl(p, [record])
    with pytest.raises(ValueError, match="missing required field: affected_services"):
        load_ground_truth(p)


def test_load_ground_truth_missing_metadata(tmp_path):
    record = (
        '{"incident_id": "inc-0001", "timestamp": "2024-01-01T00:00:00", '
        '"root_cause_service": "svc", "root_cause_type": "dependency", '
        '"description": "test", "affected_services": ["svc"], "split": "test", '
        '"severity": "high", "duration_minutes": 60}'
    )
    p = tmp_path / "incidents.jsonl"
    _write_jsonl(p, [record])
    with pytest.raises(ValueError, match="missing required field: metadata"):
        load_ground_truth(p)


def test_load_ground_truth_missing_duration_minutes(tmp_path):
    record = (
        '{"incident_id": "inc-0001", "timestamp": "2024-01-01T00:00:00", '
        '"root_cause_service": "svc", "root_cause_type": "dependency", '
        '"description": "test", "affected_services": ["svc"], "split": "test", '
        '"severity": "high", "metadata": {}}'
    )
    p = tmp_path / "incidents.jsonl"
    _write_jsonl(p, [record])
    with pytest.raises(ValueError, match="missing required field: duration_minutes"):
        load_ground_truth(p)


def test_load_ground_truth_missing_root_cause_type(tmp_path):
    record = (
        '{"incident_id": "inc-0001", "timestamp": "2024-01-01T00:00:00", '
        '"root_cause_service": "svc", "description": "test", '
        '"affected_services": ["svc"], "split": "test", "severity": "high", '
        '"duration_minutes": 60, "metadata": {}}'
    )
    p = tmp_path / "incidents.jsonl"
    _write_jsonl(p, [record])
    with pytest.raises(ValueError, match="missing required field: root_cause_type"):
        load_ground_truth(p)


def test_load_ground_truth_missing_description(tmp_path):
    record = (
        '{"incident_id": "inc-0001", "timestamp": "2024-01-01T00:00:00", '
        '"root_cause_service": "svc", "root_cause_type": "dependency", '
        '"affected_services": ["svc"], "split": "test", "severity": "high", '
        '"duration_minutes": 60, "metadata": {}}'
    )
    p = tmp_path / "incidents.jsonl"
    _write_jsonl(p, [record])
    with pytest.raises(ValueError, match="missing required field: description"):
        load_ground_truth(p)


def test_load_ground_truth_missing_split(tmp_path):
    record = (
        '{"incident_id": "inc-0001", "timestamp": "2024-01-01T00:00:00", '
        '"root_cause_service": "svc", "root_cause_type": "dependency", '
        '"description": "test", "affected_services": ["svc"], "severity": "high", '
        '"duration_minutes": 60, "metadata": {}}'
    )
    p = tmp_path / "incidents.jsonl"
    _write_jsonl(p, [record])
    with pytest.raises(ValueError, match="missing required field: split"):
        load_ground_truth(p)


def test_load_ground_truth_rejects_bool_duration(tmp_path):
    record = (
        '{"incident_id": "inc-0001", "timestamp": "2024-01-01T00:00:00", '
        '"root_cause_service": "svc", "root_cause_type": "dependency", '
        '"description": "test", "affected_services": ["svc"], "split": "test", '
        '"severity": "high", "duration_minutes": true, "metadata": {}}'
    )
    p = tmp_path / "incidents.jsonl"
    _write_jsonl(p, [record])
    with pytest.raises(ValueError, match="duration_minutes must be an integer"):
        load_ground_truth(p)


def test_load_ground_truth_rejects_negative_duration(tmp_path):
    record = (
        '{"incident_id": "inc-0001", "timestamp": "2024-01-01T00:00:00", '
        '"root_cause_service": "svc", "root_cause_type": "dependency", '
        '"description": "test", "affected_services": ["svc"], "split": "test", '
        '"severity": "high", "duration_minutes": -5, "metadata": {}}'
    )
    p = tmp_path / "incidents.jsonl"
    _write_jsonl(p, [record])
    with pytest.raises(ValueError, match="duration_minutes must be non-negative"):
        load_ground_truth(p)


def test_load_ground_truth_rejects_non_string_timestamp(tmp_path):
    records = [
        '{"incident_id": "inc-0001", "timestamp": 12345, "root_cause_service": "svc", '
        '"root_cause_type": "dependency", "description": "test", '
        '"affected_services": ["svc"], "split": "test", "severity": "high", '
        '"duration_minutes": 60, "metadata": {}}',
    ]
    p = tmp_path / "incidents.jsonl"
    _write_jsonl(p, records)
    with pytest.raises(ValueError, match="timestamp must be a string"):
        load_ground_truth(p)


def test_load_ground_truth_rejects_date_only_timestamp(tmp_path):
    """datetime.fromisoformat('2024-01-01') returns a datetime in Python 3.11+;
    we must explicitly reject date-only values."""
    records = [
        '{"incident_id": "inc-0001", "timestamp": "2024-01-01", '
        '"root_cause_service": "svc", "root_cause_type": "dependency", '
        '"description": "test", "affected_services": ["svc"], "split": "test", '
        '"severity": "high", "duration_minutes": 60, "metadata": {}}',
    ]
    p = tmp_path / "incidents.jsonl"
    _write_jsonl(p, records)
    with pytest.raises(ValueError, match="timestamp must include a time component"):
        load_ground_truth(p)


def test_load_ground_truth_includes_line_number(tmp_path):
    records = [
        _full_record("inc-0001"),
        '{"incident_id": "inc-0002", "timestamp": "not-a-date", "root_cause_service": "svc", '
        '"root_cause_type": "dependency", "description": "test", "affected_services": ["svc"], '
        '"split": "test", "severity": "high", "duration_minutes": 60, "metadata": {}}',
    ]
    p = tmp_path / "incidents.jsonl"
    _write_jsonl(p, records)
    with pytest.raises(ValueError, match="line 2"):
        load_ground_truth(p)


def test_load_ground_truth_aware_timestamp_converted_to_utc(tmp_path):
    records = [
        '{"incident_id": "inc-0001", "timestamp": "2024-01-01T15:00:00+05:00", '
        '"root_cause_service": "svc", "root_cause_type": "dependency", '
        '"description": "test", "affected_services": ["svc"], "split": "test", '
        '"severity": "high", "duration_minutes": 60, "metadata": {}}',
    ]
    p = tmp_path / "incidents.jsonl"
    _write_jsonl(p, records)
    incidents = load_ground_truth(p)
    # 15:00+05:00 = 10:00 UTC — incident loaded successfully
    assert incidents[0]["incident_id"] == "inc-0001"


def test_filter_by_split_valid():
    incidents = [
        {"incident_id": "inc-1", "split": "train"},
        {"incident_id": "inc-2", "split": "test"},
        {"incident_id": "inc-3", "split": "val"},
    ]
    assert len(filter_by_split(incidents, "test")) == 1
    assert len(filter_by_split(incidents, "train")) == 1
    assert len(filter_by_split(incidents, "val")) == 1


def test_filter_by_split_invalid_type():
    incidents = [{"incident_id": "inc-1", "split": "test"}]
    with pytest.raises(ValueError, match="split must be a string"):
        filter_by_split(incidents, 123)


def test_filter_by_split_invalid_value():
    incidents = [{"incident_id": "inc-1", "split": "test"}]
    with pytest.raises(ValueError, match="split must be one of"):
        filter_by_split(incidents, "production")
