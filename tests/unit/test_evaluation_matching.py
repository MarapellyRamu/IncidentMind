"""Unit tests for Phase 5 evaluation matching."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

import pytest

from incidentmind.correlation.incident_correlator import IncidentCandidate
from incidentmind.evaluation.dataset import GroundTruthIncident
from incidentmind.evaluation.matching import match_candidates_to_incidents
from incidentmind.features.windowing import Window, WindowKey


def _make_candidate(incident_id: str, service: str, start: datetime, end: datetime,
                    origins: list[str] | None = None) -> IncidentCandidate:
    Window(
        key=WindowKey(start_iso=start.isoformat(), service=service),
        start_ts=start,
        end_ts=end,
        logs=[],
        metrics=[],
        deployments=[],
    )
    return IncidentCandidate(
        incident_id=incident_id,
        start_ts=start,
        end_ts=end,
        affected_services=[service],
        anomaly_events=[],
        possible_originating_services=origins or [],
        confidence_score=0.5,
        evidence={},
    )


def _make_incident(incident_id: str, service: str, start: datetime,
                   affected: list[str] | None = None,
                   duration: int = 60) -> GroundTruthIncident:
    return {
        "incident_id": incident_id,
        "timestamp": start.isoformat(),
        "root_cause_service": service,
        "root_cause_type": "dependency",
        "description": "test",
        "affected_services": affected or [service],
        "split": "test",
        "severity": "high",
        "duration_minutes": duration,
        "metadata": {},
    }


def _base_time() -> datetime:
    return datetime(2024, 1, 1, 10, 0, tzinfo=UTC)


def test_match_one_to_one():
    base = _base_time()
    c1 = _make_candidate("c1", "api-gateway", base, base + timedelta(minutes=5))
    c2 = _make_candidate("c2", "payment-service", base + timedelta(minutes=10), base + timedelta(minutes=15))
    i1 = _make_incident("i1", "api-gateway", base)
    i2 = _make_incident("i2", "payment-service", base + timedelta(minutes=10))

    result = match_candidates_to_incidents([c1, c2], [i1, i2])
    assert len(result.pairs) == 2
    assert {p.candidate_id for p in result.pairs} == {"c1", "c2"}
    assert {p.ground_truth_incident_id for p in result.pairs} == {"i1", "i2"}


def test_match_greedy_counterexample_requires_maximum_cardinality():
    """Greedy would match C1→I1 (earlier sort key), leaving C2 unmatched and I2 unmatched.
    Maximum-cardinality matching finds C1→I2, C2→I1 → 2 matches."""
    base = _base_time()
    # C1 can match both I1 and I2 (overlapping windows, shared services)
    c1 = _make_candidate("c1", "api-gateway", base, base + timedelta(minutes=30),
                         origins=["api-gateway"])
    # C2 can only match I1
    c2 = _make_candidate("c2", "api-gateway", base + timedelta(minutes=5), base + timedelta(minutes=10),
                         origins=["api-gateway"])
    i1 = _make_incident("i1", "api-gateway", base)
    i2 = _make_incident("i2", "api-gateway", base + timedelta(minutes=15))

    result = match_candidates_to_incidents([c1, c2], [i1, i2])
    # Maximum cardinality = 2 matches (greedy would get 1)
    assert len(result.pairs) == 2
    pair_map = {p.candidate_id: p.ground_truth_incident_id for p in result.pairs}
    assert set(pair_map.keys()) == {"c1", "c2"}
    assert set(pair_map.values()) == {"i1", "i2"}


def test_match_unique_ids_accepted():
    """Unique candidate and incident IDs pass duplicate-ID validation."""
    base = _base_time()
    c1 = _make_candidate("c1", "api-gateway", base, base + timedelta(minutes=5))
    c2 = _make_candidate("c2", "payment-service", base + timedelta(minutes=10), base + timedelta(minutes=15))
    i1 = _make_incident("i1", "api-gateway", base)
    i2 = _make_incident("i2", "payment-service", base + timedelta(minutes=10))

    result = match_candidates_to_incidents([c1, c2], [i1, i2])
    assert len(result.pairs) == 2


def test_match_duplicate_candidate_ids_rejected():
    base = _base_time()
    c1 = _make_candidate("c1", "api-gateway", base, base + timedelta(minutes=5))
    c1_dup = _make_candidate("c1", "api-gateway", base, base + timedelta(minutes=5))
    i1 = _make_incident("i1", "api-gateway", base)

    with pytest.raises(ValueError, match="duplicate candidate IDs"):
        match_candidates_to_incidents([c1, c1_dup], [i1])


def test_match_duplicate_incident_ids_rejected():
    base = _base_time()
    c1 = _make_candidate("c1", "api-gateway", base, base + timedelta(minutes=5))
    i1 = _make_incident("i1", "api-gateway", base)
    i1_dup = _make_incident("i1", "api-gateway", base)

    with pytest.raises(ValueError, match="duplicate ground-truth incident IDs"):
        match_candidates_to_incidents([c1], [i1, i1_dup])


def test_match_ambiguous_multiple_optimal_pairings_deterministic():
    """Two candidates can match two incidents in two ways with equal cardinality.
    Deterministic tie-breaking must produce the same result regardless of input order."""
    base = _base_time()
    # C1 and C2 both overlap I1 and I2 (same service, overlapping windows)
    c1 = _make_candidate("c1", "api-gateway", base, base + timedelta(minutes=30))
    c2 = _make_candidate("c2", "api-gateway", base, base + timedelta(minutes=30))
    i1 = _make_incident("i1", "api-gateway", base)
    i2 = _make_incident("i2", "api-gateway", base + timedelta(minutes=5))

    result_forward = match_candidates_to_incidents([c1, c2], [i1, i2])
    result_reverse = match_candidates_to_incidents([c2, c1], [i2, i1])

    pairs_fwd = {(p.candidate_id, p.ground_truth_incident_id) for p in result_forward.pairs}
    pairs_rev = {(p.candidate_id, p.ground_truth_incident_id) for p in result_reverse.pairs}
    assert pairs_fwd == pairs_rev
    assert len(result_forward.pairs) == 2


def test_match_reverse_input_order_identical_pairs():
    base = _base_time()
    c1 = _make_candidate("c1", "api-gateway", base, base + timedelta(minutes=5))
    c2 = _make_candidate("c2", "payment-service", base + timedelta(minutes=10), base + timedelta(minutes=15))
    i1 = _make_incident("i1", "api-gateway", base)
    i2 = _make_incident("i2", "payment-service", base + timedelta(minutes=10))

    result_forward = match_candidates_to_incidents([c1, c2], [i1, i2])
    result_reverse = match_candidates_to_incidents([c2, c1], [i2, i1])

    pairs_fwd = {(p.candidate_id, p.ground_truth_incident_id) for p in result_forward.pairs}
    pairs_rev = {(p.candidate_id, p.ground_truth_incident_id) for p in result_reverse.pairs}
    assert pairs_fwd == pairs_rev


def test_match_timezone_aware_candidate_timestamps():
    """Candidate timestamps with timezone offsets are normalized to UTC-naive
    before matching."""
    base_naive = datetime(2024, 1, 1, 10, 0)
    base_aware = datetime(2024, 1, 1, 15, 0, tzinfo=timezone(timedelta(hours=5)))  # = 10:00 UTC

    c1 = _make_candidate("c1", "api-gateway", base_aware, base_aware + timedelta(minutes=5))
    i1 = _make_incident("i1", "api-gateway", base_naive)

    result = match_candidates_to_incidents([c1], [i1])
    assert len(result.pairs) == 1
    # Matched pair timestamps are UTC-naive
    assert result.pairs[0].candidate_start.tzinfo is None
    assert result.pairs[0].incident_start.tzinfo is None


def test_match_mixed_timezone_offsets():
    """Candidates and incidents with different timezone offsets that resolve
    to the same UTC time are matched."""
    base_utc = datetime(2024, 1, 1, 10, 0, tzinfo=UTC)
    base_est = datetime(2024, 1, 1, 5, 0, tzinfo=timezone(timedelta(hours=-5)))  # = 10:00 UTC

    c1 = _make_candidate("c1", "api-gateway", base_utc, base_utc + timedelta(minutes=5))
    i1 = _make_incident("i1", "api-gateway", base_est)

    result = match_candidates_to_incidents([c1], [i1])
    assert len(result.pairs) == 1


def test_match_no_overlap_returns_empty():
    base = _base_time()
    c1 = _make_candidate("c1", "api-gateway", base, base + timedelta(minutes=5))
    i1 = _make_incident("i1", "payment-service", base + timedelta(hours=1))

    result = match_candidates_to_incidents([c1], [i1])
    assert len(result.pairs) == 0
    assert len(result.unmatched_candidates) == 1
    assert len(result.unmatched_incidents) == 1


def test_match_no_shared_service_returns_empty():
    base = _base_time()
    c1 = _make_candidate("c1", "api-gateway", base, base + timedelta(minutes=5))
    i1 = _make_incident("i1", "payment-service", base)

    result = match_candidates_to_incidents([c1], [i1])
    assert len(result.pairs) == 0


def test_match_empty_inputs():
    result = match_candidates_to_incidents([], [])
    assert len(result.pairs) == 0
    assert len(result.unmatched_candidates) == 0
    assert len(result.unmatched_incidents) == 0
