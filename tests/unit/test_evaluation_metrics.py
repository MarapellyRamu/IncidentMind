"""Unit tests for Phase 5 evaluation metrics."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from incidentmind.evaluation.dataset import GroundTruthIncident
from incidentmind.evaluation.matching import MatchedPair, MatchResult
from incidentmind.evaluation.metrics import (
    compute_detection_metrics,
    compute_onset_delay,
    compute_origin_accuracy,
    compute_rag_metrics,
)


def _base_time() -> datetime:
    return datetime(2024, 1, 1, 10, 0, tzinfo=UTC)


def _make_pair(candidate_id: str, incident_id: str, start_offset_minutes: int = 0,
               origins: list[str] | None = None, root_cause: str = "api-gateway") -> MatchedPair:
    base = _base_time()
    cand_start = base + timedelta(minutes=start_offset_minutes)
    inc_start = base
    return MatchedPair(
        candidate_id=candidate_id,
        ground_truth_incident_id=incident_id,
        candidate_start=cand_start,
        candidate_end=cand_start + timedelta(minutes=5),
        incident_start=inc_start,
        incident_end=inc_start + timedelta(minutes=60),
        possible_originating_services=origins or [],
        root_cause_service=root_cause,
    )


def _make_incident(incident_id: str, root_cause_service: str) -> GroundTruthIncident:
    return {
        "incident_id": incident_id,
        "timestamp": _base_time().isoformat(),
        "root_cause_service": root_cause_service,
        "root_cause_type": "dependency",
        "description": "test",
        "affected_services": [root_cause_service],
        "split": "test",
        "severity": "high",
        "duration_minutes": 60,
        "metadata": {},
    }


def test_detection_metrics_perfect():
    pair = _make_pair("c1", "i1", origins=["api-gateway"], root_cause="api-gateway")
    result = MatchResult(pairs=[pair], unmatched_candidates=[], unmatched_incidents=[])
    metrics = compute_detection_metrics(result, n_candidates=1, n_ground_truth=1)
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["true_positives"] == 1
    assert metrics["false_positives"] == 0
    assert metrics["false_negatives"] == 0


def test_detection_metrics_false_positives():
    pair = _make_pair("c1", "i1", origins=["api-gateway"], root_cause="api-gateway")
    result = MatchResult(pairs=[pair], unmatched_candidates=[], unmatched_incidents=[])
    # 3 candidates, 1 matched → 2 FP; 1 ground truth, 1 matched → 0 FN
    metrics = compute_detection_metrics(result, n_candidates=3, n_ground_truth=1)
    assert metrics["precision"] == round(1 / 3, 4)
    assert metrics["recall"] == 1.0
    assert metrics["false_positives"] == 2


def test_detection_metrics_false_negatives():
    pair = _make_pair("c1", "i1", origins=["api-gateway"], root_cause="api-gateway")
    result = MatchResult(pairs=[pair], unmatched_candidates=[], unmatched_incidents=[])
    # 1 candidate, 1 matched → 0 FP; 3 ground truth, 1 matched → 2 FN
    metrics = compute_detection_metrics(result, n_candidates=1, n_ground_truth=3)
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == round(1 / 3, 4)
    assert metrics["false_negatives"] == 2


def test_detection_metrics_zero_candidates():
    result = MatchResult(pairs=[], unmatched_candidates=[], unmatched_incidents=[])
    metrics = compute_detection_metrics(result, n_candidates=0, n_ground_truth=0)
    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["f1"] == 0.0


def test_detection_metrics_rejects_pairs_exceeding_candidates():
    pair = _make_pair("c1", "i1")
    result = MatchResult(pairs=[pair], unmatched_candidates=[], unmatched_incidents=[])
    with pytest.raises(ValueError, match="matched pairs.*cannot exceed n_candidates"):
        compute_detection_metrics(result, n_candidates=0, n_ground_truth=1)


def test_detection_metrics_rejects_pairs_exceeding_ground_truth():
    pair = _make_pair("c1", "i1")
    result = MatchResult(pairs=[pair], unmatched_candidates=[], unmatched_incidents=[])
    with pytest.raises(ValueError, match="matched pairs.*cannot exceed n_ground_truth"):
        compute_detection_metrics(result, n_candidates=1, n_ground_truth=0)


def test_origin_accuracy_perfect():
    pair = _make_pair("c1", "i1", origins=["api-gateway"], root_cause="api-gateway")
    result = MatchResult(pairs=[pair], unmatched_candidates=[], unmatched_incidents=[])
    metrics = compute_origin_accuracy(result)
    assert metrics["origin_accuracy"] == 1.0
    assert metrics["correct_origins"] == 1
    assert metrics["total_detected"] == 1


def test_origin_accuracy_wrong_origin():
    pair = _make_pair("c1", "i1", origins=["payment-service"], root_cause="api-gateway")
    result = MatchResult(pairs=[pair], unmatched_candidates=[], unmatched_incidents=[])
    metrics = compute_origin_accuracy(result)
    assert metrics["origin_accuracy"] == 0.0
    assert metrics["correct_origins"] == 0


def test_origin_accuracy_empty():
    result = MatchResult(pairs=[], unmatched_candidates=[], unmatched_incidents=[])
    metrics = compute_origin_accuracy(result)
    assert metrics["origin_accuracy"] == 0.0
    assert metrics["total_detected"] == 0


def test_rag_metrics_perfect():
    retrievals = {"i1": ["api-gateway", "payment-service"]}
    incidents = [_make_incident("i1", "api-gateway")]
    metrics = compute_rag_metrics(retrievals, incidents, k=5)
    assert metrics["rag_recall@5"] == 1.0
    assert metrics["rag_mrr"] == 1.0
    assert metrics["n_matched_pairs"] == 1


def test_rag_metrics_not_in_top_k():
    retrievals = {"i1": ["payment-service", "notification-service", "inventory-service"]}
    incidents = [_make_incident("i1", "api-gateway")]
    metrics = compute_rag_metrics(retrievals, incidents, k=3)
    assert metrics["rag_recall@3"] == 0.0
    assert metrics["rag_mrr"] == 0.0


def test_rag_metrics_mrr_rank():
    # root service at position 3 → MRR = 1/3
    retrievals = {"i1": ["payment-service", "notification-service", "api-gateway"]}
    incidents = [_make_incident("i1", "api-gateway")]
    metrics = compute_rag_metrics(retrievals, incidents, k=5)
    assert metrics["rag_mrr"] == round(1 / 3, 4)


def test_rag_metrics_k_must_be_positive_int():
    retrievals = {}
    incidents = []
    with pytest.raises(ValueError, match="k must be positive"):
        compute_rag_metrics(retrievals, incidents, k=0)
    with pytest.raises(ValueError, match="k must be an integer"):
        compute_rag_metrics(retrievals, incidents, k=True)
    with pytest.raises(ValueError, match="k must be an integer"):
        compute_rag_metrics(retrievals, incidents, k=2.5)


def test_rag_metrics_undetected_excluded():
    # Only incidents with retrieval data are passed to compute_rag_metrics
    # (caller filters out undetected/workflow-failed incidents)
    retrievals = {"i1": ["api-gateway"]}
    incidents = [
        _make_incident("i1", "api-gateway"),
    ]
    metrics = compute_rag_metrics(retrievals, incidents, k=5)
    assert metrics["n_matched_pairs"] == 1
    assert metrics["rag_recall@5"] == 1.0


def test_onset_delay_positive():
    base = _base_time()
    pair = MatchedPair(
        candidate_id="c1",
        ground_truth_incident_id="i1",
        candidate_start=base + timedelta(minutes=10),
        candidate_end=base + timedelta(minutes=15),
        incident_start=base,
        incident_end=base + timedelta(minutes=60),
        possible_originating_services=[],
        root_cause_service="api-gateway",
    )
    result = MatchResult(pairs=[pair], unmatched_candidates=[], unmatched_incidents=[])
    metrics = compute_onset_delay(result)
    assert metrics["mean_onset_delay_min"] == 10.0
    assert metrics["median_onset_delay_min"] == 10.0
    assert metrics["n_onset_delays"] == 1


def test_onset_delay_negative_excluded():
    base = _base_time()
    pair = MatchedPair(
        candidate_id="c1",
        ground_truth_incident_id="i1",
        candidate_start=base - timedelta(minutes=5),  # before incident start
        candidate_end=base,
        incident_start=base,
        incident_end=base + timedelta(minutes=60),
        possible_originating_services=[],
        root_cause_service="api-gateway",
    )
    result = MatchResult(pairs=[pair], unmatched_candidates=[], unmatched_incidents=[])
    metrics = compute_onset_delay(result)
    assert metrics["n_onset_delays"] == 0
    assert metrics["mean_onset_delay_min"] == 0.0
