"""Unit tests for Phase 5 evaluation runner."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import Mock, patch

import pytest

from incidentmind.correlation.incident_correlator import IncidentCandidate
from incidentmind.evaluation.runner import EvaluationRunner
from incidentmind.features.windowing import Window, WindowKey


def _base_time() -> datetime:
    return datetime(2024, 1, 1, 10, 0, tzinfo=UTC)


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


def test_runner_constructs_workflow_internally():
    correlator = Mock()
    correlator._fitted = True
    correlator.correlate.return_value = []
    runner = EvaluationRunner(correlator, dependency_graph=Mock(), runbook_rag=Mock())
    assert runner.workflow is not None
    assert runner.integrator is not None


def test_runner_rejects_unfitted_correlator():
    correlator = Mock()
    correlator._fitted = False
    with pytest.raises(ValueError, match="must be fitted"):
        EvaluationRunner(correlator, dependency_graph=Mock(), runbook_rag=Mock())


def test_runner_workflow_failure_does_not_remove_candidate_from_detection():
    """A candidate whose workflow fails still counts toward detection matching.
    With a matching candidate and ground-truth incident, expect TP=1, FP=0, FN=0,
    while workflow_failures=1."""
    base = _base_time()
    c1 = _make_candidate("c1", "api-gateway", base, base + timedelta(minutes=5),
                         origins=["api-gateway"])
    correlator = Mock()
    correlator._fitted = True
    correlator.correlate.return_value = [c1]

    runner = EvaluationRunner(correlator, dependency_graph=Mock(), runbook_rag=Mock())
    runner.workflow = Mock()
    runner.workflow.invoke.return_value = {"status": "failed", "error": "build_context failed"}

    # Ground truth: one incident matching c1's window and service
    gt_records = [
        {
            "incident_id": "i1",
            "timestamp": base.isoformat(),
            "root_cause_service": "api-gateway",
            "root_cause_type": "dependency",
            "description": "test",
            "affected_services": ["api-gateway"],
            "split": "test",
            "severity": "high",
            "duration_minutes": 60,
            "metadata": {},
        }
    ]

    with patch("incidentmind.evaluation.runner.load_ground_truth", return_value=gt_records):
        result = runner.run(test_windows=[], history_windows=[], split="test")

    assert result["n_candidates"] == 1
    assert result["workflow_failures"] == 1
    # Workflow failed, but candidate still matches ground truth → TP=1
    assert result["detection"]["true_positives"] == 1
    assert result["detection"]["false_positives"] == 0
    assert result["detection"]["false_negatives"] == 0
    assert result["n_matched_pairs"] == 1


def test_runner_workflow_success_yields_tp():
    base = _base_time()
    c1 = _make_candidate("c1", "api-gateway", base, base + timedelta(minutes=5),
                         origins=["api-gateway"])
    correlator = Mock()
    correlator._fitted = True
    correlator.correlate.return_value = [c1]

    runner = EvaluationRunner(correlator, dependency_graph=Mock(), runbook_rag=Mock())
    runner.workflow = Mock()
    runner.workflow.invoke.return_value = {
        "status": "ingested",
        "context": Mock(all_retrieved_chunks=[]),
        "error": None,
    }

    gt_records = [
        {
            "incident_id": "i1",
            "timestamp": base.isoformat(),
            "root_cause_service": "api-gateway",
            "root_cause_type": "dependency",
            "description": "test",
            "affected_services": ["api-gateway"],
            "split": "test",
            "severity": "high",
            "duration_minutes": 60,
            "metadata": {},
        }
    ]

    with patch("incidentmind.evaluation.runner.load_ground_truth", return_value=gt_records):
        result = runner.run(test_windows=[], history_windows=[], split="test")

    assert result["n_candidates"] == 1
    assert result["workflow_failures"] == 0
    assert result["detection"]["true_positives"] == 1
    assert result["detection"]["false_positives"] == 0
    assert result["detection"]["false_negatives"] == 0
    assert result["n_matched_pairs"] == 1


def test_runner_rag_uses_all_retrieved_chunks():
    base = _base_time()
    c1 = _make_candidate("c1", "api-gateway", base, base + timedelta(minutes=5),
                         origins=["api-gateway"])
    correlator = Mock()
    correlator._fitted = True
    correlator.correlate.return_value = [c1]

    runner = EvaluationRunner(correlator, dependency_graph=Mock(), runbook_rag=Mock())

    captured_chunks = []

    def mock_invoke(state):
        captured_chunks.append(state["candidate"].incident_id)
        ctx = Mock()
        ctx.all_retrieved_chunks = []
        return {"status": "ingested", "context": ctx, "error": None}

    runner.workflow = Mock()
    runner.workflow.invoke = mock_invoke

    gt_records = [
        {
            "incident_id": "i1",
            "timestamp": base.isoformat(),
            "root_cause_service": "api-gateway",
            "root_cause_type": "dependency",
            "description": "test",
            "affected_services": ["api-gateway"],
            "split": "test",
            "severity": "high",
            "duration_minutes": 60,
            "metadata": {},
        }
    ]

    with patch("incidentmind.evaluation.runner.load_ground_truth", return_value=gt_records):
        result = runner.run(test_windows=[], history_windows=[], split="test")

    assert captured_chunks == ["c1"]
    assert result["n_matched_pairs"] == 1


def test_runner_empty_evaluation_set():
    correlator = Mock()
    correlator._fitted = True
    correlator.correlate.return_value = []
    runner = EvaluationRunner(correlator, dependency_graph=Mock(), runbook_rag=Mock())

    with patch("incidentmind.evaluation.runner.load_ground_truth", return_value=[]):
        result = runner.run(test_windows=[], history_windows=[], split="test")

    assert result["n_candidates"] == 0
    assert result["n_ground_truth"] == 0
    assert result["detection"]["precision"] == 0.0
    assert result["workflow_failures"] == 0


def test_runner_ground_truth_loaded_after_workflow():
    """Ground truth must be loaded only after correlation and workflow execution.
    Exact order: correlation → workflow execution → ground-truth loading."""
    base = _base_time()
    c1 = _make_candidate("c1", "api-gateway", base, base + timedelta(minutes=5))
    correlator = Mock()
    correlator._fitted = True
    correlator.correlate.return_value = [c1]

    call_order = []

    def tracking_correlate(test_windows, history_windows=None):
        call_order.append("correlate")
        return [c1]

    def tracking_invoke(state):
        call_order.append("workflow_invoke")
        return {
            "status": "ingested",
            "context": Mock(all_retrieved_chunks=[]),
            "error": None,
        }

    def tracking_load_ground_truth(path=None):
        call_order.append("load_ground_truth")
        return []

    correlator.correlate = tracking_correlate
    runner = EvaluationRunner(correlator, dependency_graph=Mock(), runbook_rag=Mock())
    runner.workflow = Mock()
    runner.workflow.invoke = tracking_invoke

    with patch("incidentmind.evaluation.runner.load_ground_truth", side_effect=tracking_load_ground_truth):
        runner.run(test_windows=[], history_windows=[], split="test")

    assert call_order == ["correlate", "workflow_invoke", "load_ground_truth"]
