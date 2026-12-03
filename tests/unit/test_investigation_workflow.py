"""Unit tests for the Phase 4 LangGraph investigation workflow."""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import Mock

import pytest
from langgraph.graph import END
from langgraph.graph.state import CompiledStateGraph

from incidentmind.context.incident_context import (
    IncidentContextIntegrator,
    IncidentInvestigationContext,
    RunbookEvidence,
)
from incidentmind.correlation.incident_correlator import AnomalyEvent, IncidentCandidate
from incidentmind.features.windowing import Window, WindowKey
from incidentmind.rag.runbook_rag import RetrievalResult, RunbookChunk
from incidentmind.workflow.investigation import (
    InvestigationState,
    _make_build_context_node,
    _route_assess,
    _route_build,
    _route_form,
    _route_ingest,
    assess_evidence,
    build_workflow,
    form_hypotheses,
    ingest_candidate,
)


def _window() -> Window:
    return Window(
        key=WindowKey(start_iso="2026-01-01T00:00:00", service="api-gateway"),
        start_ts=datetime(2026, 1, 1, tzinfo=UTC),
        end_ts=datetime(2026, 1, 1, 0, 5, tzinfo=UTC),
        logs=[],
        metrics=[],
        deployments=[],
    )


def _candidate() -> IncidentCandidate:
    return IncidentCandidate(
        incident_id="inc:aaa",
        start_ts=datetime(2026, 1, 1, tzinfo=UTC),
        end_ts=datetime(2026, 1, 1, 0, 10, tzinfo=UTC),
        affected_services=["api-gateway", "payment-service"],
        anomaly_events=[],
        possible_originating_services=["api-gateway"],
        confidence_score=0.75,
        evidence={},
    )


def _context() -> IncidentInvestigationContext:
    window = _window()
    event = AnomalyEvent(
        event_id="evt:api-gateway",
        window=window,
        service="api-gateway",
        start_ts=datetime(2026, 1, 1, tzinfo=UTC),
        end_ts=datetime(2026, 1, 1, 0, 5, tzinfo=UTC),
        anomaly_score=0.5,
        is_anomaly=True,
    )
    chunk = RunbookChunk(
        chunk_id="rb:api-gateway#symptoms#0",
        runbook_id="rb:api-gateway",
        service="api-gateway",
        section="symptoms",
        text="upstream timeout",
        source_file="api-gateway.md",
        chunk_index=0,
    )
    result = RetrievalResult(chunk=chunk, score=0.9)
    return IncidentInvestigationContext(
        incident_id="inc:aaa",
        start_ts=datetime(2026, 1, 1, tzinfo=UTC),
        end_ts=datetime(2026, 1, 1, 0, 10, tzinfo=UTC),
        affected_services=["api-gateway", "payment-service"],
        possible_originating_services=["api-gateway"],
        confidence_score=0.75,
        anomaly_events=[event],
        service_dependencies={},
        runbook_evidence={
            "api-gateway": [RunbookEvidence(service="api-gateway", query="q", results=[result])],
            "payment-service": [],
        },
        all_retrieved_chunks=[result],
    )


def test_build_workflow_returns_compiled_graph():
    integrator = Mock(spec=IncidentContextIntegrator)
    graph = build_workflow(integrator)
    assert isinstance(graph, CompiledStateGraph)


def test_integrator_not_a_declared_state_field():
    assert "_integrator" not in InvestigationState.__annotations__


def test_integrator_captured_in_closure():
    expected_context = _context()
    integrator = Mock(spec=IncidentContextIntegrator)
    integrator.build_context.return_value = expected_context
    node = _make_build_context_node(integrator)
    state: InvestigationState = {"candidate": _candidate()}
    result = node(state)
    integrator.build_context.assert_called_once_with(state["candidate"])
    assert "_integrator" not in state
    assert result["context"] is expected_context


def test_assess_evidence_routes_to_finalize_not_build_context():
    assert _route_assess({"error": None}) == "finalize"
    assert _route_assess({"error": None}) != "build_context"


@pytest.mark.parametrize(
    "route,failed_state",
    [
        (_route_ingest, {"error": "boom"}),
        (_route_build, {"error": "boom"}),
        (_route_form, {"error": "boom"}),
        (_route_assess, {"error": "boom"}),
    ],
)
def test_failures_route_to_end(route, failed_state):
    assert route(failed_state) is END


@pytest.mark.parametrize(
    "route,ok_state,expected",
    [
        (_route_ingest, {"error": None}, "build_context"),
        (_route_build, {"error": None}, "form_hypotheses"),
        (_route_form, {"error": None}, "assess_evidence"),
        (_route_assess, {"error": None}, "finalize"),
    ],
)
def test_success_routes_to_next_node(route, ok_state, expected):
    assert route(ok_state) == expected


def test_end_to_end_successful_execution():
    expected_context = _context()
    integrator = Mock(spec=IncidentContextIntegrator)
    integrator.build_context.return_value = expected_context
    graph = build_workflow(integrator)
    state: InvestigationState = {"candidate": _candidate()}
    result = graph.invoke(state)
    assert result["status"] == "finalized"
    assert result["error"] is None
    assert result["verdict"]["status"] == "completed"
    assert result["original_confidence_score"] == 0.75
    assert result["context"] is expected_context
    assert {h["service"] for h in result["hypotheses"]} == {"api-gateway", "payment-service"}


def test_missing_candidate_routes_to_end():
    integrator = Mock(spec=IncidentContextIntegrator)
    graph = build_workflow(integrator)
    state: InvestigationState = {}
    result = graph.invoke(state)
    assert result["status"] == "failed"
    assert "missing candidate" in result["error"]
    integrator.build_context.assert_not_called()


def test_integrator_exception_routes_to_end():
    integrator = Mock(spec=IncidentContextIntegrator)
    integrator.build_context.side_effect = RuntimeError("rag down")
    graph = build_workflow(integrator)
    state: InvestigationState = {"candidate": _candidate()}
    result = graph.invoke(state)
    assert result["status"] == "failed"
    assert "build_context failed" in result["error"]
    assert "rag down" in result["error"]


def test_integrator_invalid_context_routes_to_end():
    integrator = Mock(spec=IncidentContextIntegrator)
    invalid_context = Mock(spec=IncidentInvestigationContext)
    invalid_context.possible_originating_services = None
    invalid_context.affected_services = ["payment-service"]
    invalid_context.anomaly_events = []
    invalid_context.runbook_evidence = {}
    invalid_context.incident_id = "inc:x"
    integrator.build_context.return_value = invalid_context
    graph = build_workflow(integrator)
    state: InvestigationState = {"candidate": _candidate()}
    result = graph.invoke(state)
    assert result["status"] == "failed"
    assert "form_hypotheses failed" in result["error"]
    assert result["error"] is not None


def test_supporting_evidence_references_actual_ids():
    context = _context()
    state: InvestigationState = {"context": context}
    result = form_hypotheses(state)
    hypotheses = {h["service"]: h for h in result["hypotheses"]}
    ag = hypotheses["api-gateway"]
    assert "evt:api-gateway" in ag["supporting_evidence"]
    assert "rb:api-gateway#symptoms#0" in ag["supporting_evidence"]
    assert ag["contradicting_evidence"] == []
    ps = hypotheses["payment-service"]
    assert ps["supporting_evidence"] == []
    assert ps["contradicting_evidence"] == []


def test_chunk_attribution_uses_chunk_service_not_query_key():
    window = _window()
    event = AnomalyEvent(
        event_id="evt:api-gateway",
        window=window,
        service="api-gateway",
        start_ts=datetime(2026, 1, 1, tzinfo=UTC),
        end_ts=datetime(2026, 1, 1, 0, 5, tzinfo=UTC),
        anomaly_score=0.5,
        is_anomaly=True,
    )
    chunk = RunbookChunk(
        chunk_id="rb:payment-service#symptoms#0",
        runbook_id="rb:payment-service",
        service="payment-service",
        section="symptoms",
        text="payment timeout",
        source_file="payment-service.md",
        chunk_index=0,
    )
    result = RetrievalResult(chunk=chunk, score=0.9)
    context = IncidentInvestigationContext(
        incident_id="inc:aaa",
        start_ts=datetime(2026, 1, 1, tzinfo=UTC),
        end_ts=datetime(2026, 1, 1, 0, 10, tzinfo=UTC),
        affected_services=["api-gateway", "payment-service"],
        possible_originating_services=["api-gateway"],
        confidence_score=0.75,
        anomaly_events=[event],
        service_dependencies={},
        runbook_evidence={
            "api-gateway": [RunbookEvidence(service="api-gateway", query="q", results=[result])],
            "payment-service": [],
        },
        all_retrieved_chunks=[result],
    )
    state: InvestigationState = {"context": context}
    result_state = form_hypotheses(state)
    hypotheses = {h["service"]: h for h in result_state["hypotheses"]}
    assert "rb:payment-service#symptoms#0" in hypotheses["payment-service"]["supporting_evidence"]
    assert "rb:payment-service#symptoms#0" not in hypotheses["api-gateway"]["supporting_evidence"]
    assert hypotheses["api-gateway"]["contradicting_evidence"] == []
    assert hypotheses["payment-service"]["contradicting_evidence"] == []


def test_assess_evidence_coverage_uses_chunk_service_not_query_key():
    window = _window()
    event = AnomalyEvent(
        event_id="evt:api-gateway",
        window=window,
        service="api-gateway",
        start_ts=datetime(2026, 1, 1, tzinfo=UTC),
        end_ts=datetime(2026, 1, 1, 0, 5, tzinfo=UTC),
        anomaly_score=0.5,
        is_anomaly=True,
    )
    chunk = RunbookChunk(
        chunk_id="rb:payment-service#symptoms#0",
        runbook_id="rb:payment-service",
        service="payment-service",
        section="symptoms",
        text="payment timeout",
        source_file="payment-service.md",
        chunk_index=0,
    )
    result = RetrievalResult(chunk=chunk, score=0.9)
    context = IncidentInvestigationContext(
        incident_id="inc:aaa",
        start_ts=datetime(2026, 1, 1, tzinfo=UTC),
        end_ts=datetime(2026, 1, 1, 0, 10, tzinfo=UTC),
        affected_services=["api-gateway", "payment-service"],
        possible_originating_services=["api-gateway"],
        confidence_score=0.75,
        anomaly_events=[event],
        service_dependencies={},
        runbook_evidence={
            "api-gateway": [RunbookEvidence(service="api-gateway", query="q", results=[result])],
            "payment-service": [],
        },
        all_retrieved_chunks=[result],
    )
    state: InvestigationState = {
        "context": context,
        "original_confidence_score": 0.75,
    }
    result = assess_evidence(state)
    assessment = result["assessment"]
    assert "api-gateway" in assessment["missing_runbook_evidence"]
    assert "payment-service" not in assessment["missing_runbook_evidence"]


def test_hypothesis_fields_exact():
    context = _context()
    state: InvestigationState = {"context": context}
    result = form_hypotheses(state)
    expected_keys = {
        "service",
        "statement",
        "supporting_evidence",
        "contradicting_evidence",
        "limitations",
    }
    for h in result["hypotheses"]:
        assert set(h.keys()) == expected_keys
        assert h["contradicting_evidence"] == []
        assert isinstance(h["statement"], str) and h["statement"]
        assert isinstance(h["limitations"], list) and all(
            isinstance(x, str) for x in h["limitations"]
        )


def test_hypothesis_statement_distinguishes_origin_from_affected():
    context = _context()
    state: InvestigationState = {"context": context}
    result = form_hypotheses(state)
    hypotheses = {h["service"]: h for h in result["hypotheses"]}
    assert "possible origin, not confirmed root cause" in hypotheses["api-gateway"]["statement"]
    assert "affected investigation lead, not presumed origin" in hypotheses["payment-service"]["statement"]
    assert "root cause" not in hypotheses["payment-service"]["statement"].lower()


def test_missing_runbook_evidence_includes_no_entry_and_empty_results():
    context = _context()
    state: InvestigationState = {
        "context": context,
        "original_confidence_score": 0.75,
    }
    result = assess_evidence(state)
    assessment = result["assessment"]
    assert "payment-service" in assessment["missing_runbook_evidence"]
    assert "api-gateway" not in assessment["missing_runbook_evidence"]


def test_missing_runbook_evidence_no_entry_at_all():
    context = _context()
    del context.runbook_evidence["payment-service"]
    state: InvestigationState = {
        "context": context,
        "original_confidence_score": 0.75,
    }
    result = assess_evidence(state)
    assessment = result["assessment"]
    assert "payment-service" in assessment["missing_runbook_evidence"]


def test_original_confidence_score_preserved_directly():
    context = _context()
    state: InvestigationState = {
        "context": context,
        "original_confidence_score": 0.75,
    }
    result = assess_evidence(state)
    assert result["assessment"]["original_confidence_score"] == 0.75
    assert result["assessment"]["confidence_score"] == 0.75


def test_nodes_return_partial_updates_without_mutation():
    state: InvestigationState = {"candidate": _candidate()}
    before = dict(state)
    result = ingest_candidate(state)
    assert state == before
    assert set(result) <= {"original_confidence_score", "status", "error"}
    assert result["original_confidence_score"] == 0.75
    assert result["status"] == "ingested"
    assert result["error"] is None
