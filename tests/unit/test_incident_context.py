"""Unit tests for IncidentContextIntegrator (Phase 3 Batch 4)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from incidentmind.context.incident_context import (
    IncidentContextIntegrator,
    IncidentInvestigationContext,
    RunbookEvidence,
    ServiceDependencyContext,
)
from incidentmind.correlation.incident_correlator import (
    AnomalyEvent,
    IncidentCandidate,
)
from incidentmind.data.service_topology import generate_topology
from incidentmind.features.windowing import Window, WindowKey
from incidentmind.graph.service_dependency_graph import ServiceDependencyGraph
from incidentmind.rag.runbook_rag import RetrievalResult, RunbookRAG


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


def _make_candidate(
    incident_id: str = "inc:test123",
    start_ts: datetime | None = None,
    end_ts: datetime | None = None,
    affected_services: list[str] | None = None,
    anomaly_events: list[AnomalyEvent] | None = None,
    possible_originating_services: list[str] | None = None,
    confidence_score: float = 0.5,
    evidence: dict[str, list[Window]] | None = None,
) -> IncidentCandidate:
    base = datetime(2024, 1, 1, tzinfo=UTC)
    return IncidentCandidate(
        incident_id=incident_id,
        start_ts=start_ts or base,
        end_ts=end_ts or base + timedelta(minutes=10),
        affected_services=list(affected_services or []),
        anomaly_events=list(anomaly_events or []),
        possible_originating_services=list(possible_originating_services or []),
        confidence_score=confidence_score,
        evidence=dict(evidence or {}),
    )


def _make_graph() -> ServiceDependencyGraph:
    return ServiceDependencyGraph(generate_topology(seed=42))


class _EmptyRagStub:
    """Stub RAG whose query() always returns an empty list."""

    def query(self, query: str) -> list[RetrievalResult]:
        return []


def _indexed_rag() -> RunbookRAG:
    rag = RunbookRAG(top_k=5)
    rag.index(Path("data/runbooks"))
    return rag


def _make_event(
    service: str,
    start_minute: int,
    *,
    logs: list[str] | None = None,
    metrics: list[dict[str, object]] | None = None,
    anomaly_score: float = 0.85,
    event_id: str = "evt:0001",
) -> AnomalyEvent:
    window = _make_window(service, start_minute, logs=logs, metrics=metrics)
    return AnomalyEvent(
        event_id=event_id,
        window=window,
        service=service,
        start_ts=window.start_ts,
        end_ts=window.end_ts,
        anomaly_score=anomaly_score,
        is_anomaly=True,
    )


# 1. Correct context fields.


def test_context_fields_match_candidate() -> None:
    graph = _make_graph()
    rag = _indexed_rag()
    integrator = IncidentContextIntegrator(graph, rag)

    window_a = _make_window("api-gateway", 0, logs=["upstream timeout"])
    window_b = _make_window("payment-service", 3, logs=["payment declined"])
    events = [
        _make_event("api-gateway", 0, logs=["upstream timeout"], event_id="evt-a"),
        _make_event("payment-service", 3, logs=["payment declined"], event_id="evt-b"),
    ]
    candidate = _make_candidate(
        incident_id="inc:abc123",
        affected_services=["api-gateway", "payment-service"],
        anomaly_events=events,
        possible_originating_services=["api-gateway"],
        confidence_score=0.72,
        evidence={
            "api-gateway": [window_a],
            "payment-service": [window_b],
        },
    )

    context = integrator.build_context(candidate)

    assert isinstance(context, IncidentInvestigationContext)
    assert context.incident_id == "inc:abc123"
    assert context.start_ts == candidate.start_ts
    assert context.end_ts == candidate.end_ts
    assert context.affected_services == ["api-gateway", "payment-service"]
    assert context.possible_originating_services == ["api-gateway"]
    assert context.confidence_score == 0.72
    assert context.anomaly_events == events
    assert len(context.service_dependencies) == 2
    assert "api-gateway" in context.runbook_evidence
    assert "payment-service" in context.runbook_evidence


# 2. Dependency relationships and edge types.


def test_service_dependencies_known_services() -> None:
    graph = _make_graph()
    rag = _indexed_rag()
    integrator = IncidentContextIntegrator(graph, rag)

    events = [_make_event("api-gateway", 0, logs=["latency spike"])]
    candidate = _make_candidate(
        affected_services=["api-gateway", "payment-service"],
        anomaly_events=events,
        possible_originating_services=["api-gateway"],
    )

    context = integrator.build_context(candidate)

    api_ctx = context.service_dependencies["api-gateway"]
    assert isinstance(api_ctx, ServiceDependencyContext)
    assert api_ctx.service == "api-gateway"
    assert set(api_ctx.downstream) == {
        "auth-service",
        "payment-service",
        "inventory-service",
        "notification-service",
    }
    assert api_ctx.upstream == []
    assert api_ctx.edge_types["auth-service"] == "DEPENDS_ON"
    assert api_ctx.edge_types["payment-service"] == "DEPENDS_ON"
    assert api_ctx.edge_types["inventory-service"] == "DEPENDS_ON"
    assert api_ctx.edge_types["notification-service"] == "DEPENDS_ON"

    payment_ctx = context.service_dependencies["payment-service"]
    assert set(payment_ctx.downstream) == {"inventory-service", "notification-service"}
    assert payment_ctx.upstream == ["api-gateway"]
    assert payment_ctx.edge_types["inventory-service"] == "CALLS"
    assert payment_ctx.edge_types["notification-service"] == "CALLS"


# 3. Runbook retrieval and source traceability.


def test_runbook_retrieval_source_traceability() -> None:
    graph = _make_graph()
    rag = _indexed_rag()
    integrator = IncidentContextIntegrator(graph, rag)

    events = [
        _make_event(
            "api-gateway",
            0,
            logs=["upstream service timeouts in logs", "rate limit responses 429"],
            event_id="evt-gw",
        )
    ]
    candidate = _make_candidate(
        affected_services=["api-gateway"],
        anomaly_events=events,
        possible_originating_services=["api-gateway"],
    )

    context = integrator.build_context(candidate)

    gw_evidence = context.runbook_evidence["api-gateway"]
    assert len(gw_evidence) == 1
    evidence = gw_evidence[0]
    assert isinstance(evidence, RunbookEvidence)
    assert evidence.service == "api-gateway"
    assert "upstream service timeouts" in evidence.query
    assert "rate limit responses 429" in evidence.query
    assert len(evidence.results) > 0

    for result in evidence.results:
        assert result.chunk.chunk_id
        assert result.chunk.runbook_id
        assert result.chunk.service == "api-gateway"
        assert result.chunk.source_file.endswith(".md")
        assert result.chunk.text
        assert result.score > 0.0
        assert result.chunk.section in {"symptoms", "causes", "remediation"}

    # Global chunk sorting by (-score, chunk_id).
    scores = [r.score for r in context.all_retrieved_chunks]
    assert scores == sorted(scores, reverse=True)
    chunk_ids = [r.chunk.chunk_id for r in context.all_retrieved_chunks]
    # Tie-break by chunk_id when scores equal.
    for i in range(len(scores) - 1):
        if scores[i] == scores[i + 1]:
            assert chunk_ids[i] < chunk_ids[i + 1]


# 4. Empty symptom text does not trigger service-name-only query.


def test_empty_symptom_text_no_service_name_query() -> None:
    graph = _make_graph()
    rag = _indexed_rag()
    integrator = IncidentContextIntegrator(graph, rag)

    # Service with anomaly event window but no logs and no metrics.
    events = [_make_event("notification-service", 0, event_id="evt-ns")]
    candidate = _make_candidate(
        affected_services=["notification-service"],
        anomaly_events=events,
        possible_originating_services=["notification-service"],
    )

    context = integrator.build_context(candidate)

    assert context.runbook_evidence["notification-service"] == []
    assert context.all_retrieved_chunks == []


# 5. RAG not indexed.


def test_rag_not_indexed_empty_evidence() -> None:
    graph = _make_graph()
    rag = RunbookRAG(top_k=5)  # not indexed
    integrator = IncidentContextIntegrator(graph, rag)

    events = [_make_event("api-gateway", 0, logs=["upstream timeout"])]
    candidate = _make_candidate(
        affected_services=["api-gateway"],
        anomaly_events=events,
        possible_originating_services=["api-gateway"],
    )

    context = integrator.build_context(candidate)

    assert len(context.runbook_evidence["api-gateway"]) == 1
    assert context.runbook_evidence["api-gateway"][0].results == []
    assert context.all_retrieved_chunks == []


# 6. Unknown graph service does not crash.


def test_unknown_graph_service_skipped() -> None:
    graph = _make_graph()
    rag = _indexed_rag()
    integrator = IncidentContextIntegrator(graph, rag)

    events = [_make_event("api-gateway", 0, logs=["upstream timeout"])]
    candidate = _make_candidate(
        affected_services=["api-gateway", "unknown-service"],
        anomaly_events=events,
        possible_originating_services=["api-gateway", "unknown-service"],
    )

    context = integrator.build_context(candidate)

    assert "unknown-service" not in context.service_dependencies
    assert "api-gateway" in context.service_dependencies
    assert "unknown-service" in context.runbook_evidence
    assert context.runbook_evidence["unknown-service"] == []


# 7. Empty candidate.


def test_empty_candidate() -> None:
    graph = _make_graph()
    rag = _indexed_rag()
    integrator = IncidentContextIntegrator(graph, rag)

    candidate = _make_candidate(
        affected_services=[],
        anomaly_events=[],
        possible_originating_services=[],
    )

    context = integrator.build_context(candidate)

    assert context.incident_id == "inc:test123"
    assert context.affected_services == []
    assert context.possible_originating_services == []
    assert context.confidence_score == 0.5
    assert context.anomaly_events == []
    assert context.service_dependencies == {}
    assert context.runbook_evidence == {}
    assert context.all_retrieved_chunks == []


# 8. Deterministic output across repeated calls.


def test_deterministic_output() -> None:
    graph = _make_graph()
    rag = _indexed_rag()
    integrator = IncidentContextIntegrator(graph, rag)

    events = [
        _make_event("api-gateway", 0, logs=["latency spike"], event_id="evt-a"),
        _make_event("payment-service", 3, logs=["payment declined"], event_id="evt-b"),
    ]
    candidate = _make_candidate(
        affected_services=["payment-service", "api-gateway"],
        anomaly_events=events,
        possible_originating_services=["payment-service", "api-gateway"],
    )

    ctx_a = integrator.build_context(candidate)
    ctx_b = integrator.build_context(candidate)

    assert ctx_a == ctx_b
    assert ctx_a.incident_id == ctx_b.incident_id
    assert ctx_a.all_retrieved_chunks == ctx_b.all_retrieved_chunks
    for svc in ctx_a.service_dependencies:
        assert ctx_a.service_dependencies[svc] == ctx_b.service_dependencies[svc]


# 9. Empty retrieval results.


def test_empty_retrieval_results() -> None:
    graph = _make_graph()
    rag = _EmptyRagStub()
    integrator = IncidentContextIntegrator(graph, rag)

    events = [
        _make_event("api-gateway", 0, logs=["upstream timeout"], event_id="evt-gib"),
    ]
    candidate = _make_candidate(
        affected_services=["api-gateway"],
        anomaly_events=events,
        possible_originating_services=["api-gateway"],
    )

    context = integrator.build_context(candidate)

    assert len(context.runbook_evidence["api-gateway"]) == 1
    assert context.runbook_evidence["api-gateway"][0].results == []
    assert context.all_retrieved_chunks == []


# 10. Ground-truth separation.


def test_no_ground_truth_access() -> None:
    # Constructor takes only graph and RAG - no ground-truth parameter.
    import inspect

    sig = inspect.signature(IncidentContextIntegrator.__init__)
    params = list(sig.parameters.keys())
    assert params == ["self", "dependency_graph", "runbook_rag"]

    # build_context takes only candidate - no ground-truth parameter.
    sig2 = inspect.signature(IncidentContextIntegrator.build_context)
    params2 = list(sig2.parameters.keys())
    assert params2 == ["self", "candidate"]

    # All context fields trace back to candidate/graph/RAG inputs.
    graph = _make_graph()
    rag = _indexed_rag()
    integrator = IncidentContextIntegrator(graph, rag)

    events = [_make_event("api-gateway", 0, logs=["upstream timeout"])]
    candidate = _make_candidate(
        incident_id="inc:gt-separation",
        affected_services=["api-gateway"],
        anomaly_events=events,
        possible_originating_services=["api-gateway"],
        confidence_score=0.68,
    )

    context = integrator.build_context(candidate)

    assert context.incident_id == candidate.incident_id
    assert context.start_ts == candidate.start_ts
    assert context.end_ts == candidate.end_ts
    assert context.affected_services == candidate.affected_services
    assert context.possible_originating_services == candidate.possible_originating_services
    assert context.confidence_score == candidate.confidence_score
    assert context.anomaly_events == candidate.anomaly_events
