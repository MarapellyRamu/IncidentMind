"""Incident context integration for IncidentMind Phase 3 Batch 4.

Combines IncidentCandidate output, service dependency graph information, and
retrieved runbook evidence into a structured IncidentInvestigationContext.
Does not access ground truth, labels, or root-cause annotations.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from incidentmind.correlation.incident_correlator import (
    AnomalyEvent,
    IncidentCandidate,
)
from incidentmind.graph.service_dependency_graph import ServiceDependencyGraph
from incidentmind.rag.runbook_rag import RetrievalResult, RunbookRAG


@dataclass(frozen=True)
class ServiceDependencyContext:
    """Dependency neighborhood for a single service."""

    service: str
    downstream: list[str]
    upstream: list[str]
    edge_types: dict[str, str]


@dataclass(frozen=True)
class RunbookEvidence:
    """Runbook retrieval results for one service."""

    service: str
    query: str
    results: list[RetrievalResult]


@dataclass(frozen=True)
class IncidentInvestigationContext:
    """Structured investigation context for one incident candidate."""

    incident_id: str
    start_ts: datetime
    end_ts: datetime
    affected_services: list[str]
    possible_originating_services: list[str]
    confidence_score: float
    anomaly_events: list[AnomalyEvent]
    service_dependencies: dict[str, ServiceDependencyContext]
    runbook_evidence: dict[str, list[RunbookEvidence]]
    all_retrieved_chunks: list[RetrievalResult]


class IncidentContextIntegrator:
    """Combines incident candidates, dependency graph, and runbook evidence.

    Builds a deterministic IncidentInvestigationContext from an IncidentCandidate
    without accessing ground truth, labels, or root-cause annotations.
    """

    def __init__(
        self,
        dependency_graph: ServiceDependencyGraph,
        runbook_rag: RunbookRAG,
    ) -> None:
        self.dependency_graph = dependency_graph
        self.runbook_rag = runbook_rag

    def build_context(
        self, candidate: IncidentCandidate
    ) -> IncidentInvestigationContext:
        """Build structured context from an incident candidate.

        Service scope is the deterministic union of possible_originating_services
        and affected_services. Dependency context is built only for known graph
        services. Runbook queries are constructed from actual log messages and
        metric names found in the candidate's anomaly event windows; services
        with no symptom text receive empty runbook evidence.
        """
        services = sorted(
            set(candidate.possible_originating_services)
            | set(candidate.affected_services)
        )

        service_dependencies: dict[str, ServiceDependencyContext] = {}
        for service in services:
            if not self.dependency_graph.has_service(service):
                continue
            downstream = self.dependency_graph.get_downstream(service)
            upstream = self.dependency_graph.get_upstream(service)
            edge_types: dict[str, str] = {}
            for target in downstream:
                edge_type = self.dependency_graph.get_edge_type(service, target)
                if edge_type is not None:
                    edge_types[target] = edge_type
            service_dependencies[service] = ServiceDependencyContext(
                service=service,
                downstream=downstream,
                upstream=upstream,
                edge_types=edge_types,
            )

        runbook_evidence: dict[str, list[RunbookEvidence]] = {}
        all_retrieved: list[RetrievalResult] = []
        for service in services:
            query = self._build_runbook_query(candidate, service)
            if not query:
                runbook_evidence[service] = []
                continue
            results = self.runbook_rag.query(query)
            runbook_evidence[service] = [
                RunbookEvidence(service=service, query=query, results=results)
            ]
            all_retrieved.extend(results)

        all_retrieved.sort(key=lambda r: (-r.score, r.chunk.chunk_id))

        return IncidentInvestigationContext(
            incident_id=candidate.incident_id,
            start_ts=candidate.start_ts,
            end_ts=candidate.end_ts,
            affected_services=list(candidate.affected_services),
            possible_originating_services=list(
                candidate.possible_originating_services
            ),
            confidence_score=candidate.confidence_score,
            anomaly_events=list(candidate.anomaly_events),
            service_dependencies=service_dependencies,
            runbook_evidence=runbook_evidence,
            all_retrieved_chunks=all_retrieved,
        )

    def _build_runbook_query(
        self, candidate: IncidentCandidate, service: str
    ) -> str:
        """Construct a runbook query from a service's symptom evidence.

        Uses actual log messages and metric names from the candidate's anomaly
        event windows for the given service. Returns an empty string when no
        useful symptom text exists, so callers skip the RAG query rather than
        searching on the service name alone.
        """
        log_messages: list[str] = []
        metric_names: list[str] = []
        seen_metrics: set[str] = set()
        for event in candidate.anomaly_events:
            if event.service != service:
                continue
            window = event.window
            for log in window.logs:
                if log.strip():
                    log_messages.append(log)
            for record in window.metrics:
                metric_name = record.get("metric")
                if (
                    isinstance(metric_name, str)
                    and metric_name.strip()
                    and metric_name not in seen_metrics
                ):
                    seen_metrics.add(metric_name)
                    metric_names.append(metric_name)

        if not log_messages and not metric_names:
            return ""

        parts: list[str] = [f"service: {service}"]
        if log_messages:
            parts.append(f"logs: {' '.join(log_messages)}")
        if metric_names:
            parts.append(f"metrics: {', '.join(metric_names)}")
        return " | ".join(parts)
