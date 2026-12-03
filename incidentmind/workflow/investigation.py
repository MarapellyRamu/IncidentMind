"""LangGraph investigation workflow for IncidentMind Phase 4.

Wires together incident correlation output, dependency graph context, and
runbook RAG evidence into a deterministic investigation workflow. No LLM, no
ground-truth access, and no root-cause proof.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypedDict, cast

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from incidentmind.context.incident_context import (
    IncidentContextIntegrator,
    IncidentInvestigationContext,
)
from incidentmind.correlation.incident_correlator import IncidentCandidate


class Hypothesis(TypedDict, total=False):
    service: str
    statement: str
    supporting_evidence: list[str]
    contradicting_evidence: list[str]
    limitations: list[str]


class InvestigationState(TypedDict, total=False):
    candidate: IncidentCandidate
    original_confidence_score: float
    context: IncidentInvestigationContext | None
    hypotheses: list[Hypothesis]
    assessment: dict[str, Any] | None
    verdict: dict[str, Any] | None
    status: str
    error: str | None


def ingest_candidate(state: InvestigationState) -> dict[str, Any]:
    try:
        candidate = state.get("candidate")
        if candidate is None:
            return {"error": "missing candidate in state", "status": "failed"}
        return {
            "original_confidence_score": candidate.confidence_score,
            "status": "ingested",
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001
        return {"error": f"ingest_candidate failed: {exc}", "status": "failed"}


def _make_build_context_node(
    integrator: IncidentContextIntegrator,
) -> Callable[[InvestigationState], dict[str, Any]]:
    def build_context(state: InvestigationState) -> dict[str, Any]:
        try:
            candidate = state.get("candidate")
            if candidate is None:
                return {"error": "missing candidate in state", "status": "failed"}
            context = integrator.build_context(candidate)
            return {"context": context, "status": "context_built", "error": None}
        except Exception as exc:  # noqa: BLE001
            return {"error": f"build_context failed: {exc}", "status": "failed"}

    return build_context


def form_hypotheses(state: InvestigationState) -> dict[str, Any]:
    try:
        context = state.get("context")
        if context is None:
            return {"error": "missing context in state", "status": "failed"}

        event_ids_by_service: dict[str, list[str]] = {}
        for event in context.anomaly_events:
            event_ids_by_service.setdefault(event.service, []).append(
                event.event_id
            )

        chunk_ids_by_service: dict[str, list[str]] = {}
        for evidence_list in (context.runbook_evidence or {}).values():
            for evidence in evidence_list:
                for result in evidence.results:
                    chunk_ids_by_service.setdefault(result.chunk.service, []).append(
                        result.chunk.chunk_id
                    )

        origin_services = set(context.possible_originating_services)
        affected_services = set(context.affected_services)
        services = sorted(origin_services | affected_services)

        hypotheses: list[Hypothesis] = []
        for service in services:
            supporting = sorted(
                set(
                    event_ids_by_service.get(service, [])
                    + chunk_ids_by_service.get(service, [])
                )
            )
            if service in origin_services:
                statement = (
                    f"Possible originating service: {service} — "
                    "possible origin, not confirmed root cause"
                )
            else:
                statement = (
                    f"Affected service: {service} — "
                    "affected investigation lead, not presumed origin"
                )
            hypotheses.append(
                {
                    "service": service,
                    "statement": statement,
                    "supporting_evidence": supporting,
                    "contradicting_evidence": [],
                    "limitations": [
                        "Confidence is derived from anomaly scoring and dependency topology only",
                        "No ground truth or root-cause proof is available",
                        "Runbook matches are not ground truth and do not confirm causality",
                    ],
                }
            )

        return {
            "hypotheses": hypotheses,
            "status": "hypotheses_formed",
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001
        return {"error": f"form_hypotheses failed: {exc}", "status": "failed"}


def assess_evidence(state: InvestigationState) -> dict[str, Any]:
    try:
        context = state.get("context")
        if context is None:
            return {"error": "missing context in state", "status": "failed"}

        expected_services = sorted(
            set(context.affected_services) | set(context.possible_originating_services)
        )
        covered_services: set[str] = set()
        for evidence_list in (context.runbook_evidence or {}).values():
            for evidence in evidence_list:
                for result in evidence.results:
                    covered_services.add(result.chunk.service)

        missing_evidence: list[str] = [
            service for service in expected_services
            if service not in covered_services
        ]

        original_confidence = state.get(
            "original_confidence_score", context.confidence_score
        )
        assessment: dict[str, Any] = {
            "original_confidence_score": original_confidence,
            "confidence_score": original_confidence,
            "missing_runbook_evidence": missing_evidence,
        }
        return {"assessment": assessment, "status": "evidence_assessed", "error": None}
    except Exception as exc:  # noqa: BLE001
        return {"error": f"assess_evidence failed: {exc}", "status": "failed"}


def finalize(state: InvestigationState) -> dict[str, Any]:
    try:
        assessment = state.get("assessment") or {}
        verdict: dict[str, Any] = {
            "status": "completed",
            "confidence_score": assessment.get("original_confidence_score"),
            "missing_runbook_evidence": assessment.get("missing_runbook_evidence", []),
        }
        return {"verdict": verdict, "status": "finalized", "error": None}
    except Exception as exc:  # noqa: BLE001
        return {"error": f"finalize failed: {exc}", "status": "failed"}


def _route_ingest(state: InvestigationState) -> str:
    if state.get("error"):
        return END
    return "build_context"


def _route_build(state: InvestigationState) -> str:
    if state.get("error"):
        return END
    return "form_hypotheses"


def _route_form(state: InvestigationState) -> str:
    if state.get("error"):
        return END
    return "assess_evidence"


def _route_assess(state: InvestigationState) -> str:
    if state.get("error"):
        return END
    return "finalize"


def build_workflow(integrator: IncidentContextIntegrator) -> CompiledStateGraph[InvestigationState]:
    builder: StateGraph[InvestigationState] = cast(
        StateGraph[InvestigationState], StateGraph(InvestigationState)
    )
    builder.add_node("ingest_candidate", ingest_candidate)
    builder.add_node("build_context", _make_build_context_node(integrator))  # type: ignore[arg-type]
    builder.add_node("form_hypotheses", form_hypotheses)
    builder.add_node("assess_evidence", assess_evidence)
    builder.add_node("finalize", finalize)
    builder.add_edge(START, "ingest_candidate")
    builder.add_conditional_edges(
        "ingest_candidate",
        _route_ingest,
        {"build_context": "build_context", END: END},
    )
    builder.add_conditional_edges(
        "build_context",
        _route_build,
        {"form_hypotheses": "form_hypotheses", END: END},
    )
    builder.add_conditional_edges(
        "form_hypotheses",
        _route_form,
        {"assess_evidence": "assess_evidence", END: END},
    )
    builder.add_conditional_edges(
        "assess_evidence",
        _route_assess,
        {"finalize": "finalize", END: END},
    )
    builder.add_edge("finalize", END)
    return builder.compile()
