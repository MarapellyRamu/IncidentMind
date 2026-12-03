"""Evaluation runner for Phase 5.

Orchestrates the Phase 2-4 pipeline on test windows and scores results
against ground truth. Ground truth is accessed only for scoring — never
passed to pipeline components.

EvaluationRunner constructs its own IncidentContextIntegrator and
LangGraph workflow internally; it does not receive a pre-built workflow.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from incidentmind.context.incident_context import IncidentContextIntegrator
from incidentmind.correlation.incident_correlator import IncidentCorrelator
from incidentmind.evaluation.dataset import filter_by_split, load_ground_truth
from incidentmind.evaluation.matching import match_candidates_to_incidents
from incidentmind.evaluation.metrics import (
    compute_detection_metrics,
    compute_onset_delay,
    compute_origin_accuracy,
    compute_rag_metrics,
)
from incidentmind.features.windowing import Window
from incidentmind.graph.service_dependency_graph import ServiceDependencyGraph
from incidentmind.rag.runbook_rag import RunbookRAG
from incidentmind.workflow.investigation import build_workflow


class EvaluationRunner:
    """Runs end-to-end evaluation on held-out test incidents."""

    def __init__(
        self,
        correlator: IncidentCorrelator,
        dependency_graph: ServiceDependencyGraph,
        runbook_rag: RunbookRAG,
        ground_truth_path: Path | None = None,
    ) -> None:
        if not getattr(correlator, "_fitted", False):
            raise ValueError("IncidentCorrelator must be fitted before evaluation")
        self.correlator = correlator
        self.dependency_graph = dependency_graph
        self.runbook_rag = runbook_rag
        self.integrator = IncidentContextIntegrator(dependency_graph, runbook_rag)
        self.workflow = build_workflow(self.integrator)
        self.ground_truth_path = ground_truth_path

    def run(
        self,
        test_windows: list[Window],
        history_windows: list[Window],
        split: str = "test",
    ) -> dict[str, Any]:
        """Run correlate → build_context → workflow → match → score.

        history_windows (train + val) are supplied to correlator.correlate()
        as historical context to avoid future leakage. test_windows are the
        detection targets.

        Order of operations:
          1. Correlate test windows → candidates (no ground truth)
          2. Run workflow per candidate; track failures separately
          3. Load ground truth ONLY immediately before matching/scoring
          4. Match candidates to ground truth (one-to-one) — includes ALL
             candidates, even those whose workflow failed
          5. Score detection (all candidates), origin (matched pairs), RAG
             (workflow-success candidates only), onset delay (matched pairs)

        Detection metrics use ALL candidates regardless of workflow success.
        Workflow failures are counted separately and do not remove candidates
        from detection matching.

        Returns a dict with detection, origin_accuracy, rag, onset_delay,
        n_candidates, n_ground_truth, workflow_failures,
        workflow_failure_details, n_matched_pairs.
        """
        # Step 1: correlate test windows → candidates (no ground truth used)
        candidates = self.correlator.correlate(
            test_windows, history_windows=history_windows
        )

        # Step 2: run workflow per candidate; track failures separately
        workflow_failures = 0
        workflow_failure_details: list[dict[str, str]] = []
        retrievals_by_candidate_id: dict[str, list[str]] = {}

        for candidate in candidates:
            state: dict[str, Any] = {"candidate": candidate}
            result = self.workflow.invoke(state)  # type: ignore[call-overload]

            if result.get("status") == "failed":
                workflow_failures += 1
                workflow_failure_details.append({
                    "candidate_id": candidate.incident_id,
                    "error": result.get("error", "unknown"),
                })
                continue

            context = result.get("context")
            if context is None:
                workflow_failures += 1
                workflow_failure_details.append({
                    "candidate_id": candidate.incident_id,
                    "error": "missing context in workflow result",
                })
                continue

            # Use context.all_retrieved_chunks (globally sorted by (-score, chunk_id))
            chunk_services: list[str] = []
            for retrieval_result in context.all_retrieved_chunks:
                chunk_services.append(retrieval_result.chunk.service)
            retrievals_by_candidate_id[candidate.incident_id] = chunk_services

        # Step 3: load ground truth ONLY immediately before matching/scoring
        ground_truth_all = load_ground_truth(self.ground_truth_path)
        test_gt = filter_by_split(ground_truth_all, split)

        # Step 4: deterministic one-to-one matching — includes ALL candidates,
        # even those whose workflow failed
        match_result = match_candidates_to_incidents(candidates, test_gt)

        # Step 5: associate retrievals with matched ground-truth incident IDs.
        # Only include retrievals for candidates whose workflow succeeded.
        matched_retrievals: dict[str, list[str]] = {}
        matched_incidents_with_retrieval: list[Any] = []
        gt_lookup = {inc["incident_id"]: inc for inc in test_gt}

        for pair in match_result.pairs:
            gt_incident = gt_lookup.get(pair.ground_truth_incident_id)
            if gt_incident is None:
                continue
            if pair.candidate_id in retrievals_by_candidate_id:
                matched_retrievals[pair.ground_truth_incident_id] = (
                    retrievals_by_candidate_id[pair.candidate_id]
                )
                matched_incidents_with_retrieval.append(gt_incident)

        # Step 6: score against ground truth
        detection = compute_detection_metrics(
            match_result, len(candidates), len(test_gt)
        )
        origin = compute_origin_accuracy(match_result)
        rag = compute_rag_metrics(matched_retrievals, matched_incidents_with_retrieval)
        delay = compute_onset_delay(match_result)

        return {
            "detection": detection,
            "origin_accuracy": origin,
            "rag": rag,
            "onset_delay": delay,
            "n_candidates": len(candidates),
            "n_ground_truth": len(test_gt),
            "workflow_failures": workflow_failures,
            "workflow_failure_details": workflow_failure_details,
            "n_matched_pairs": len(match_result.pairs),
        }
