"""Evaluation framework for IncidentMind Phase 5.

Provides metrics, dataset loading, candidate-to-incident matching, and an
evaluation runner for assessing detection, originating-service accuracy,
RAG retrieval quality, and onset delay on held-out ground truth incidents.

Ground truth is accessed ONLY by this package. Never exposed to feature
extraction, anomaly detection, correlation, RAG, or LangGraph.
"""

from incidentmind.evaluation.dataset import (
    GroundTruthIncident,
    filter_by_split,
    load_ground_truth,
)
from incidentmind.evaluation.matching import MatchedPair, MatchResult, match_candidates_to_incidents
from incidentmind.evaluation.metrics import (
    compute_detection_metrics,
    compute_onset_delay,
    compute_origin_accuracy,
    compute_rag_metrics,
)
from incidentmind.evaluation.runner import EvaluationRunner

__all__ = [
    "GroundTruthIncident",
    "filter_by_split",
    "load_ground_truth",
    "MatchResult",
    "MatchedPair",
    "match_candidates_to_incidents",
    "compute_detection_metrics",
    "compute_onset_delay",
    "compute_origin_accuracy",
    "compute_rag_metrics",
    "EvaluationRunner",
]
