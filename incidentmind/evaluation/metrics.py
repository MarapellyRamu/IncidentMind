"""Evaluation metrics for Phase 5.

All functions take MatchResult and/or explicit counts. Ground truth labels
are never passed to pipeline components.
"""

from __future__ import annotations

from typing import Any

from incidentmind.evaluation.dataset import GroundTruthIncident
from incidentmind.evaluation.matching import MatchResult


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def _validate_nonnegative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


def compute_detection_metrics(
    match_result: MatchResult,
    n_candidates: int,
    n_ground_truth: int,
) -> dict[str, float | int]:
    """Detection precision, recall, F1.

    TP = number of matched pairs.
    FP = n_candidates - TP.
    FN = n_ground_truth - TP.

    Denominators are explicit: n_candidates for precision, n_ground_truth
    for recall. n_candidates includes all correlator output regardless of
    workflow success.
    """
    n_candidates = _validate_nonnegative_int(n_candidates, "n_candidates")
    n_ground_truth = _validate_nonnegative_int(n_ground_truth, "n_ground_truth")

    tp = len(match_result.pairs)
    if tp > n_candidates:
        raise ValueError(
            f"matched pairs ({tp}) cannot exceed n_candidates ({n_candidates})"
        )
    if tp > n_ground_truth:
        raise ValueError(
            f"matched pairs ({tp}) cannot exceed n_ground_truth ({n_ground_truth})"
        )

    fp = n_candidates - tp
    fn = n_ground_truth - tp

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
    }


def compute_origin_accuracy(match_result: MatchResult) -> dict[str, float | int]:
    """Fraction of detected incidents where root_cause_service is in
    possible_originating_services.

    MatchedPair carries both possible_originating_services (from candidate)
    and root_cause_service (from ground truth), so this function is
    self-contained and needs no external lookup.

    Denominator = number of matched pairs.
    """
    correct = 0
    total = len(match_result.pairs)
    for pair in match_result.pairs:
        origins = set(pair.possible_originating_services)
        if pair.root_cause_service in origins:
            correct += 1
    accuracy = correct / total if total > 0 else 0.0
    return {
        "origin_accuracy": round(accuracy, 4),
        "correct_origins": correct,
        "total_detected": total,
    }


def compute_rag_metrics(
    matched_retrievals: dict[str, list[str]],
    matched_incidents: list[GroundTruthIncident],
    k: int = 5,
) -> dict[str, float | int]:
    """Runbook retrieval quality as service-based proxy metrics.

    matched_retrievals: ground_truth_incident_id → list of
    result.chunk.service values (from RAG results associated with that
    incident's matched candidate), in globally-sorted order from
    context.all_retrieved_chunks.

    matched_incidents: ground-truth incidents that were matched to
    candidates AND had successful workflow execution with context.

    Recall@K = incidents where root_cause_service appears in top-K
               retrieved chunk services / len(matched_incidents).
    MRR = mean(1 / rank_of_first_root_service_chunk) / len(matched_incidents).

    Denominator = number of matched incidents with retrieval data.
    Undetected incidents and workflow-failed incidents are excluded.
    These are service-label proxies (chunk.service == root_cause_service),
    not semantic relevance judgments — no human-annotated relevance labels
    exist.
    """
    k = _validate_positive_int(k, "k")

    recall_hits = 0
    rr_sum = 0.0
    n = len(matched_incidents)
    for inc in matched_incidents:
        root_svc = inc.get("root_cause_service", "")
        retrieved = matched_retrievals.get(inc["incident_id"], [])
        top_k = retrieved[:k]
        if root_svc in top_k:
            recall_hits += 1
            rank = top_k.index(root_svc) + 1
            rr_sum += 1.0 / rank
    return {
        f"rag_recall@{k}": round(recall_hits / n, 4) if n > 0 else 0.0,
        "rag_mrr": round(rr_sum / n, 4) if n > 0 else 0.0,
        "n_matched_pairs": n,
    }


def compute_onset_delay(match_result: MatchResult) -> dict[str, float | int]:
    """Onset delay in minutes for matched pairs where
    candidate.start_ts >= incident.timestamp.

    Called 'onset delay' (not 'detection delay') because candidate.start_ts
    is the anomaly-window start from the correlator, not a confirmed
    human/system detection timestamp.

    Denominator = matched pairs with valid positive delay.
    """
    delays: list[float] = []
    for pair in match_result.pairs:
        if pair.candidate_start >= pair.incident_start:
            delay = (pair.candidate_start - pair.incident_start).total_seconds() / 60.0
            delays.append(delay)
    if not delays:
        return {
            "mean_onset_delay_min": 0.0,
            "median_onset_delay_min": 0.0,
            "n_onset_delays": 0,
        }
    delays.sort()
    n = len(delays)
    mean = sum(delays) / n
    median = delays[n // 2] if n % 2 == 1 else (delays[n // 2 - 1] + delays[n // 2]) / 2
    return {
        "mean_onset_delay_min": round(mean, 2),
        "median_onset_delay_min": round(median, 2),
        "n_onset_delays": n,
    }
