"""Package import test for Phase 5 evaluation."""

from incidentmind.evaluation import (
    EvaluationRunner,
    GroundTruthIncident,
    MatchedPair,
    MatchResult,
    compute_detection_metrics,
    compute_onset_delay,
    compute_origin_accuracy,
    compute_rag_metrics,
    filter_by_split,
    load_ground_truth,
    match_candidates_to_incidents,
)


def test_evaluation_package_exports():
    assert EvaluationRunner is not None
    assert GroundTruthIncident is not None
    assert MatchResult is not None
    assert MatchedPair is not None
    assert compute_detection_metrics is not None
    assert compute_onset_delay is not None
    assert compute_origin_accuracy is not None
    assert compute_rag_metrics is not None
    assert filter_by_split is not None
    assert load_ground_truth is not None
    assert match_candidates_to_incidents is not None
