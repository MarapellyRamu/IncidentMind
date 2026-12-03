"""Evaluation page for IncidentMind Phase 6 dashboard.

Displays Phase 5 test-set evaluation metrics from the shared pipeline.
Ground-truth data is accessed only through EvaluationRunner; this page never
reads incidents.jsonl directly.
"""

from __future__ import annotations

from typing import Any

import streamlit as st


def render_evaluation(pipeline: dict[str, Any]) -> None:
    """Render the Evaluation page.

    Args:
        pipeline: Shared in-memory pipeline from st.session_state.
    """
    st.header("Evaluation")

    eval_metrics = pipeline["eval_metrics"]

    st.subheader("Evaluation Summary")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Candidates", eval_metrics.get("n_candidates", 0))
    with col2:
        st.metric("Ground Truth", eval_metrics.get("n_ground_truth", 0))
    with col3:
        st.metric("Matched Pairs", eval_metrics.get("n_matched_pairs", 0))
    with col4:
        st.metric("Workflow Failures", eval_metrics.get("workflow_failures", 0))

    st.subheader("Detection Metrics")
    detection = eval_metrics.get("detection", {})
    if detection:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Precision", f"{detection.get('precision', 0.0):.4f}")
        with col2:
            st.metric("Recall", f"{detection.get('recall', 0.0):.4f}")
        with col3:
            st.metric("F1", f"{detection.get('f1', 0.0):.4f}")

        rows = [
            {"metric": "True Positives", "value": detection.get("true_positives", 0)},
            {
                "metric": "False Positives",
                "value": detection.get("false_positives", 0),
            },
            {
                "metric": "False Negatives",
                "value": detection.get("false_negatives", 0),
            },
        ]
        st.table(rows)
    else:
        st.info("No detection metrics available.")

    st.subheader("Root-Cause Service Accuracy")
    origin = eval_metrics.get("origin_accuracy", {})
    if origin:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric(
                "Origin Accuracy", f"{origin.get('origin_accuracy', 0.0):.4f}"
            )
        with col2:
            st.metric("Correct Origins", origin.get("correct_origins", 0))
        with col3:
            st.metric("Total Detected", origin.get("total_detected", 0))
    else:
        st.info("No origin accuracy metrics available.")

    st.subheader("Runbook Retrieval (RAG) Metrics")
    rag = eval_metrics.get("rag", {})
    if rag:
        recall_key = next((k for k in rag if k.startswith("rag_recall@")), None)
        col1, col2, col3 = st.columns(3)
        with col1:
            label = (
                recall_key.replace("rag_", "").replace("@", " @ ")
                if recall_key
                else "Recall@K"
            )
            st.metric(
                label,
                f"{rag.get(recall_key, 0.0):.4f}" if recall_key else "—",
            )
        with col2:
            st.metric("MRR", f"{rag.get('rag_mrr', 0.0):.4f}")
        with col3:
            st.metric("Matched Pairs", rag.get("n_matched_pairs", 0))
    else:
        st.info("No RAG metrics available.")

    st.subheader("Detection Delay (Onset Delay)")
    delay = eval_metrics.get("onset_delay", {})
    if delay:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric(
                "Mean Delay (min)",
                f"{delay.get('mean_onset_delay_min', 0.0):.2f}",
            )
        with col2:
            st.metric(
                "Median Delay (min)",
                f"{delay.get('median_onset_delay_min', 0.0):.2f}",
            )
        with col3:
            st.metric("Valid Delays", delay.get("n_onset_delays", 0))
    else:
        st.info("No onset delay metrics available.")

    st.subheader("Workflow Failure Details")
    failure_details = eval_metrics.get("workflow_failure_details", [])
    if failure_details:
        st.table(failure_details)
    else:
        st.info("No workflow failures recorded.")

    st.divider()
    st.subheader("Dataset Limitations")
    st.write(
        "The evaluation dataset is synthetic and small: 40 generated incidents "
        "(20 train, 10 validation, 10 test) with seed 42. Metrics are computed on "
        "the 10-incident held-out test set only. RAG Recall@K and MRR use "
        "service-label proxies (chunk.service == root_cause_service), not "
        "human-annotated relevance judgments. Results should be interpreted as "
        "indicative of pipeline behavior on synthetic data, not production "
        "performance."
    )
