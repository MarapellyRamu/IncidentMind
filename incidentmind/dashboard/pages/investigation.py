"""Investigation page for IncidentMind Phase 6 dashboard.

Allows the user to select an incident candidate and view its investigation details:
possible originating service, affected services, anomaly events, supporting evidence,
retrieved runbook chunks, and hypotheses with raw scores.

Clearly distinguishes evidence from hypotheses and never labels raw scores as
probabilities.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from incidentmind.dashboard.components.candidate_list import render_candidate_selector


def _format_timestamp(ts: Any) -> str:
    """Format a datetime for display."""
    return ts.isoformat() if hasattr(ts, "isoformat") else str(ts)


def render_investigation(pipeline: dict[str, Any]) -> None:
    """Render the Investigation page.

    Args:
        pipeline: Shared in-memory pipeline from st.session_state.
    """
    st.header("Investigation")

    candidates = pipeline["candidates"]
    contexts = pipeline["contexts"]
    workflow_results = pipeline["workflow_results"]

    if not candidates:
        st.info("No incident candidates available for investigation.")
        return

    selected_id = render_candidate_selector(candidates, key_prefix="investigation")
    if selected_id is None:
        return

    context = contexts.get(selected_id)
    result = workflow_results.get(selected_id, {})

    candidate = next((c for c in candidates if c.incident_id == selected_id), None)
    if candidate is None:
        st.error(f"Candidate {selected_id} not found.")
        return

    st.subheader(f"Candidate: {selected_id}")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Confidence Score", f"{candidate.confidence_score:.4f}")
    with col2:
        st.metric("Start", _format_timestamp(candidate.start_ts))
    with col3:
        st.metric("End", _format_timestamp(candidate.end_ts))

    st.subheader("Services")
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Affected services:**")
        st.write(
            ", ".join(candidate.affected_services)
            if candidate.affected_services
            else "—"
        )
    with col2:
        st.write("**Possible originating services:**")
        st.write(
            ", ".join(candidate.possible_originating_services)
            if candidate.possible_originating_services
            else "—"
        )

    st.subheader("Workflow Status")
    status = result.get("status", "unknown")
    error = result.get("error")
    if error:
        st.error(f"Workflow status: {status} — {error}")
    else:
        st.success(f"Workflow status: {status}")

    st.subheader("Anomaly Events (Evidence)")
    if context is not None and context.anomaly_events:
        rows = [
            {
                "event_id": ev.event_id,
                "service": ev.service,
                "start_ts": _format_timestamp(ev.start_ts),
                "end_ts": _format_timestamp(ev.end_ts),
                "anomaly_score": f"{ev.anomaly_score:.4f}",
            }
            for ev in context.anomaly_events
        ]
        st.dataframe(rows, use_container_width=True)
    else:
        st.info("No anomaly events available.")

    st.subheader("Retrieved Runbook Chunks (Evidence)")
    if context is not None and context.all_retrieved_chunks:
        rows = []
        for r in context.all_retrieved_chunks:
            text = r.chunk.text
            preview = text[:120] + ("..." if len(text) > 120 else "")
            rows.append(
                {
                    "runbook_id": r.chunk.runbook_id,
                    "chunk_id": r.chunk.chunk_id,
                    "service": r.chunk.service,
                    "section": r.chunk.section,
                    "score": f"{r.score:.4f}",
                    "source_file": r.chunk.source_file,
                    "text_preview": preview,
                }
            )
        st.dataframe(rows, use_container_width=True)
    elif context is not None:
        st.info("No runbook chunks retrieved for this candidate.")
    else:
        st.info(
            "Context not available (workflow may have failed during context building)."
        )

    st.subheader("Hypotheses (Raw Scores)")
    st.caption(
        "Scores are raw evidence aggregation values, not probabilities. "
        "They do not represent likelihood of root cause."
    )
    hypotheses = result.get("hypotheses", [])
    if hypotheses:
        for i, hyp in enumerate(hypotheses):
            with st.expander(
                f"Hypothesis {i + 1}: {hyp.get('service', 'unknown')}"
            ):
                st.write("**Statement:**")
                st.write(hyp.get("statement", "—"))
                st.write("**Supporting evidence:**")
                supporting = hyp.get("supporting_evidence", [])
                st.write(
                    ", ".join(supporting) if supporting else "—"
                )
                st.write("**Contradicting evidence:**")
                contradicting = hyp.get("contradicting_evidence", [])
                st.write(
                    ", ".join(contradicting) if contradicting else "—"
                )
                st.write("**Limitations:**")
                limitations = hyp.get("limitations", [])
                for lim in limitations:
                    st.write(f"- {lim}")
    elif context is not None:
        st.info(
            "No hypotheses formed (workflow may have failed during "
            "hypothesis generation)."
        )
    else:
        st.info("Context not available.")

    st.divider()
    st.subheader("Evidence vs Hypotheses")
    st.write(
        "**Evidence** (above): anomaly events and retrieved runbook chunks — "
        "observed data collected during investigation."
    )
    st.write(
        "**Hypotheses** (above): candidate explanations generated from evidence — "
        "not confirmed root causes. Raw scores are evidence aggregation values, "
        "not probabilities."
    )
