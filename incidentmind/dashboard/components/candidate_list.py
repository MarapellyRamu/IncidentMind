"""Reusable candidate table and selector widget for the dashboard."""

from __future__ import annotations

from typing import Any

import streamlit as st


def render_candidate_selector(
    candidates: list[Any],
    key_prefix: str = "candidate",
) -> str | None:
    """Render a selectbox of incident candidates and return the selected candidate_id.

    Args:
        candidates: List of IncidentCandidate objects from the shared pipeline.
        key_prefix: Prefix for Streamlit widget keys to avoid collisions.

    Returns:
        The selected candidate's incident_id, or None if no candidates exist.
    """
    if not candidates:
        st.info("No incident candidates available.")
        return None

    options = [c.incident_id for c in candidates]
    labels = [
        f"{c.incident_id} — {', '.join(c.affected_services)} "
        f"(confidence: {c.confidence_score:.2f})"
        for c in candidates
    ]

    selected_label = st.selectbox(
        "Select incident candidate",
        options=labels,
        key=f"{key_prefix}_selector",
    )

    if selected_label is None:
        return None

    selected_idx = labels.index(selected_label)
    return str(options[selected_idx])


def render_candidate_table(candidates: list[Any], key_prefix: str = "candidate") -> None:
    """Render a table of incident candidates.

    Args:
        candidates: List of IncidentCandidate objects from the shared pipeline.
        key_prefix: Prefix for Streamlit widget keys.
    """
    if not candidates:
        st.info("No incident candidates available.")
        return

    rows = [
        {
            "incident_id": c.incident_id,
            "start_ts": c.start_ts.isoformat(),
            "end_ts": c.end_ts.isoformat(),
            "affected_services": ", ".join(c.affected_services),
            "originating_services": ", ".join(c.possible_originating_services),
            "anomaly_events": len(c.anomaly_events),
            "confidence_score": f"{c.confidence_score:.4f}",
        }
        for c in candidates
    ]
    st.dataframe(rows, use_container_width=True, key=f"{key_prefix}_table")
