"""Overview page for IncidentMind Phase 6 dashboard.

Shows system status, service dependencies, anomaly summaries, and recent candidates.
Reuses shared pipeline objects without rerunning detection or correlation.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from incidentmind.dashboard.components.candidate_list import render_candidate_table
from incidentmind.dashboard.components.service_graph import render_service_graph


def render_overview(pipeline: dict[str, Any]) -> None:
    """Render the Overview page.

    Args:
        pipeline: Shared in-memory pipeline from st.session_state.
    """
    st.header("Overview")

    dep_graph = pipeline["dep_graph"]
    candidates = pipeline["candidates"]

    st.subheader("System Status")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Services", dep_graph.n_services)
    with col2:
        st.metric("Dependencies", dep_graph.n_dependencies)
    with col3:
        st.metric("Candidates", len(candidates))
    with col4:
        eval_metrics = pipeline["eval_metrics"]
        st.metric("Workflow Failures", eval_metrics.get("workflow_failures", 0))

    render_service_graph(dep_graph)

    st.subheader("Anomaly Summary")
    total_events = sum(len(c.anomaly_events) for c in candidates)
    services_with_anomalies = len(
        {s for c in candidates for s in c.affected_services}
    )
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Total Anomaly Events", total_events)
    with col2:
        st.metric("Services Affected", services_with_anomalies)

    st.subheader("Recent Incident Candidates")
    render_candidate_table(candidates, key_prefix="overview")
