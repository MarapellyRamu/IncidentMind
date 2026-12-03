"""Service dependency graph visualization using Streamlit native components."""

from __future__ import annotations

from typing import Any

import streamlit as st


def render_service_graph(dep_graph: Any) -> None:
    """Render the service dependency graph using native Streamlit components.

    Args:
        dep_graph: ServiceDependencyGraph from the shared pipeline.
    """
    st.subheader("Service Dependency Graph")

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Services", dep_graph.n_services)
        st.metric("Dependencies", dep_graph.n_dependencies)
    with col2:
        st.caption("Direction: source -> target (dependency)")

    st.write("**Services:**")
    st.write(", ".join(dep_graph.services))

    st.write("**Dependencies:**")
    if dep_graph.dependencies:
        rows = [
            {
                "source": src,
                "target": tgt,
                "type": etype,
            }
            for src, tgt, etype in dep_graph.dependencies
        ]
        st.table(rows)
    else:
        st.info("No dependencies defined.")

    st.write("**Service neighborhoods:**")
    for service in dep_graph.services:
        with st.expander(service):
            downstream = dep_graph.get_downstream(service)
            upstream = dep_graph.get_upstream(service)
            c1, c2 = st.columns(2)
            with c1:
                st.write("Downstream (depends on):")
                st.write(", ".join(downstream) if downstream else "—")
            with c2:
                st.write("Upstream (dependents):")
                st.write(", ".join(upstream) if upstream else "—")
