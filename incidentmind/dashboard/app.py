"""Streamlit dashboard entry point for IncidentMind Phase 6.

Initializes the shared in-memory pipeline once (cached in st.session_state)
and routes between three pages: Overview, Investigation, Evaluation.

Ground-truth access is confined to EvaluationRunner; the dashboard never
reads incidents.jsonl directly.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import streamlit as st

from incidentmind.config import settings
from incidentmind.context.incident_context import IncidentContextIntegrator
from incidentmind.correlation.incident_correlator import IncidentCorrelator
from incidentmind.dashboard.pages.evaluation import render_evaluation
from incidentmind.dashboard.pages.investigation import render_investigation
from incidentmind.dashboard.pages.overview import render_overview
from incidentmind.data.service_topology import ServiceTopology
from incidentmind.evaluation.runner import EvaluationRunner
from incidentmind.features.integration import FeatureIntegrator
from incidentmind.features.windowing import (
    chronological_split,
    make_5min_windows,
)
from incidentmind.graph.service_dependency_graph import ServiceDependencyGraph
from incidentmind.models.isolation_forest import IsolationForestDetector
from incidentmind.rag.runbook_rag import RunbookRAG
from incidentmind.workflow.investigation import build_workflow

PAGES = {
    "Overview": render_overview,
    "Investigation": render_investigation,
    "Evaluation": render_evaluation,
}


def _require_file(path: Path, label: str) -> None:
    """Validate that a required data file or directory exists."""
    if not path.exists():
        raise FileNotFoundError(f"Required {label} not found: {path}")


def _load_raw_data(data_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Load raw operational data from data_dir/raw/.

    Parses logs.jsonl, metrics.parquet, deployments.jsonl into dict lists.
    Validates every field that downstream feature extractors access at runtime.
    Preserves all fields; does not discard metric/deployment fields.
    """
    raw_dir = data_dir / "raw"
    _require_file(raw_dir / "topology.json", "topology file")
    _require_file(raw_dir / "logs.jsonl", "logs file")
    _require_file(raw_dir / "metrics.parquet", "metrics file")
    _require_file(raw_dir / "deployments.jsonl", "deployments file")

    # --- Logs: JSONL ---
    logs: list[dict[str, Any]] = []
    logs_path = raw_dir / "logs.jsonl"
    with logs_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"logs.jsonl line {line_no}: invalid JSON: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"logs.jsonl line {line_no}: expected JSON object")
            for field in ("timestamp", "service", "message"):
                if field not in record or record[field] is None:
                    raise ValueError(f"logs.jsonl line {line_no}: missing field '{field}'")
            logs.append({
                "timestamp": str(record["timestamp"]),
                "service": str(record["service"]),
                "message": str(record["message"]),
            })

    # --- Metrics: Parquet ---
    metrics: list[dict[str, Any]] = []
    metrics_path = raw_dir / "metrics.parquet"
    import pandas as pd  # pandas is already a core project dependency

    df = pd.read_parquet(metrics_path)
    for row_idx, row in df.iterrows():
        record = row.to_dict()
        for field in ("timestamp", "service", "metric", "value", "unit"):
            if field not in record or record[field] is None:
                raise ValueError(f"metrics.parquet row {row_idx}: missing field '{field}'")
        metrics.append({
            "timestamp": str(record["timestamp"]),
            "service": str(record["service"]),
            "metric": str(record["metric"]),
            "value": float(record["value"]),
            "unit": str(record["unit"]),
        })

    # --- Deployments: JSONL ---
    deployments: list[dict[str, Any]] = []
    deployments_path = raw_dir / "deployments.jsonl"
    with deployments_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"deployments.jsonl line {line_no}: invalid JSON: {exc}"
                ) from exc
            if not isinstance(record, dict):
                raise ValueError(
                    f"deployments.jsonl line {line_no}: expected JSON object"
                )
            for field in ("timestamp", "services", "deployment_id", "status", "duration_seconds"):
                if field not in record or record[field] is None:
                    raise ValueError(
                        f"deployments.jsonl line {line_no}: missing field '{field}'"
                    )
            deployments.append({
                "timestamp": str(record["timestamp"]),
                "services": list(record["services"]),
                "deployment_id": str(record["deployment_id"]),
                "status": str(record["status"]),
                "duration_seconds": int(record["duration_seconds"]),
            })

    return logs, metrics, deployments


def _init_pipeline() -> dict[str, Any]:
    """Build the shared in-memory pipeline once and cache in session state."""
    data_dir: Path = settings.data_dir
    _require_file(data_dir / "runbooks", "runbooks directory")

    # 1. Load raw data
    logs, metrics, deployments = _load_raw_data(data_dir)

    # 2. Load topology and build dependency graph
    topology = ServiceTopology.load(data_dir / "raw" / "topology.json")
    dep_graph = ServiceDependencyGraph(topology)
    services = dep_graph.services

    # 3. Create 5-minute windows
    all_windows = make_5min_windows(
        logs, metrics, deployments, services  # type: ignore[arg-type]
    )

    # 4. Chronological train/validation/test split
    train_windows, val_windows, test_windows = chronological_split(all_windows)

    # 5. Fit FeatureIntegrator on training windows only (vocabulary leakage prevention)
    integrator = FeatureIntegrator()
    detector = IsolationForestDetector()

    # 6. Correlator fits integrator + detector internally on training data only
    correlator = IncidentCorrelator(
        dependency_graph=dep_graph,
        time_window_minutes=settings.time_window_minutes,
    )
    correlator.fit(train_windows, integrator, detector)

    # 7. Correlate test windows -> candidates (history = train + val, no future leakage)
    history_windows = train_windows + val_windows
    candidates = correlator.correlate(test_windows, history_windows=history_windows)

    # 8. Index runbooks
    rag = RunbookRAG()
    rag.index(data_dir / "runbooks")

    # 9. Build context integrator and workflow for investigation page
    ctx_integrator = IncidentContextIntegrator(dep_graph, rag)
    workflow = build_workflow(ctx_integrator)

    # 10. Build contexts and invoke workflow per candidate (cached once).
    # Context is extracted from workflow.invoke() result (the build_context node
    # already calls integrator.build_context(candidate) and stores it in state).
    # This avoids building the context twice.
    contexts: dict[str, Any] = {}
    workflow_results: dict[str, Any] = {}
    for candidate in candidates:
        result = workflow.invoke({"candidate": candidate})
        workflow_results[candidate.incident_id] = result
        context = result.get("context")
        contexts[candidate.incident_id] = context

    # 11. Run EvaluationRunner for test-set metrics.
    # NOTE: EvaluationRunner.run() internally re-runs correlator.correlate() and
    # workflow.invoke() per candidate. This duplicates work already done above,
    # but is the smallest safe solution that does not modify Phase 5 code.
    # Ground truth is accessed ONLY inside EvaluationRunner.run().
    runner = EvaluationRunner(correlator, dep_graph, rag)
    eval_metrics = runner.run(test_windows, history_windows=history_windows, split="test")

    return {
        "dep_graph": dep_graph,
        "rag": rag,
        "correlator": correlator,
        "candidates": candidates,
        "contexts": contexts,
        "workflow_results": workflow_results,
        "eval_metrics": eval_metrics,
        "n_train": len(train_windows),
        "n_val": len(val_windows),
        "n_test": len(test_windows),
    }


def _ensure_pipeline() -> dict[str, Any]:
    """Return the cached pipeline, initializing on first access."""
    if "pipeline" not in st.session_state:
        with st.spinner("Initializing IncidentMind pipeline..."):
            st.session_state.pipeline = _init_pipeline()
    return cast(dict[str, Any], st.session_state.pipeline)


def main() -> None:
    st.set_page_config(page_title="IncidentMind", page_icon="\U0001F6E0", layout="wide")
    st.title("IncidentMind — AI/ML Incident Investigation")

    pipeline = _ensure_pipeline()

    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", list(PAGES.keys()), index=0)

    st.sidebar.divider()
    st.sidebar.caption(f"Candidates: {len(pipeline['candidates'])}")
    st.sidebar.caption(f"Workflow failures: {pipeline['eval_metrics'].get('workflow_failures', 0)}")

    render_fn = PAGES[page]
    render_fn(pipeline)


if __name__ == "__main__":
    main()
