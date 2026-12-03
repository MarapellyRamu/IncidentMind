# IncidentMind

AI/ML incident investigation platform for microservice architectures. Built as an ML engineering project with rigorous evaluation, not a generic CRUD application.

## Features

- **Synthetic Data Generation**: 5 microservices (api-gateway, auth-service, payment-service, inventory-service, notification-service), 10,892 logs, metrics, deployments, runbooks
- **Anomaly Detection**: Isolation Forest on log/metric/deployment features (Phase 2)
- **Service Dependency Graph**: NetworkX-based topology with dependency edges (Phase 3)
- **Runbook RAG**: TF-IDF lexical retrieval over incident runbooks (Phase 3) — lexical similarity, not transformer semantic embeddings
- **Incident Correlation**: Cross-service event correlation using dependency topology and temporal proximity (Phase 3)
- **Incident Context Integration**: Combines candidates, dependency graph, and runbook evidence into structured investigation context (Phase 3)
- **Evidence-Backed Hypotheses**: LangGraph-driven deterministic investigation workflow with hypothesis generation and evidence scoring (Phase 4)
- **Strict Evaluation**: Fixed train/validation/test splits, candidate-to-incident matching, detection precision/recall/F1, origin accuracy, RAG Recall@K/MRR, onset delay (Phase 5)
- **Streamlit Dashboard**: Overview, Investigation, Evaluation pages (Phase 6)

## Architecture

```mermaid
graph TD
    A[Data Generation] --> B[Feature Engineering]
    B --> C[Anomaly Detection]
    C --> D[Incident Correlation]
    R[Runbook Documents] --> TF[TF-IDF Retrieval]
    D --> IC[Incident Context]
    TF --> IC
    IC --> G[LangGraph Workflow]
    G --> H[Evaluation]
    H --> I[Streamlit Dashboard]
    
    subgraph Phase 1
    A
    end
    
    subgraph Phase 2
    B
    C
    end
    
    subgraph Phase 3
    D
    R
    TF
    IC
    end
    
    subgraph Phase 4
    G
    end
    
    subgraph Phase 5
    H
    end
    
    subgraph Phase 6
    I
    end
```

## Project Structure

```
IncidentMind/
├── pyproject.toml          # Dependencies & config
├── requirements.txt        # Runtime dependencies for deployment
├── pytest.ini              # Test config
├── README.md               # This file
├── .gitignore              # Git ignore rules
├── .env.example            # Env template
│
├── incidentmind/           # Main package
│   ├── __init__.py
│   ├── config.py           # Pydantic Settings
│   ├── data/               # Synthetic data generation
│   │   ├── __init__.py
│   │   ├── service_topology.py
│   │   ├── log_generator.py
│   │   ├── metric_generator.py
│   │   ├── deployment_generator.py
│   │   ├── runbook_generator.py
│   │   ├── incident_scenarios.py
│   │   └── generate.py     # CLI: python -m incidentmind.data.generate
│   ├── features/           # Feature engineering
│   │   ├── __init__.py
│   │   ├── log_features.py
│   │   ├── metric_features.py
│   │   ├── deployment_features.py
│   │   ├── integration.py
│   │   └── windowing.py
│   ├── graph/              # Service dependency graph
│   │   ├── __init__.py
│   │   └── service_dependency_graph.py
│   ├── models/             # Anomaly detection models
│   │   ├── __init__.py
│   │   └── isolation_forest.py
│   ├── rag/                # Runbook RAG (TF-IDF lexical retrieval)
│   │   ├── __init__.py
│   │   └── runbook_rag.py
│   ├── context/            # Incident context integration
│   │   ├── __init__.py
│   │   └── incident_context.py
│   ├── correlation/        # Cross-service incident correlation
│   │   ├── __init__.py
│   │   └── incident_correlator.py
│   ├── workflow/           # LangGraph investigation workflow
│   │   ├── __init__.py
│   │   └── investigation.py
│   ├── evaluation/         # Evaluation framework
│   │   ├── __init__.py
│   │   ├── dataset.py
│   │   ├── matching.py
│   │   ├── metrics.py
│   │   └── runner.py
│   └── dashboard/          # Streamlit dashboard
│       ├── __init__.py
│       ├── app.py
│       ├── pages/
│       │   ├── overview.py
│       │   ├── investigation.py
│       │   └── evaluation.py
│       └── components/
│           ├── service_graph.py
│           └── candidate_list.py
│
├── tests/                  # Test suite (17 unit test files + 1 fixture)
│   ├── __init__.py
│   ├── conftest.py
│   ├── fixtures/
│   │   └── sample_data.py
│   └── unit/
│       ├── test_data_generation.py
│       ├── test_evaluation_dataset.py
│       ├── test_evaluation_import.py
│       ├── test_evaluation_matching.py
│       ├── test_evaluation_metrics.py
│       ├── test_evaluation_runner.py
│       ├── test_features_deployment_features.py
│       ├── test_features_integration.py
│       ├── test_features_log_features.py
│       ├── test_features_metric_features.py
│       ├── test_features_windowing.py
│       ├── test_incident_context.py
│       ├── test_incident_correlation.py
│       ├── test_investigation_workflow.py
│       ├── test_isolation_forest.py
│       ├── test_runbook_rag.py
│       └── test_service_dependency_graph.py
│
└── data/                   # Generated data (tracked in repo)
    ├── raw/                # topology.json, logs.jsonl, metrics.parquet, deployments.jsonl
    ├── runbooks/           # 18 runbook markdown files
    ├── ground_truth/       # incidents.jsonl (labels for evaluation only)
    ├── manifest.json       # SHA256 checksums
    └── processed/          # Feature matrices (generated at runtime, ignored by git)
```

## Setup

### Prerequisites

- Python 3.13.14 tested

### Installation

```bash
# Clone the repository
cd IncidentMind

# Install runtime dependencies
pip install -r requirements.txt
```

No additional installation step is required. The dashboard runs directly from the repository root:

```bash
python -m streamlit run incidentmind/dashboard/app.py --server.headless true
```

## Dataset

The project includes pre-generated synthetic data:

| Component | Files | Description |
|-----------|-------|-------------|
| Topology | `data/raw/topology.json` | 5 services, 7 dependency edges |
| Logs | `data/raw/logs.jsonl` | 10,892 structured log entries |
| Metrics | `data/raw/metrics.parquet` | Time-series metrics (latency, error rate, CPU, memory) |
| Deployments | `data/raw/deployments.jsonl` | 20 deployment events |
| Runbooks | `data/runbooks/*.md` | 18 runbooks with symptoms/causes/remediation sections |
| Ground truth | `data/ground_truth/incidents.jsonl` | 40 labeled incidents (20 train, 10 validation, 10 test) |
| Manifest | `data/manifest.json` | SHA256 checksums for reproducibility |

## Ground Truth Separation

Incident labels in `data/ground_truth/incidents.jsonl` are **never** read by:
- Feature engineering
- Anomaly detection models
- Correlation graph builder
- RAG retriever
- Investigation workflow

They are **only** used by `incidentmind/evaluation/dataset.py` (Phase 5) for final evaluation scoring via `EvaluationRunner.run()`. The dashboard never reads ground truth directly.

## Dashboard

The Streamlit dashboard has three pages:

1. **Overview** — System status, service dependency graph, anomaly summary, recent incident candidates
2. **Investigation** — Select an incident candidate, view affected/originating services, anomaly events, retrieved runbook chunks, and hypotheses with raw scores
3. **Evaluation** — Phase 5 test-set metrics: detection precision/recall/F1, root-cause accuracy, RAG Recall@K/MRR, detection delay, workflow failure counts

```bash
python -m streamlit run incidentmind/dashboard/app.py --server.headless true
```

### Important Notes on Hypothesis Scores

Hypothesis scores are **raw evidence aggregation values**, not probabilities. They do not represent the likelihood of root cause and should not be interpreted as such.

### Evaluation Metrics

Evaluation metrics are computed on the 10-incident held-out test set. RAG Recall@K and MRR use service-label proxies (chunk.service == root_cause_service), not human-annotated relevance judgments. The dataset is synthetic and small; results should be interpreted as indicative of pipeline behavior, not production performance.

## Testing

```bash
# Run full test suite
pytest tests/

# Lint
ruff check incidentmind/

# Type-check
mypy incidentmind/
```

Last recorded full regression run: 373 passed, 0 failed, 0 skipped.

## Limitations

- The evaluation dataset is synthetic and small (40 incidents total, 10 held-out test incidents)
- Runbook RAG uses TF-IDF lexical retrieval, not transformer semantic embeddings
- No human-annotated relevance labels exist for RAG evaluation
- Hypothesis scores are raw scores, not probabilities
- No production deployment or real-world validation has been performed
- The dashboard has not been deployed to Render yet

## Render Deployment

**Status: Pending** — Deployment to Render has not been completed yet.

When ready, the following steps are required:

1. Initialize a Git repository (`git init`)
2. Commit all source code, tests, and data files
3. Add `render.yaml` or `Procfile` for Render configuration
4. Add `runtime.txt` to pin the Python version
5. Push to GitHub and connect Render

## License

No license file is present in this repository.