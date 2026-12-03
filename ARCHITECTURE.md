# IncidentMind - AI/ML Engineering Project Architecture

## Project Vision

IncidentMind is an **AI/ML engineering platform** for incident investigation in microservice architectures. It is **not** a generic CRUD incident management tool. Every component must demonstrate ML/AI engineering rigor: proper train/test splits, evaluation metrics, synthetic data generation without label leakage, and reproducible experiments.

---

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           INCIDENTMIND PIPELINE                              │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────┐  │
│  │  DATA INGEST │───▶│  FEATURE ENG │───▶│  ANOMALY     │───▶│ CORRELA- │  │
│  │  (Synthetic  │    │  (Logs,      │    │  DETECTION   │    │  TION    │  │
│  │   Microsvc)  │    │   Metrics,   │    │  (Sklearn    │    │ (NetworkX│  │
│  │              │    │   Deployments)│   │   Isolation  │    │  Graph)  │  │
│  └──────────────┘    └──────────────┘    │   Forest)    │    └──────────┘  │
│                                           └──────────────┘         │        │
│                                                   │                │        │
│                                                   ▼                ▼        │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────────────────┐  │
│  │  RAG RETRIEVE│◀───│  EVIDENCE    │◀───│  LANGGRAPH INVESTIGATION     │  │
│  │  (Sentence   │    │  COLLECTION  │    │  WORKFLOW                    │  │
│  │   Transform  │    │  (Logs +     │    │  • Hypothesis Generation     │  │
│  │   + FAISS)   │    │   Runbooks)  │    │  • Evidence Scoring          │  │
│  └──────────────┘    └──────────────┘    │  • Root Cause Ranking        │  │
│         ▲                                 └──────────────────────────────┘  │
│         │                                           │                       │
│         ▼                                           ▼                       │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │                    STREAMLIT DASHBOARD                                │   │
│  │  • Anomaly Timeline    • Service Dependency Graph                    │   │
│  │  • Runbook Citations   • Hypothesis Explorer                         │   │
│  │  • Investigation Trail • Evaluation Reports                          │   │
│  └──────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Module Breakdown

### 1. Synthetic Data Generation (`incidentmind/data/`)
**Purpose**: Generate realistic microservice logs, metrics, deployments, and runbooks WITHOUT leaking root cause labels.

| Component | Description | Key Constraint |
|-----------|-------------|----------------|
| `service_topology.py` | NetworkX graph of 10-15 services with dependencies | Ground truth stored separately |
| `log_generator.py` | Structured logs (JSON) with timestamps, levels, service IDs | No root cause in log content |
| `metric_generator.py` | Time-series metrics (latency, error rate, CPU, memory) | Anomalies injected via config |
| `deployment_generator.py` | Deployment events with versions, services, timestamps | Correlated with anomalies optionally |
| `runbook_generator.py` | Markdown runbooks with symptoms, causes, remediation | Used only for RAG retrieval |
| `incident_scenarios.py` | Labeled incidents for evaluation ONLY (held-out test set) | Never used in training/Retrieval |

**Label Leakage Prevention**:
- Root cause labels stored in `data/ground_truth/` (excluded from model inputs)
- RAG corpus contains only runbooks, NOT incident postmortems
- Anomaly detection trained on "normal" windows only
- Evaluation uses held-out scenarios with strict separation

---

### 2. Feature Engineering (`incidentmind/features/`)
**Purpose**: Transform raw logs/metrics/deployments into ML-ready features.

| Module | Input | Output |
|--------|-------|--------|
| `log_features.py` | Raw logs (DataFrame) | TF-IDF vectors, log template counts, error ratios |
| `metric_features.py` | Time-series metrics | Rolling stats, derivatives, seasonal decomposition |
| `deployment_features.py` | Deployment events | Time-since-deploy, version distance, service overlap |
| `fusion.py` | All above | Unified feature matrix per time window |

**Time Window**: 5-minute tumbling windows aligned to deployment events.

---

### 3. Anomaly Detection (`incidentmind/models/anomaly/`)
**Purpose**: Detect anomalous behavior in service metrics/logs.

| Algorithm | Use Case | Config |
|-----------|----------|--------|
| `IsolationForest` | Multivariate metric anomalies | `n_estimators=200, contamination=0.01` |
| `LocalOutlierFactor` | Density-based log pattern anomalies | `n_neighbors=20` |
| `OneClassSVM` | Baseline for comparison | `nu=0.01, kernel='rbf'` |

**Training Protocol**:
- Train on "normal" windows only (no injected anomalies)
- Validate on synthetic anomalies with known injection times
- Metrics: Precision@K, Recall@K, F1, AUROC, AUPRC
- Threshold selection via Youden's J statistic on validation set

---

### 4. Cross-Service Event Correlation (`incidentmind/models/correlation/`)
**Purpose**: Build causal/temporal graphs linking anomalies across services.

**NetworkX Graph Construction**:
- **Nodes**: Services + Anomaly events + Deployment events
- **Edges**: 
  - `DEPENDS_ON` (static topology)
  - `TEMPORAL_PRECEDES` (event A within 5min before B)
  - `CORRELATED_METRICS` (Pearson > 0.7 on aligned windows)
  - `SHARED_DEPLOYMENT` (same deployment affected both)

**Algorithms**:
- **Root Cause Candidate Ranking**: Personalized PageRank from anomaly nodes
- **Propagation Path Extraction**: Shortest paths from deployment → anomaly cluster
- **Community Detection**: Louvain method for blast radius identification

---

### 5. RAG-Based Runbook Retrieval (`incidentmind/rag/`)
**Purpose**: Retrieve relevant runbooks with source citations for evidence-backed investigation.

**Pipeline**:
```
Query (anomaly summary) 
    → SentenceTransformer (all-MiniLM-L6-v2) 
    → FAISS Index (HNSW, efConstruction=200) 
    → Top-K runbook chunks 
    → Rerank with CrossEncoder (ms-marco-MiniLM-L6-v2) 
    → Cited evidence snippets
```

**Corpus**: Synthetic runbooks only (no incident postmortems).
**Chunking**: 512 tokens, 50 overlap, preserving section headers.
**Metadata**: service, symptom_keywords, runbook_id, section.

**Citation Format**: `[Runbook: {id}, Section: {section}, Score: {score:.3f}]`

---

### 6. Evidence-Backed Hypothesis Generation (`incidentmind/investigation/`)
**Purpose**: Generate and rank root cause hypotheses using collected evidence.

**Evidence Types**:
1. **Anomaly Evidence**: Detected anomalies with timestamps, services, scores
2. **Correlation Evidence**: Graph paths, propagation scores, community membership
3. **Deployment Evidence**: Recent deployments affecting implicated services
4. **Runbook Evidence**: Retrieved runbook snippets with citations

**Hypothesis Structure**:
```python
@dataclass
class Hypothesis:
    id: str
    root_cause_service: str
    root_cause_type: str  # deployment, config, dependency, resource, code
    description: str
    evidence: List[Evidence]  # each with type, source, weight, citation
    confidence: float  # 0-1, weighted evidence aggregation
    rank: int
```

**Scoring**: Weighted sum of evidence weights × source reliability.

---

### 7. LangGraph Investigation Workflow (`incidentmind/workflows/`)
**Purpose**: Orchestrate the end-to-end investigation as a stateful, auditable graph.

**Graph Nodes**:
```
ENTRY → ingest_alert 
      → detect_anomalies 
      → correlate_events 
      → retrieve_runbooks 
      → generate_hypotheses 
      → rank_hypotheses 
      → human_review (optional) 
      → FINALIZE
```

**State Schema**:
```python
@dataclass
class InvestigationState:
    alert: Alert
    time_window: Tuple[datetime, datetime]
    anomalies: List[Anomaly]
    correlation_graph: nx.DiGraph
    runbook_results: List[RunbookHit]
    hypotheses: List[Hypothesis]
    selected_hypothesis: Optional[Hypothesis]
    investigation_log: List[Step]  # full audit trail
```

**Checkpointing**: SQLite checkpointer for resume/replay.

---

### 8. Evaluation Framework (`incidentmind/evaluation/`)
**Purpose**: Rigorous evaluation on held-out synthetic incidents.

**Datasets**:
- `train_scenarios/`: 100 normal + 50 anomalous windows (for model training)
- `val_scenarios/`: 30 incidents with known root causes (for threshold tuning)
- `test_scenarios/`: 50 incidents with known root causes (FINAL evaluation only)

**Metrics**:

| Component | Metrics |
|-----------|---------|
| Anomaly Detection | Precision@K, Recall@K, F1, AUROC, AUPRC, Detection Latency |
| Correlation | Graph Precision/Recall (edge-level), Path Recovery Rate |
| RAG Retrieval | nDCG@5, MRR, Recall@10, Citation Accuracy |
| Hypothesis Ranking | Top-1 Accuracy, Top-3 Accuracy, MRR, Calibration (ECE) |
| End-to-End | Mean Time to Hypothesis (MTTH), Investigation Completeness |

**Protocol**:
1. Train models on `train_scenarios` only
2. Tune thresholds on `val_scenarios` only
3. **Single final evaluation** on `test_scenarios` (no retuning)
4. Report confidence intervals via bootstrap (1000 resamples)

---

### 9. Streamlit Dashboard (`incidentmind/dashboard/`)
**Purpose**: Interactive visualization for demonstration and human-in-the-loop review.

**Pages**:
1. **Overview**: System health, active anomalies, recent deployments
2. **Anomaly Timeline**: Time-series with anomaly overlays, filterable by service
3. **Dependency Graph**: Interactive NetworkX graph (PyVis), highlight propagation paths
4. **Investigation View**: Step-by-step LangGraph trace, evidence panel, hypothesis ranking
5. **Runbook Explorer**: Search/browse runbooks, view citations
6. **Evaluation Report**: Metrics tables, calibration plots, confusion matrices

---

## Project Structure

```
IncidentMind/
├── ARCHITECTURE.md          # This file
├── IMPLEMENTATION_PLAN.md   # Phase-by-phase plan
├── pyproject.toml           # Dependencies, build config
├── pytest.ini               # Test config
├── .gitignore
├── .env.example             # Template for API keys
├── Makefile                 # Common commands
│
├── incidentmind/            # Main package
│   ├── __init__.py
│   ├── config.py            # Central config (Pydantic Settings)
│   │
│   ├── data/                # Synthetic data generation
│   │   ├── __init__.py
│   │   ├── service_topology.py
│   │   ├── log_generator.py
│   │   ├── metric_generator.py
│   │   ├── deployment_generator.py
│   │   ├── runbook_generator.py
│   │   ├── incident_scenarios.py
│   │   └── generate.py      # CLI entry point
│   │
│   ├── features/            # Feature engineering
│   │   ├── __init__.py
│   │   ├── log_features.py
│   │   ├── metric_features.py
│   │   ├── deployment_features.py
│   │   └── fusion.py
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── anomaly/         # Anomaly detection models
│   │   │   ├── __init__.py
│   │   │   ├── isolation_forest.py
│   │   │   ├── lof.py
│   │   │   ├── one_class_svm.py
│   │   │   ├── base.py
│   │   │   └── train.py
│   │   └── correlation/     # Cross-service correlation
│   │       ├── __init__.py
│   │       ├── graph_builder.py
│   │       ├── propagation.py
│   │       └── ranking.py
│   │
│   ├── rag/                 # RAG pipeline
│   │   ├── __init__.py
│   │   ├── embedder.py
│   │   ├── indexer.py
│   │   ├── retriever.py
│   │   ├── reranker.py
│   │   └── corpus.py
│   │
│   ├── investigation/       # Evidence & hypotheses
│   │   ├── __init__.py
│   │   ├── evidence.py
│   │   ├── hypothesis.py
│   │   └── scorer.py
│   │
│   ├── workflows/           # LangGraph workflows
│   │   ├── __init__.py
│   │   ├── investigation_graph.py
│   │   ├── nodes.py
│   │   └── state.py
│   │
│   ├── evaluation/          # Evaluation framework
│   │   ├── __init__.py
│   │   ├── metrics.py
│   │   ├── dataset.py
│   │   ├── runner.py
│   │   └── reporting.py
│   │
│   └── dashboard/           # Streamlit app
│       ├── __init__.py
│       ├── app.py
│       ├── pages/
│       │   ├── 0_overview.py
│       │   ├── 1_anomalies.py
│       │   ├── 2_graph.py
│       │   ├── 3_investigation.py
│       │   ├── 4_runbooks.py
│       │   └── 5_evaluation.py
│       └── components/
│           ├── graph_viz.py
│           ├── timeline.py
│           └── evidence_panel.py
│
├── tests/                   # Pytest suite
│   ├── __init__.py
│   ├── conftest.py
│   ├── unit/
│   │   ├── test_data_generation.py
│   │   ├── test_features.py
│   │   ├── test_anomaly_models.py
│   │   ├── test_correlation.py
│   │   ├── test_rag.py
│   │   ├── test_investigation.py
│   │   └── test_workflows.py
│   ├── integration/
│   │   ├── test_end_to_end.py
│   │   └── test_evaluation.py
│   └── fixtures/
│       └── sample_data.py
│
├── data/                    # Generated data (gitignored)
│   ├── raw/
│   ├── processed/
│   ├── ground_truth/        # NEVER used in model inputs
│   └── runbooks/
│
├── models/                  # Trained models (gitignored)
│   ├── anomaly/
│   └── rag_index/
│
├── notebooks/               # Exploration/analysis (gitignored)
│   └── eda.ipynb
│
├── scripts/                 # Utility scripts
│   ├── train_all.py
│   ├── evaluate.py
│   └── run_dashboard.py
│
└── docs/                    # Documentation
    ├── architecture.md
    ├── data_generation.md
    ├── model_cards.md
    └── evaluation_protocol.md
```

---

## Configuration Management

**`incidentmind/config.py`** (Pydantic Settings):
```python
class Settings(BaseSettings):
    # Data
    n_services: int = 12
    n_incidents_train: int = 100
    n_incidents_val: int = 30
    n_incidents_test: int = 50
    time_window_minutes: int = 5
    
    # Anomaly Detection
    contamination: float = 0.01
    n_estimators: int = 200
    
    # RAG
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"
    chunk_size: int = 512
    chunk_overlap: int = 50
    top_k_retrieve: int = 20
    top_k_rerank: int = 5
    
    # LLM (Optional)
    gemini_api_key: Optional[str] = None
    gemini_model: str = "gemini-1.5-flash"
    
    # Paths
    data_dir: Path = Path("data")
    models_dir: Path = Path("models")
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
```

---

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| **Synthetic data only** | Full control over ground truth, no PII, reproducible |
| **No label leakage** | Ground truth isolated; RAG uses runbooks only; models trained on normal data |
| **Scikit-learn first** | Interpretable, fast iteration, solid baselines before deep learning |
| **NetworkX for graphs** | Native Python, excellent algorithms, easy visualization |
| **FAISS over ChromaDB** | Lower latency, no external dependency, sufficient for synthetic scale |
| **LangGraph over chains** | Stateful, checkpointable, human-in-the-loop ready, audit trail |
| **Streamlit dashboard** | Rapid prototyping, interactive, Python-native |
| **Pytest + fixtures** | Industry standard, parametrized tests, CI-friendly |

---

## Dependencies (pyproject.toml)

```toml
[project]
name = "incidentmind"
version = "0.1.0"
description = "AI/ML incident investigation for microservices"
requires-python = ">=3.11"
dependencies = [
    # Core ML/Data
    "scikit-learn>=1.3",
    "pandas>=2.1",
    "numpy>=1.24",
    "scipy>=1.11",
    
    # Graph
    "networkx>=3.2",
    
    # RAG
    "sentence-transformers>=2.2",
    "faiss-cpu>=1.7",
    "langchain>=0.1",
    "langchain-community>=0.0",
    "langgraph>=0.0.20",
    
    # LLM (Optional)
    "google-generativeai>=0.3",
    
    # Dashboard
    "streamlit>=1.28",
    "plotly>=5.17",
    "pyvis>=0.3",
    
    # Config
    "pydantic>=2.5",
    "pydantic-settings>=2.1",
    "python-dotenv>=1.0",
    
    # Utilities
    "tqdm>=4.66",
    "pyyaml>=6.0",
    "structlog>=24.1",
]

[project.optional-dependencies]
dev = [
    "pytest>=7.4",
    "pytest-cov>=4.1",
    "pytest-mock>=3.12",
    "ruff>=0.1",
    "mypy>=1.7",
    "pre-commit>=3.5",
    "jupyter>=1.0",
]
eval = [
    "scikit-learn-intelex>=2023",  # Optional acceleration
]
llm = [
    "google-generativeai>=0.3",
    "langchain-google-genai>=0.0",
]

[tool.pytest.ini_options]
testpaths = ["tests"]
python_files = ["test_*.py"]
python_classes = ["Test*"]
python_functions = ["test_*"]
addopts = "-v --strict-markers --tb=short"
markers = [
    "unit: Unit tests",
    "integration: Integration tests",
    "slow: Slow tests",
    "llm: Tests requiring LLM API",
]

[tool.ruff]
line-length = 100
target-version = "py311"
select = ["E", "F", "I", "UP", "B", "C4", "PTH", "T20"]
ignore = ["E501", "B008"]

[tool.mypy]
python_version = "3.11"
strict = true
warn_return_any = true
```

---

## Reproducibility Requirements

1. **Random Seeds**: All generators/models accept `seed` parameter
2. **Version Pinning**: Exact versions in `pyproject.toml`
3. **Data Versioning**: Generated data checksums recorded in `data/manifest.json`
4. **Model Cards**: Each trained model saved with metadata (hyperparams, metrics, data hash)
5. **Experiment Tracking**: MLflow or simple JSON logs in `models/experiments/`