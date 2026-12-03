"""Pytest fixtures for IncidentMind tests."""

import tempfile
from pathlib import Path

import pytest

from incidentmind.config import settings
from incidentmind.data.deployment_generator import DeploymentGenerator
from incidentmind.data.incident_scenarios import IncidentScenarioGenerator
from incidentmind.data.log_generator import LogGenerator
from incidentmind.data.metric_generator import MetricGenerator
from incidentmind.data.runbook_generator import RunbookGenerator
from incidentmind.data.service_topology import generate_topology


@pytest.fixture(scope="session")
def temp_dir():
    """Create a temporary directory for test outputs."""
    with tempfile.TemporaryDirectory() as tmp:
        yield Path(tmp)


@pytest.fixture(scope="session")
def seed() -> int:
    """Fixed seed for reproducibility."""
    return 42


@pytest.fixture(scope="session")
def services() -> list[str]:
    """Standard 5 service names."""
    return settings.service_names


@pytest.fixture(scope="session")
def topology(services, seed):
    """Generated service topology."""
    return generate_topology(seed=seed)


@pytest.fixture(scope="session")
def log_generator(services, seed):
    """Log generator instance."""
    return LogGenerator(services, seed=seed)


@pytest.fixture(scope="session")
def metric_generator(services, seed):
    """Metric generator instance."""
    return MetricGenerator(services, seed=seed)


@pytest.fixture(scope="session")
def deployment_generator(services, seed):
    """Deployment generator instance."""
    return DeploymentGenerator(services, seed=seed)


@pytest.fixture(scope="session")
def runbook_generator(services, seed):
    """Runbook generator instance."""
    return RunbookGenerator(services, seed=seed)


@pytest.fixture(scope="session")
def incident_generator(services, topology, seed):
    """Incident scenario generator instance."""
    return IncidentScenarioGenerator(services, topology, seed=seed)


@pytest.fixture
def sample_logs(log_generator):
    """Small sample of logs for fast tests."""
    return log_generator.generate_logs(n_logs=100, days=1)


@pytest.fixture
def sample_metrics(metric_generator):
    """Small sample of metrics for fast tests."""
    return metric_generator.generate_metrics(days=1)


@pytest.fixture
def sample_deployments(deployment_generator):
    """Small sample of deployments for fast tests."""
    return deployment_generator.generate_deployments(n_deployments=5, days=1)


@pytest.fixture
def sample_runbooks(runbook_generator):
    """Small sample of runbooks for fast tests."""
    return runbook_generator.generate_runbooks(n_runbooks=5)


@pytest.fixture
def sample_incidents(incident_generator):
    """Small sample of incidents for fast tests."""
    return incident_generator.generate_incidents(n_train=3, n_val=2, n_test=1)


# Reproducibility verification fixtures
@pytest.fixture
def deterministic_topology(seed):
    """Topology generated twice with same seed should be identical."""
    t1 = generate_topology(seed=seed)
    t2 = generate_topology(seed=seed)
    assert t1.checksum() == t2.checksum(), "Topology not reproducible with same seed"
    return t1


@pytest.fixture
def deterministic_logs(services, seed):
    """Logs generated twice with same seed should be identical."""
    g1 = LogGenerator(services, seed=seed)
    g2 = LogGenerator(services, seed=seed)
    logs1 = g1.generate_logs(n_logs=50, days=1)
    logs2 = g2.generate_logs(n_logs=50, days=1)
    assert g1.checksum(logs1) == g2.checksum(logs2), "Logs not reproducible with same seed"
    return logs1


@pytest.fixture
def deterministic_metrics(services, seed):
    """Metrics generated twice with same seed should be identical."""
    g1 = MetricGenerator(services, seed=seed)
    g2 = MetricGenerator(services, seed=seed)
    df1 = g1.generate_metrics(days=1)
    df2 = g2.generate_metrics(days=1)
    assert g1.checksum(df1) == g2.checksum(df2), "Metrics not reproducible with same seed"
    return df1