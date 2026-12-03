"""Unit tests for ServiceDependencyGraph adapter."""

import pytest

from incidentmind.data.service_topology import generate_topology
from incidentmind.graph.service_dependency_graph import ServiceDependencyGraph


def test_graph_preserves_all_services() -> None:
    topology = generate_topology(seed=42)
    graph = ServiceDependencyGraph(topology)
    assert set(graph.services) == {
        "api-gateway",
        "auth-service",
        "payment-service",
        "inventory-service",
        "notification-service",
    }


def test_graph_preserves_all_dependencies() -> None:
    topology = generate_topology(seed=42)
    graph = ServiceDependencyGraph(topology)
    deps = set(graph.dependencies)
    expected = {
        ("api-gateway", "auth-service", "DEPENDS_ON"),
        ("api-gateway", "payment-service", "DEPENDS_ON"),
        ("api-gateway", "inventory-service", "DEPENDS_ON"),
        ("api-gateway", "notification-service", "DEPENDS_ON"),
        ("payment-service", "inventory-service", "CALLS"),
        ("payment-service", "notification-service", "CALLS"),
        ("inventory-service", "notification-service", "CALLS"),
    }
    assert deps == expected


def test_node_and_edge_counts() -> None:
    topology = generate_topology(seed=42)
    graph = ServiceDependencyGraph(topology)
    assert graph.n_services == 5
    assert graph.n_dependencies == 7


def test_get_downstream_dependencies() -> None:
    topology = generate_topology(seed=42)
    graph = ServiceDependencyGraph(topology)
    assert set(graph.get_downstream("api-gateway")) == {
        "auth-service", "payment-service", "inventory-service", "notification-service"
    }
    assert set(graph.get_downstream("payment-service")) == {
        "inventory-service", "notification-service"
    }


def test_get_upstream_dependents() -> None:
    topology = generate_topology(seed=42)
    graph = ServiceDependencyGraph(topology)
    assert set(graph.get_upstream("notification-service")) == {
        "api-gateway", "payment-service", "inventory-service"
    }
    assert graph.get_upstream("api-gateway") == []


def test_has_service_known_and_unknown() -> None:
    topology = generate_topology(seed=42)
    graph = ServiceDependencyGraph(topology)
    assert graph.has_service("api-gateway")
    assert not graph.has_service("unknown-service")


def test_validate_service_unknown_raises() -> None:
    topology = generate_topology(seed=42)
    graph = ServiceDependencyGraph(topology)
    with pytest.raises(ValueError, match="Unknown service"):
        graph.validate_service("nonexistent")


def test_validate_dependency_invalid_raises() -> None:
    topology = generate_topology(seed=42)
    graph = ServiceDependencyGraph(topology)
    with pytest.raises(ValueError, match="Unknown service"):
        graph.validate_dependency("api-gateway", "nonexistent")


def test_validate_dependency_existing_services_no_edge_raises() -> None:
    """validate_dependency raises ValueError for existing services with no edge."""
    topology = generate_topology(seed=42)
    graph = ServiceDependencyGraph(topology)
    with pytest.raises(ValueError, match="No dependency"):
        graph.validate_dependency("notification-service", "api-gateway")


def test_get_edge_type_returns_correct_type() -> None:
    topology = generate_topology(seed=42)
    graph = ServiceDependencyGraph(topology)
    assert graph.get_edge_type("api-gateway", "auth-service") == "DEPENDS_ON"
    assert graph.get_edge_type("payment-service", "inventory-service") == "CALLS"
    assert graph.get_edge_type("api-gateway", "notification-service") == "DEPENDS_ON"
    assert graph.get_edge_type("notification-service", "api-gateway") is None


def test_downstream_returns_empty_for_leaf() -> None:
    topology = generate_topology(seed=42)
    graph = ServiceDependencyGraph(topology)
    assert graph.get_downstream("notification-service") == []


def test_upstream_returns_empty_for_root() -> None:
    topology = generate_topology(seed=42)
    graph = ServiceDependencyGraph(topology)
    assert graph.get_upstream("api-gateway") == []


def test_deterministic_from_seed() -> None:
    t1 = generate_topology(seed=42)
    t2 = generate_topology(seed=42)
    g1 = ServiceDependencyGraph(t1)
    g2 = ServiceDependencyGraph(t2)
    assert g1.to_dict() == g2.to_dict()
    assert g1.n_services == g2.n_services
    assert g1.n_dependencies == g2.n_dependencies


def test_to_dict_serializes_correctly() -> None:
    topology = generate_topology(seed=42)
    graph = ServiceDependencyGraph(topology)
    data = graph.to_dict()
    assert "services" in data
    assert "dependencies" in data
    assert "metadata" in data
    assert len(data["services"]) == 5
    assert len(data["dependencies"]) == 7


def test_adapter_shares_same_graph_object() -> None:
    topology = generate_topology(seed=42)
    graph = ServiceDependencyGraph(topology)
    assert graph.graph is topology.graph
