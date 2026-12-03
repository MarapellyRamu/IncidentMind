"""Service topology generation with JSON schema validation."""

import hashlib
import json
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
from jsonschema import validate

from incidentmind.config import settings

TOPOLOGY_SCHEMA = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "required": ["services", "dependencies"],
    "properties": {
        "services": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["id", "name", "type"],
                "properties": {
                    "id": {"type": "string", "minLength": 1},
                    "name": {"type": "string", "minLength": 1},
                    "type": {"type": "string", "enum": ["gateway", "service", "database", "queue", "cache"]},
                },
            },
            "minItems": 2,
        },
        "dependencies": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["source", "target", "type"],
                "properties": {
                    "source": {"type": "string", "minLength": 1},
                    "target": {"type": "string", "minLength": 1},
                    "type": {"type": "string", "enum": ["DEPENDS_ON", "CALLS", "READS_FROM", "WRITES_TO"]},
                },
            },
        },
        "metadata": {
            "type": "object",
            "properties": {
                "generated_at": {"type": "string", "format": "date-time"},
                "seed": {"type": "integer"},
                "n_services": {"type": "integer"},
                "n_dependencies": {"type": "integer"},
            },
            "required": ["generated_at", "seed", "n_services", "n_dependencies"],
        },
    },
}


class ServiceTopology:
    """Manages service topology graph with validation."""

    def __init__(self, graph: nx.DiGraph, metadata: dict[str, Any]):  # type: ignore[type-arg]
        self.graph: nx.DiGraph = graph  # type: ignore[type-arg]
        self.metadata = metadata

    def to_dict(self) -> dict[str, Any]:
        """Convert to serializable dictionary."""
        services = []
        for node_id, data in self.graph.nodes(data=True):
            services.append({"id": node_id, **data})

        dependencies = []
        for src, tgt, data in self.graph.edges(data=True):
            dependencies.append({"source": src, "target": tgt, **data})

        return {
            "services": services,
            "dependencies": dependencies,
            "metadata": self.metadata,
        }

    def save(self, path: Path) -> None:
        """Save topology to JSON file with validation."""
        data = self.to_dict()
        validate(instance=data, schema=TOPOLOGY_SCHEMA)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, default=str))

    @classmethod
    def load(cls, path: Path) -> "ServiceTopology":
        """Load topology from JSON file with validation."""
        data = json.loads(path.read_text())
        validate(instance=data, schema=TOPOLOGY_SCHEMA)

        graph: nx.DiGraph = nx.DiGraph()  # type: ignore[type-arg]
        for svc in data["services"]:
            node_id = svc.pop("id")
            graph.add_node(node_id, **svc)
        for dep in data["dependencies"]:
            src = dep.pop("source")
            tgt = dep.pop("target")
            graph.add_edge(src, tgt, **dep)

        return cls(graph, data["metadata"])

    def get_service_names(self) -> list[str]:
        """Get list of service IDs."""
        return list(self.graph.nodes())

    def get_dependencies(self, service: str) -> list[str]:
        """Get services that the given service depends on."""
        return list(self.graph.successors(service))

    def get_dependents(self, service: str) -> list[str]:
        """Get services that depend on the given service."""
        return list(self.graph.predecessors(service))

    def checksum(self) -> str:
        """Compute SHA256 of canonical JSON representation."""
        data = self.to_dict()
        canonical = json.dumps(data, sort_keys=True, default=str)
        return hashlib.sha256(canonical.encode()).hexdigest()


def generate_topology(seed: int | None = None) -> ServiceTopology:
    """Generate a 5-service topology with realistic dependencies."""
    np.random.default_rng(seed or settings.random_seed)

    service_defs = [
        {"id": "api-gateway", "name": "API Gateway", "type": "gateway"},
        {"id": "auth-service", "name": "Auth Service", "type": "service"},
        {"id": "payment-service", "name": "Payment Service", "type": "service"},
        {"id": "inventory-service", "name": "Inventory Service", "type": "service"},
        {"id": "notification-service", "name": "Notification Service", "type": "service"},
    ]

    graph: nx.DiGraph = nx.DiGraph()  # type: ignore[type-arg]
    for svc in service_defs:
        graph.add_node(svc["id"], name=svc["name"], type=svc["type"])

    # Realistic dependencies: gateway -> auth, payment, inventory, notification
    # payment -> inventory (check stock), notification (send receipt)
    # inventory -> notification (low stock alerts)
    edges = [
        ("api-gateway", "auth-service", "DEPENDS_ON"),
        ("api-gateway", "payment-service", "DEPENDS_ON"),
        ("api-gateway", "inventory-service", "DEPENDS_ON"),
        ("api-gateway", "notification-service", "DEPENDS_ON"),
        ("payment-service", "inventory-service", "CALLS"),
        ("payment-service", "notification-service", "CALLS"),
        ("inventory-service", "notification-service", "CALLS"),
    ]

    for src, tgt, etype in edges:
        graph.add_edge(src, tgt, type=etype)

    metadata = {
        "generated_at": np.datetime64("2024-01-01T00:00:00", "s").astype(str),
        "seed": int(seed or settings.random_seed),
        "n_services": graph.number_of_nodes(),
        "n_dependencies": graph.number_of_edges(),
    }

    return ServiceTopology(graph, metadata)


def save_topology(topology: ServiceTopology, output_dir: Path) -> Path:
    """Save topology and return path."""
    path = output_dir / "topology.json"
    topology.save(path)
    return path