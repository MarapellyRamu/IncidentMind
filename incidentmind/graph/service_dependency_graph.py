"""Service dependency graph adapter for IncidentMind Phase 3.

Lightweight validation and query layer over ServiceTopology without
duplicating NetworkX graph state.
"""

from __future__ import annotations

from typing import Any

import networkx as nx

from incidentmind.data.service_topology import ServiceTopology


class ServiceDependencyGraph:
    """Lightweight dependency-query adapter over ServiceTopology.

    Wraps an existing ServiceTopology without duplicating graph state.
    Provides validation and convenience accessors for incident correlation.
    Does not access ground truth or incident labels.
    """

    def __init__(self, topology: ServiceTopology) -> None:
        self._topology = topology

    @property
    def graph(self) -> nx.DiGraph[Any, Any, Any]:
        """Return the underlying NetworkX graph (same object as ServiceTopology)."""
        return self._topology.graph  # type: ignore[no-any-return]

    @property
    def services(self) -> list[str]:
        """Return all service node IDs."""
        return self._topology.get_service_names()  # type: ignore[no-any-return]

    @property
    def dependencies(self) -> list[tuple[str, str, str]]:
        """Return all dependency edges as (source, target, type) tuples."""
        return [
            (src, tgt, data["type"])
            for src, tgt, data in self._topology.graph.edges(data=True)
        ]

    @property
    def n_services(self) -> int:
        """Return the number of service nodes."""
        return self._topology.graph.number_of_nodes()  # type: ignore[no-any-return]

    @property
    def n_dependencies(self) -> int:
        """Return the number of dependency edges."""
        return self._topology.graph.number_of_edges()  # type: ignore[no-any-return]

    @property
    def metadata(self) -> dict[str, Any]:
        """Return topology metadata."""
        return self._topology.metadata  # type: ignore[no-any-return]

    def has_service(self, service: str) -> bool:
        """Return True if the service exists in the graph."""
        return service in self._topology.graph

    def get_downstream(self, service: str) -> list[str]:
        """Return services that the given service depends on (successors).

        Raises:
            ValueError: If the service does not exist.
        """
        self.validate_service(service)
        return self._topology.get_dependencies(service)  # type: ignore[no-any-return]

    def get_upstream(self, service: str) -> list[str]:
        """Return services that depend on the given service (predecessors).

        Raises:
            ValueError: If the service does not exist.
        """
        self.validate_service(service)
        return self._topology.get_dependents(service)  # type: ignore[no-any-return]

    def get_edge_type(self, source: str, target: str) -> str | None:
        """Return the dependency type for an edge, or None if no edge exists."""
        self.validate_service(source)
        self.validate_service(target)
        if self._topology.graph.has_edge(source, target):
            edge_type = self._topology.graph[source][target]["type"]
            if isinstance(edge_type, str):
                return edge_type
        return None

    def validate_service(self, service: str) -> None:
        """Raise ValueError if the service does not exist."""
        if not self.has_service(service):
            raise ValueError(f"Unknown service: {service!r}")

    def validate_dependency(self, source: str, target: str) -> None:
        """Raise ValueError if the dependency edge does not exist."""
        self.validate_service(source)
        self.validate_service(target)
        if not self._topology.graph.has_edge(source, target):
            raise ValueError(
                f"No dependency from {source!r} to {target!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        """Return a serializable topology dictionary."""
        return self._topology.to_dict()  # type: ignore[no-any-return]
