"""Incident correlation: anomaly detection + dependency-graph grouping."""

from __future__ import annotations

import hashlib
import json
import math
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from incidentmind.config import settings
from incidentmind.features.integration import FeatureIntegrator
from incidentmind.features.windowing import Window
from incidentmind.graph.service_dependency_graph import ServiceDependencyGraph
from incidentmind.models.isolation_forest import IsolationForestDetector


@dataclass(frozen=True)
class AnomalyEvent:
    event_id: str
    window: Window
    service: str
    start_ts: datetime
    end_ts: datetime
    anomaly_score: float
    is_anomaly: bool


@dataclass
class IncidentCandidate:
    incident_id: str
    start_ts: datetime
    end_ts: datetime
    affected_services: list[str]
    anomaly_events: list[AnomalyEvent]
    possible_originating_services: list[str]
    confidence_score: float
    evidence: dict[str, list[Window]]


def _normalize_value(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"non-finite float: {value}")
        return value
    if isinstance(value, str):
        return value
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Mapping):
        for key in value:
            if not isinstance(key, str):
                raise ValueError(f"dict key must be string: {key!r}")
        return dict(sorted((k, _normalize_value(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return [_normalize_value(v) for v in value]
    raise ValueError(f"unsupported type: {type(value).__name__}")


def _canonical_window_content(window: Window) -> dict[str, Any]:
    metrics_norm: list[dict[str, Any]] = []
    for m in window.metrics:
        val = m["value"]
        if isinstance(val, bool):
            raise ValueError("metric value must not be boolean")
        if not isinstance(val, (int, float)):
            raise ValueError(f"metric value must be numeric: {val!r}")
        if isinstance(val, float) and not math.isfinite(val):
            raise ValueError(f"non-finite metric value: {val}")
        metrics_norm.append({
            "timestamp": m["timestamp"],
            "service": m["service"],
            "metric": m["metric"],
            "value": float(val).hex(),
            "unit": m["unit"],
        })

    return {
        "service": window.key.service,
        "start_key_iso": window.key.start_iso,
        "start_ts_iso": window.start_ts.isoformat(),
        "end_iso": window.end_ts.isoformat(),
        "logs": window.logs,
        "metrics": metrics_norm,
        "deployments": window.deployments,
    }


def _canonical_payload(window: Window, score: float) -> str:
    content = dict(_canonical_window_content(window))
    content["score_hex"] = float(score).hex()
    normalized = _normalize_value(content)
    return json.dumps(normalized, sort_keys=True, separators=(",", ":"))


def _compute_event_id(window: Window, score: float) -> str:
    payload = _canonical_payload(window, score)
    h = hashlib.sha256(payload.encode("utf-8"))
    return h.hexdigest()[:16]


class IncidentCorrelator:
    """Correlates anomaly windows into incidents using a service dependency graph.

    Correlation requires both a direct dependency edge and time proximity
    (within ``time_window_minutes``) between anomaly events. Connected
    components are computed deterministically via BFS.
    """

    def __init__(
        self,
        dependency_graph: ServiceDependencyGraph,
        time_window_minutes: int | None = None,
        anomaly_score_threshold: float | None = None,
        max_events_for_confidence: int = 10,
    ) -> None:
        self.dependency_graph = dependency_graph

        if time_window_minutes is None:
            self.time_window_minutes = settings.time_window_minutes
        else:
            if isinstance(time_window_minutes, bool) or not isinstance(
                time_window_minutes, int
            ):
                raise ValueError("time_window_minutes must be an integer")
            if time_window_minutes <= 0:
                raise ValueError("time_window_minutes must be positive")
            self.time_window_minutes = time_window_minutes

        if anomaly_score_threshold is not None:
            if isinstance(anomaly_score_threshold, bool) or not isinstance(
                anomaly_score_threshold, (int, float)
            ):
                raise ValueError("anomaly_score_threshold must be numeric")
            if not math.isfinite(anomaly_score_threshold):
                raise ValueError("anomaly_score_threshold must be finite")
        self.anomaly_score_threshold = anomaly_score_threshold

        if isinstance(max_events_for_confidence, bool) or not isinstance(
            max_events_for_confidence, int
        ):
            raise ValueError("max_events_for_confidence must be an integer")
        if max_events_for_confidence <= 0:
            raise ValueError("max_events_for_confidence must be positive")
        self.max_events_for_confidence = max_events_for_confidence

        self.integrator: FeatureIntegrator | None = None
        self.detector: IsolationForestDetector | None = None
        self._fitted = False

    def fit(
        self,
        train_windows: list[Window],
        feature_integrator: FeatureIntegrator,
        detector: IsolationForestDetector,
    ) -> IncidentCorrelator:
        if self._fitted:
            raise ValueError("IncidentCorrelator is already fitted")
        feature_integrator.fit(train_windows)
        train_X = feature_integrator.transform(train_windows)
        detector.fit(train_X)
        self.integrator = feature_integrator
        self.detector = detector
        self._fitted = True
        return self

    def correlate(
        self,
        windows: list[Window],
        history_windows: list[Window] | None = None,
    ) -> list[IncidentCandidate]:
        if not self._fitted or self.integrator is None or self.detector is None:
            raise ValueError("IncidentCorrelator is not fitted")

        X = self.integrator.transform(windows, history_windows=history_windows)
        labels = self.detector.predict(X)
        scores = self.detector.anomaly_score(X)

        if len(windows) != len(labels) or len(labels) != len(scores):
            raise ValueError("windows, labels and scores have inconsistent lengths")

        for score in scores:
            if not math.isfinite(score):
                raise ValueError(f"non-finite anomaly score: {score}")

        # Validate timezone awareness within every window and across all windows.
        awareness: set[bool] = set()
        for w in windows:
            start_aware = w.start_ts.utcoffset() is not None
            end_aware = w.end_ts.utcoffset() is not None
            if start_aware != end_aware:
                raise ValueError(
                    f"inconsistent timezone awareness in window: "
                    f"start_ts aware={start_aware}, end_ts aware={end_aware}"
                )
            awareness.add(start_aware)
        if len(awareness) > 1:
            raise ValueError(
                "mixed timezone-aware and timezone-naive timestamps across windows"
            )

        anomaly_events: list[AnomalyEvent] = []
        seen_event_ids: dict[str, str] = {}  # event_id -> canonical payload
        for window, label, score in zip(windows, labels, scores, strict=True):
            if not self._is_anomaly(label, score):
                continue
            event_id = _compute_event_id(window, score)
            payload = _canonical_payload(window, score)
            if event_id in seen_event_ids:
                if payload != seen_event_ids[event_id]:
                    raise ValueError(f"inconsistent duplicate event_id: {event_id}")
                continue
            seen_event_ids[event_id] = payload
            anomaly_events.append(
                AnomalyEvent(
                    event_id=event_id,
                    window=window,
                    service=window.key.service,
                    start_ts=window.start_ts,
                    end_ts=window.end_ts,
                    anomaly_score=float(score),
                    is_anomaly=True,
                )
            )

        anomaly_events.sort(key=lambda ev: (ev.start_ts, ev.service, ev.event_id))

        # Batch-level severity context: lower score = higher severity.
        severity_lookup: dict[str, float] = {}
        if anomaly_events:
            event_scores = [ev.anomaly_score for ev in anomaly_events]
            min_score = min(event_scores)
            max_score = max(event_scores)
            if max_score == min_score:
                for ev in anomaly_events:
                    severity_lookup[ev.event_id] = 0.5
            else:
                for ev in anomaly_events:
                    severity_lookup[ev.event_id] = (
                        (max_score - ev.anomaly_score) / (max_score - min_score)
                    )

        return self._group_candidates(anomaly_events, severity_lookup)

    def _is_anomaly(self, label: int, score: float) -> bool:
        if self.anomaly_score_threshold is not None:
            return score <= self.anomaly_score_threshold
        return label == -1

    def _group_candidates(
        self,
        events: list[AnomalyEvent],
        severity_lookup: dict[str, float],
    ) -> list[IncidentCandidate]:
        if not events:
            return []

        n = len(events)
        adjacency: list[set[int]] = [set() for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                si, sj = events[i].service, events[j].service
                if si == sj:
                    continue
                if not self._has_direct_edge(si, sj):
                    continue
                if not self._within_time_window(events[i], events[j]):
                    continue
                adjacency[i].add(j)
                adjacency[j].add(i)

        visited = [False] * n
        candidates: list[IncidentCandidate] = []
        for start in range(n):
            if visited[start]:
                continue
            component: list[int] = []
            queue: deque[int] = deque([start])
            visited[start] = True
            while queue:
                node = queue.popleft()
                component.append(node)
                for neighbor in sorted(adjacency[node]):
                    if not visited[neighbor]:
                        visited[neighbor] = True
                        queue.append(neighbor)

            comp_events = [events[i] for i in component]
            comp_events.sort(
                key=lambda ev: (ev.start_ts, ev.service, ev.event_id)
            )
            incident_id = self._compute_incident_id(comp_events)

            evidence: dict[str, list[Window]] = {}
            for ev in comp_events:
                evidence.setdefault(ev.service, []).append(ev.window)

            affected_services = sorted({ev.service for ev in comp_events})
            candidate_start = min(ev.start_ts for ev in comp_events)
            candidate_end = max(ev.end_ts for ev in comp_events)

            origins = self._find_possible_origins(comp_events)
            confidence = self._compute_confidence(
                comp_events, origins, severity_lookup
            )

            candidates.append(
                IncidentCandidate(
                    incident_id=incident_id,
                    start_ts=candidate_start,
                    end_ts=candidate_end,
                    affected_services=affected_services,
                    anomaly_events=comp_events,
                    possible_originating_services=origins,
                    confidence_score=confidence,
                    evidence=evidence,
                )
            )

        candidates.sort(key=lambda c: c.incident_id)
        return candidates

    def _has_direct_edge(self, service_a: str, service_b: str) -> bool:
        return (
            service_b in self.dependency_graph.get_downstream(service_a)
            or service_a in self.dependency_graph.get_downstream(service_b)
        )

    def _within_time_window(
        self, event_a: AnomalyEvent, event_b: AnomalyEvent
    ) -> bool:
        diff = abs((event_a.start_ts - event_b.start_ts).total_seconds()) / 60.0
        return bool(diff <= self.time_window_minutes)

    def _compute_incident_id(self, events: list[AnomalyEvent]) -> str:
        unique_ids = sorted({ev.event_id for ev in events})
        h = hashlib.sha256("".join(unique_ids).encode("utf-8"))
        return f"inc:{h.hexdigest()[:16]}"

    def _compute_confidence(
        self,
        events: list[AnomalyEvent],
        origins: list[str],
        severity_lookup: dict[str, float],
    ) -> float:
        if not events:
            return 0.0

        # Severity averaged across events in this candidate, relative to batch.
        avg_severity = sum(
            severity_lookup[ev.event_id] for ev in events
        ) / len(events)
        severity = min(max(avg_severity, 0.0), 1.0)

        distinct_services = len({ev.service for ev in events})
        total_services = len(self.dependency_graph.services)
        service_coverage = (
            min(distinct_services / total_services, 1.0)
            if total_services > 0
            else 0.0
        )

        event_count = min(
            len(events) / self.max_events_for_confidence, 1.0
        )

        origin = 1.0 if origins else 0.0

        confidence = (
            0.4 * severity
            + 0.2 * service_coverage
            + 0.2 * event_count
            + 0.2 * origin
        )
        return round(min(max(confidence, 0.0), 1.0), 4)

    def _find_possible_origins(self, events: list[AnomalyEvent]) -> list[str]:
        services = {ev.service for ev in events}
        events_by_service: dict[str, list[AnomalyEvent]] = {}
        for ev in events:
            events_by_service.setdefault(ev.service, []).append(ev)

        origins: list[str] = []
        for s in services:
            downstream = self.dependency_graph.get_downstream(s)
            is_origin = True
            for d in downstream:
                if d not in services:
                    continue
                for ev_s in events_by_service[s]:
                    for ev_d in events_by_service[d]:
                        if self._within_time_window(ev_s, ev_d):
                            is_origin = False
                            break
                    if not is_origin:
                        break
                if not is_origin:
                    break
            if is_origin:
                origins.append(s)

        return sorted(origins)
