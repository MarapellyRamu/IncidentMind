"""Deterministic one-to-one candidate-to-incident matching for Phase 5.

Uses maximum-cardinality bipartite matching via NetworkX, with deterministic
weights for stable tie-breaking. Input order does not affect results.

Why maximum-cardinality matching (not greedy):
  A greedy algorithm can fail to find the maximum matching. Example:
    - Candidate C1 matches incidents I1 and I2
    - Candidate C2 matches only incident I1
  Greedy (sorted by candidate ID): pairs C1→I1 first, then C2 has no
  available incident → 1 match total.
  Maximum-cardinality matching: C1→I2, C2→I1 → 2 matches total.
  NetworkX max_weight_matching(maxcardinality=True) guarantees maximum
  cardinality first, then maximum total weight for tie-breaking.

Tie-breaking determinism:
  Edge weights are powers of 2: weight = 2 ** (total - 1 - idx), where idx
  is the edge's position in the sort-key ordering. Since 2**k > sum(2**j for j < k),
  including an earlier edge always dominates any combination of later edges,
  guaranteeing a unique preferred matching among equal-cardinality solutions.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import networkx as nx

from incidentmind.correlation.incident_correlator import IncidentCandidate
from incidentmind.evaluation.dataset import GroundTruthIncident, _parse_timestamp


@dataclass(frozen=True)
class MatchedPair:
    candidate_id: str
    ground_truth_incident_id: str
    candidate_start: datetime
    candidate_end: datetime
    incident_start: datetime
    incident_end: datetime
    possible_originating_services: list[str]
    root_cause_service: str


@dataclass(frozen=True)
class MatchResult:
    pairs: list[MatchedPair]
    unmatched_candidates: list[IncidentCandidate]
    unmatched_incidents: list[GroundTruthIncident]


def _to_utc_naive(dt: datetime) -> datetime:
    """Normalize a datetime to UTC-naive.

    Timezone-aware datetimes are converted to UTC via astimezone().
    Naive datetimes are returned as-is (interpreted as UTC).
    """
    if dt.tzinfo is not None:
        return dt.astimezone(UTC).replace(tzinfo=None)
    return dt


def _incident_end(incident: GroundTruthIncident) -> datetime:
    start = _to_utc_naive(_parse_timestamp(incident["timestamp"], 0))
    duration = incident.get("duration_minutes", 0)
    return start + timedelta(minutes=duration)


def _windows_overlap(
    a_start: datetime, a_end: datetime, b_start: datetime, b_end: datetime
) -> bool:
    return a_start <= b_end and b_start <= a_end


# Edge record: (candidate_id, incident_id, sort_key, candidate, incident)
# sort_key = (candidate.start_ts_utc, candidate.incident_id,
#             incident.start_ts_utc, incident.incident_id)
_Edge = tuple[str, str, tuple[datetime, str, datetime, str], IncidentCandidate, GroundTruthIncident]


def match_candidates_to_incidents(
    candidates: list[IncidentCandidate],
    incidents: list[GroundTruthIncident],
) -> MatchResult:
    """Maximum-cardinality bipartite matching between candidates and incidents.

    A valid edge requires time-window overlap and at least one shared
    affected service. Among all maximum-cardinality matchings, the one
    preferred by deterministic edge weights is selected.

    Edge weights are powers of 2 based on sort-key rank, guaranteeing a
    unique preferred matching among equal-cardinality solutions.
    Input order of candidates and incidents does not affect the result.

    All timestamps are normalized to UTC-naive before sorting, overlap
    comparison, and matched-pair construction.

    Rejects duplicate candidate IDs and duplicate incident IDs.
    """
    # Reject duplicate candidate IDs
    cand_ids = [c.incident_id for c in candidates]
    if len(cand_ids) != len(set(cand_ids)):
        seen: set[str] = set()
        dups: set[str] = set()
        for cid in cand_ids:
            if cid in seen:
                dups.add(cid)
            else:
                seen.add(cid)
        raise ValueError(f"duplicate candidate IDs: {sorted(dups)}")

    # Reject duplicate ground-truth incident IDs
    inc_ids = [i["incident_id"] for i in incidents]
    if len(inc_ids) != len(set(inc_ids)):
        seen = set()
        dups = set()
        for iid in inc_ids:
            if iid in seen:
                dups.add(iid)
            else:
                seen.add(iid)
        raise ValueError(f"duplicate ground-truth incident IDs: {sorted(dups)}")

    cand_lookup: dict[str, IncidentCandidate] = {c.incident_id: c for c in candidates}
    inc_lookup: dict[str, GroundTruthIncident] = {i["incident_id"]: i for i in incidents}

    # Sort candidates and incidents for deterministic node ordering
    # Candidate timestamps normalized to UTC-naive before sorting
    sorted_cands = sorted(
        candidates,
        key=lambda c: (_to_utc_naive(c.start_ts), c.incident_id),
    )
    sorted_incs = sorted(
        incidents,
        key=lambda i: (_to_utc_naive(_parse_timestamp(i["timestamp"], 0)), i["incident_id"]),
    )

    # Build valid edges with deterministic sort keys
    edges: list[_Edge] = []
    for cand in sorted_cands:
        cand_start_utc = _to_utc_naive(cand.start_ts)
        cand_end_utc = _to_utc_naive(cand.end_ts)
        cand_services = set(cand.affected_services)
        for inc in sorted_incs:
            inc_services = set(inc.get("affected_services", []))
            if not cand_services & inc_services:
                continue
            inc_start_utc = _to_utc_naive(_parse_timestamp(inc["timestamp"], 0))
            inc_end_utc = _incident_end(inc)
            if not _windows_overlap(cand_start_utc, cand_end_utc, inc_start_utc, inc_end_utc):
                continue
            sort_key = (
                cand_start_utc,
                cand.incident_id,
                inc_start_utc,
                inc["incident_id"],
            )
            edges.append((cand.incident_id, inc["incident_id"], sort_key, cand, inc))

    # Stable sort edges by sort_key for deterministic weight assignment
    edges.sort(key=lambda e: e[2])

    # Build bipartite graph with sorted node lists
    B: nx.Graph[Any] = nx.Graph()
    cand_nodes = [f"c:{cand.incident_id}" for cand in sorted_cands]
    inc_nodes = [f"i:{inc['incident_id']}" for inc in sorted_incs]
    B.add_nodes_from(cand_nodes, bipartite=0)
    B.add_nodes_from(inc_nodes, bipartite=1)

    # Assign weights as powers of 2: earlier edges (better sort key) get
    # exponentially higher weight, guaranteeing a unique preferred matching
    total = len(edges)
    for idx, (cand_id, inc_id, _sort_key, _cand, _inc) in enumerate(edges):
        B.add_edge(f"c:{cand_id}", f"i:{inc_id}", weight=2 ** (total - 1 - idx))

    # Maximum weight matching with max cardinality
    matching = nx.algorithms.matching.max_weight_matching(B, maxcardinality=True)

    # Extract matched pairs
    pairs: list[MatchedPair] = []
    matched_cand_ids: set[str] = set()
    matched_inc_ids: set[str] = set()

    for u, v in matching:
        if u.startswith("c:"):
            cand_id = u[2:]
            inc_id = v[2:]
        else:
            cand_id = v[2:]
            inc_id = u[2:]

        cand = cand_lookup[cand_id]
        inc = inc_lookup[inc_id]
        matched_cand_ids.add(cand_id)
        matched_inc_ids.add(inc_id)

        cand_start_utc = _to_utc_naive(cand.start_ts)
        cand_end_utc = _to_utc_naive(cand.end_ts)
        inc_start_utc = _to_utc_naive(_parse_timestamp(inc["timestamp"], 0))

        pairs.append(
            MatchedPair(
                candidate_id=cand_id,
                ground_truth_incident_id=inc_id,
                candidate_start=cand_start_utc,
                candidate_end=cand_end_utc,
                incident_start=inc_start_utc,
                incident_end=_incident_end(inc),
                possible_originating_services=list(cand.possible_originating_services),
                root_cause_service=inc.get("root_cause_service", ""),
            )
        )

    pairs.sort(
        key=lambda p: (
            p.candidate_start,
            p.candidate_id,
            p.incident_start,
            p.ground_truth_incident_id,
        )
    )

    unmatched_candidates = [
        c for c in sorted_cands if c.incident_id not in matched_cand_ids
    ]
    unmatched_incidents = [
        i for i in sorted_incs if i["incident_id"] not in matched_inc_ids
    ]

    return MatchResult(
        pairs=pairs,
        unmatched_candidates=unmatched_candidates,
        unmatched_incidents=unmatched_incidents,
    )
