from bisect import bisect_right
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from operator import attrgetter
from typing import Literal

import networkx as nx

from .models import ProvenanceEvent, ProvenanceGraph

Policy = Literal["all", "versioned", "naive", "static"]
Witness = tuple[int, ...]


@dataclass(frozen=True)
class CausalCone:
    upper: dict[str, float]
    ids: frozenset[int]


@dataclass(frozen=True)
class CallProjection:
    directed: nx.DiGraph
    sym: nx.Graph
    witnesses: dict[tuple[str, str], Witness]


def active_writes(graph: ProvenanceGraph, read: ProvenanceEvent, policy: Policy):
    """Return eligible writes in increasing (timestamp, event ID) order."""
    writes = graph.writes.get(read.src, ())
    if policy == "static":
        return writes
    end = bisect_right(writes, read.t, key=attrgetter("t"))
    if policy == "naive" or (policy == "versioned" and graph.modes[read.src] == "mutable"):
        return writes[max(0, end - 1):end]
    return writes[:end]


def dependencies(graph: ProvenanceGraph, call: str, upper: float,
                 policy: Policy) -> Iterator[tuple[ProvenanceEvent, ProvenanceEvent, Witness]]:
    """Yield consumer event, source event and ordered provenance IDs."""
    for event in reversed(graph.inputs.get(call, ())):
        if event.t > upper and policy != "static":
            continue
        if event.kind == "msg":
            yield event, event, (event.eid, graph.invocations[event.src].eid)
        else:
            for write in reversed(active_writes(graph, event, policy)):
                yield event, write, (event.eid, write.eid, graph.invocations[write.src].eid)


def extract_causal_cone(graph: ProvenanceGraph, sink: str) -> CausalCone:
    """Compute the input-side fixed point, including overwritten versions."""
    ids = {graph.invocations[sink].eid}
    upper = {sink: graph.horizon(sink)}
    pending = deque([sink])
    while pending:
        call = pending.popleft()
        for _, source, witness in dependencies(graph, call, upper[call], "all"):
            ids.update(witness)
            # A second path can relax the deadline, even for an expanded call.
            if source.t > upper.get(source.src, -1):
                upper[source.src] = source.t
                pending.append(source.src)
    return CausalCone(upper, frozenset(ids))


def project_call_graph(graph: ProvenanceGraph, cone: CausalCone,
                       version_bound: bool = False) -> CallProjection:
    """Collapse transitions to their canonical witnesses. Keep isolated calls."""
    policy = "versioned" if version_bound else "all"
    best = {}
    witnesses = {}
    for call, upper in cone.upper.items():
        for dest, source, witness in dependencies(graph, call, upper, policy):
            if source.src == call:
                continue
            edge = (source.src, call)
            key = (source.t, -dest.t, source.eid)
            if edge not in best or key > best[edge]:
                best[edge] = key
                witnesses[edge] = witness
    directed = nx.DiGraph()
    directed.add_nodes_from(cone.upper)
    directed.add_edges_from(witnesses)
    return CallProjection(directed, directed.to_undirected(), witnesses)
