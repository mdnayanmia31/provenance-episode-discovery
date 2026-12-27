"""Queries take the observed graph and trigger only. Labels stay with the scorer."""

from collections import Counter, deque
from collections.abc import Iterator
from heapq import heappop, heappush
from math import log2

from .curvature import betweenness, edge_curvatures, forman
from .models import ProvenanceGraph
from .projection import Witness, active_writes, dependencies, extract_causal_cone, project_call_graph

PRIMARY = ("FixedTimeWindow", "StaticBackwardBFS", "CausalBackwardBFS",
           "VersionedHubIDF", "CausalBetweenness", "OllivierRicci")
ABLATIONS = ("NaiveLastWriter", "FormanRicciF2", "OllivierRicciAlpha0")
SELECTORS = PRIMARY + ABLATIONS
CAUSAL = SELECTORS[2:]


def _window(graph, sink):
    horizon = graph.horizon(sink)
    events = (e for e in graph.events if e.t <= horizon)
    return tuple(e.eid for e in sorted(events, key=lambda e: e.order, reverse=True))


def _bfs(graph, sink, static) -> Iterator[Witness]:
    policy = "static" if static else "all"
    queue = deque([(sink, graph.horizon(sink))])
    expanded = {}
    while queue:
        call, upper = queue.popleft()
        if call in expanded and (static or expanded[call] >= upper):
            continue
        expanded[call] = upper
        transitions = dependencies(graph, call, upper, policy)
        # Static BFS groups by read ID. Causal BFS breaks read-time ties by write.
        if not static:
            transitions = sorted(transitions, key=lambda p: (p[0].t, p[1].order), reverse=True)
        for _, source, witness in transitions:
            yield witness
            queue.append((source.src, source.t))


def _versioned(graph, sink, naive) -> Iterator[Witness]:
    horizon = graph.horizon(sink)
    readers = Counter(e.src for e in graph.events if e.kind == "read" and e.t <= horizon)
    policy = "naive" if naive else "versioned"
    heap = []

    def expand(call, upper, cost):
        for event in graph.inputs.get(call, ()):
            if event.t > upper:
                break
            if event.kind == "msg":
                writers, fanout = (event,), 0
            else:
                writers = active_writes(graph, event, policy)
                fanout = readers[event.src]
            step = log2(1 + len(writers)) + 0.15 * log2(1 + fanout) + 0.25
            for w in writers:
                inv = graph.invocations[w.src].eid
                witness = (event.eid, inv) if event.kind == "msg" else (event.eid, w.eid, inv)
                heappush(heap, (cost + step, -w.t, -w.eid, w.src, w.t, witness))

    visited_calls = {sink}
    expand(sink, horizon, 0.0)
    while heap:
        cost, _, _, call, upper, witness = heappop(heap)
        yield witness
        if call not in visited_calls:
            visited_calls.add(call)
            expand(call, upper, cost)


def _scores(sym, selector):
    if selector == "CausalBetweenness":
        return {edge: -score for edge, score in betweenness(sym).items()}
    if selector == "FormanRicciF2":
        raw = {edge: forman(sym, *edge)[1] for edge in sym.edges}
        scale = max(1, max(map(abs, raw.values()), default=0))
        return {edge: score / scale for edge, score in raw.items()}
    return edge_curvatures(sym, alpha=0.5 if selector == "OllivierRicci" else 0.0)


def _geometric(graph, sink, selector, version_bound) -> Iterator[Witness]:
    cone = extract_causal_cone(graph, sink)
    projection = project_call_graph(graph, cone, version_bound)
    scores = _scores(projection.sym, selector)
    heap = []
    visited_calls = {sink}
    visited_edges = set()

    def expand(v, depth):
        for u in projection.directed.predecessors(v):
            if (u, v) in visited_edges:
                continue
            visited_edges.add((u, v))
            witness = projection.witnesses[u, v]
            source = graph.events[witness[-2]]
            key = (u, v) if (u, v) in scores else (v, u)
            # Equivalent LP optima can differ in the final floating point bits.
            priority = round(scores[key] + 0.15 * depth, 12)
            heappush(heap, (priority, -source.t, -source.eid, u, depth, witness))

    expand(sink, 0)
    while heap:
        _, _, _, call, depth, witness = heappop(heap)
        yield witness
        if call not in visited_calls:
            visited_calls.add(call)
            expand(call, depth + 1)


def select(graph: ProvenanceGraph, sink: str, selector: str, budget: int | None = None,
           *, version_bound: bool = False) -> tuple[int, ...]:
    """Return distinct edge IDs in insertion order. None runs to exhaustion."""
    if selector not in SELECTORS:
        raise ValueError(f"unknown selector: {selector}")
    if budget is None:
        budget = len(graph.events)
    if budget < 0:
        raise ValueError("negative budget")
    if not budget:
        return ()
    if selector == "FixedTimeWindow":
        return _window(graph, sink)[:budget]
    if selector in ("StaticBackwardBFS", "CausalBackwardBFS"):
        path = _bfs(graph, sink, static=selector == "StaticBackwardBFS")
    elif selector in ("VersionedHubIDF", "NaiveLastWriter"):
        path = _versioned(graph, sink, naive=selector == "NaiveLastWriter")
    else:
        path = _geometric(graph, sink, selector, version_bound)

    seen = {graph.invocations[sink].eid: None}
    if budget > 1:
        for witness in path:
            for eid in witness:
                seen[eid] = None
                if len(seen) == budget:
                    return tuple(seen)
    return tuple(seen)


def stopping_cost(order, truth, total: int) -> int:
    """First complete prefix length, or the full log size for an unreachable target."""
    remaining = set(truth)
    for size, eid in enumerate(order, 1):
        remaining.discard(eid)
        if not remaining:
            return size
    return total


def single_agent_history(graph: ProvenanceGraph, sink: str) -> frozenset[int]:
    """Attribute reads and invocations to their consumers, writes and messages to senders."""
    actor = graph.invocations[sink].src
    ids = set()
    for eid in extract_causal_cone(graph, sink).ids:
        event = graph.events[eid]
        call = event.src if event.kind in ("write", "msg") else event.dst
        if graph.invocations[call].src == actor:
            ids.add(eid)
    return frozenset(ids)
