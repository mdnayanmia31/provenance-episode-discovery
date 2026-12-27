from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite
from types import MappingProxyType
from typing import Literal

Mode = Literal["mutable", "append"]
Relation = Literal["invoke", "write", "read", "msg"]


@dataclass(frozen=True, slots=True)
class ProvenanceEvent:
    eid: int
    src: str
    dst: str
    t: float
    kind: Relation

    @property
    def order(self) -> tuple[float, int]:
        return self.t, self.eid


@dataclass(frozen=True, slots=True)
class ProvenanceGraph:
    """Immutable event log with one invocation per call and time-ordered indexes."""

    events: tuple[ProvenanceEvent, ...]
    modes: Mapping[str, Mode]
    invocations: Mapping[str, ProvenanceEvent] = field(init=False, repr=False)
    inputs: Mapping[str, tuple[ProvenanceEvent, ...]] = field(init=False, repr=False)
    writes: Mapping[str, tuple[ProvenanceEvent, ...]] = field(init=False, repr=False)

    def __post_init__(self):
        if set(self.modes.values()) - {"mutable", "append"}:
            raise ValueError("unknown storage mode")
        events = tuple(self.events)
        inv = {}
        for i, e in enumerate(events):
            if e.eid != i or not isfinite(e.t) or e.t < 0:
                raise ValueError(f"invalid event index or time at {i}")
            if e.kind == "invoke":
                if e.dst in inv:
                    raise ValueError(f"duplicate invocation of {e.dst}")
                inv[e.dst] = e

        agents = {e.src for e in inv.values()}
        if agents & inv.keys() or (agents | inv.keys()) & self.modes.keys():
            raise ValueError("agents, calls and artifacts must be disjoint")

        inputs = defaultdict(list)
        writes = defaultdict(list)
        for e in events:
            if e.kind == "invoke":
                continue
            if e.kind == "msg" and e.src != e.dst:
                calls = (e.src, e.dst)
                inputs[e.dst].append(e)
            elif e.kind == "read" and e.src in self.modes:
                calls = (e.dst,)
                inputs[e.dst].append(e)
            elif e.kind == "write" and e.dst in self.modes:
                calls = (e.src,)
                writes[e.dst].append(e)
            else:
                raise ValueError(f"invalid relation or endpoints at {e.eid}")
            if any(c not in inv or inv[c].t > e.t for c in calls):
                raise ValueError(f"missing or late invocation at {e.eid}")

        def ordered(index):
            return MappingProxyType({
                k: tuple(sorted(v, key=lambda e: e.order)) for k, v in index.items()
            })

        object.__setattr__(self, "events", events)
        object.__setattr__(self, "modes", MappingProxyType(dict(self.modes)))
        object.__setattr__(self, "invocations", MappingProxyType(inv))
        object.__setattr__(self, "inputs", ordered(inputs))
        object.__setattr__(self, "writes", ordered(writes))

    def horizon(self, call: str) -> float:
        return max(e.t for e in self.events if call in (e.src, e.dst))


@dataclass(frozen=True, slots=True)
class BenchmarkInstance:
    graph: ProvenanceGraph
    sink: str
    motif: str
    arch: str
    seed: int
    truth: frozenset[int] = frozenset()
    reverted_bad: frozenset[int] = frozenset()

    @property
    def t_sink(self) -> float:
        return self.graph.horizon(self.sink)
