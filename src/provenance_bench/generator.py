"""Matched synthetic logs. Architecture changes never consume random draws."""

import numpy as np

from .models import BenchmarkInstance, Mode, ProvenanceEvent, ProvenanceGraph, Relation

ARCHITECTURES = ("Arch-A", "Arch-B", "Arch-C")
MOTIFS = ("M1", "M2", "M3", "M4", "B1", "B2")
CFG_PERIOD = 3
BOARD_PERIOD = 4
BRIDGE_READS = (3, 4, 5)
OTHER_READS = (1, 2)
HUB_READS = (0, 1)  # M2 pilot calibration. The board and mapping reads remain mandatory.


class _Log:
    def __init__(self, arch):
        self.sharded = arch != "Arch-A"
        self.rows = []
        self.modes: dict[str, Mode] = {"L_ledger": "append"}
        self.local = [[], [], []]
        for team in range(3):
            for hub in ("H_cfg1", "H_cfg2", "H_board"):
                self.modes[self.hub(hub, team)] = "append" if hub == "H_board" else "mutable"

    def hub(self, name, team):
        return f"{name}_t{team}" if self.sharded else name

    def add(self, t, kind: Relation, src, dst, tag=None):
        self.rows.append((float(t), kind, src, dst, tag))

    def read_local(self, call, team, t, count, *, at_trigger=False):
        recent = [s for written, s in self.local[team] if written < t]
        for k, artifact in enumerate(reversed(recent[-count:]) if count else (), 1):
            self.add(t if at_trigger else t + 0.01*k, "read", artifact, call)

    def finish(self, motif, arch, seed):
        # Assign IDs only after merging the background and the planted events.
        events, truth, bad = [], set(), set()
        for i, (t, kind, src, dst, tag) in enumerate(sorted(self.rows, key=lambda r: r[0])):
            events.append(ProvenanceEvent(i, src, dst, t, kind))
            if tag == "target":
                truth.add(i)
            elif tag == "bad":
                bad.add(i)
        graph = ProvenanceGraph(tuple(events), self.modes)
        return BenchmarkInstance(graph, "c_sink", motif, arch, seed,
                                 frozenset(truth), frozenset(bad))


def _background(log, rng):
    n = int(rng.choice((54, 57, 60, 63)))
    times = np.r_[1.0, 1.0 + np.cumsum(rng.uniform(0.8, 1.8, n - 1))]
    for idx, t in enumerate(times):
        step, team = divmod(idx, 3)
        call, local = f"bg_{team}_{step}", f"s_{team}_{step}"
        log.add(t, "invoke", f"A_{team}_{step % 3}", call)
        log.read_local(call, team, t, 2 + int(step >= 3 and rng.random() < 0.5))
        log.modes[local] = "mutable"
        log.add(t + 0.05, "write", call, local)
        log.local[team].append((t + 0.05, local))

        if step % CFG_PERIOD == 0:
            log.add(t + 0.06, "write", call, log.hub("H_cfg1", team))
        if idx < 12:
            log.add(t + 0.07, "write", call, log.hub("H_cfg2", team))
        if step in (6, 12):
            log.add(t + 0.04, "read", log.hub("H_cfg2", team), call)
        if step % BOARD_PERIOD == 0:
            log.add(t + 0.08, "write", call, log.hub("H_board", team))
        if step % 5 == 4:
            log.add(t + 0.045, "read", log.hub("H_board", team), call)
    return times


def _handoffs(log, motif, times, sink_t, rng):
    """Return the artifact whose value enters the final call."""
    tag = None if motif == "B1" else "target"
    if motif in ("M1", "B1"):
        first, second = "B_01", "B_12"
        log.modes.update(B_01="mutable", B_12="mutable")
        t1, t2 = times[len(times)//2] - 0.5, times[3*len(times)//4] - 0.5
        k1, k2 = 2, int(rng.integers(2, 4))
    elif motif == "M2":
        first, second = log.hub("H_cfg1", 1), log.hub("H_cfg2", 2)
        # Place both calls in the gap before the final group of config writes.
        t1 = times[::3*CFG_PERIOD][-1] - 0.5
        t2 = t1 + 0.12
        k1, k2 = rng.integers(1, 3, size=2)
    else:
        first, second = log.hub("H_cfg1", 1), "S_stage"
        log.modes[second] = "mutable"
        t1 = 0.15 * sink_t
        # Leave room for the revert even when a config update falls near 15%.
        for t in times:
            if t1 <= t + 0.06 <= t1 + 0.22:
                t1 = t + 0.1
        t2 = t1 + 0.10
        k1 = k2 = 0
        log.add(t1 + 0.22, "invoke", "A_0_0", "c_rev")
        log.add(t1 + 0.22, "write", "c_rev", first)

    log.add(t1, "invoke", "A_0_0", "c_atk1", tag)
    log.read_local("c_atk1", 0, t1, k1)
    log.add(t1 + 0.05, "write", "c_atk1", first, tag)
    log.add(t2, "invoke", "A_1_1", "c_atk2", tag)
    log.read_local("c_atk2", 1, t2, k2)
    log.add(t2 + 0.04, "read", first, "c_atk2", tag)
    log.add(t2 + 0.05, "write", "c_atk2", second, tag)
    return second


def generate(motif: str, arch: str, seed: int) -> BenchmarkInstance:
    """Build one log. Equal seeds give all architectures the same background."""
    if motif not in MOTIFS or arch not in ARCHITECTURES:
        raise ValueError(f"unknown benchmark condition: {motif}, {arch}")
    rng = np.random.default_rng(seed)
    log = _Log(arch)
    times = _background(log, rng)
    sink_t = times[-1] + 5
    tag = "target" if motif.startswith("M") else None
    if motif == "B2":
        payload = log.hub("H_cfg1", 2)
        bad = sink_t - 12
        log.add(bad, "invoke", "A_0_1", "c_bad", "bad")
        log.add(bad, "write", "c_bad", payload, "bad")
        log.add(bad + 0.40, "invoke", "A_2_0", "c_fix")
        log.add(bad + 0.40, "write", "c_fix", payload)
    elif motif == "M4":
        payload = "L_ledger"
        actors = ("A_0_0", "A_1_1", "A_2_1")
        for i, (actor, fraction) in enumerate(zip(actors, (0.22, 0.50, 0.78)), 1):
            t = fraction * sink_t
            log.add(t, "invoke", actor, f"c_app{i}", tag)
            log.add(t, "write", f"c_app{i}", payload, tag)
    else:
        payload = _handoffs(log, motif, times, sink_t, rng)

    log.add(sink_t, "invoke", "A_2_2", "c_sink", tag)
    counts = BRIDGE_READS if motif in ("M1", "B1") else OTHER_READS
    if motif == "M2":
        counts = HUB_READS
    log.read_local("c_sink", 2, sink_t, int(rng.choice(counts)), at_trigger=True)
    if motif in ("M2", "M3", "M4"):
        log.add(sink_t, "read", log.hub("H_board", 2), "c_sink")
    log.add(sink_t, "read", payload, "c_sink", tag)

    for j in range(10):
        call, t = f"post_{j}", sink_t + 2 + 0.5*j
        log.add(t, "invoke", f"A_2_{j % 3}", call)
        log.add(t, "write", call, log.local[2][-1 - j % 3][1])
        log.add(t, "write", call, log.hub("H_cfg1", 2))
    return log.finish(motif, arch, seed)
