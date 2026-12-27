# Recovering a split action from a limited event history

## Problem

An operator relaxes a validation rule. A worker stages a batch under the new rule, and the operator restores it before release. Reading the current configuration would hide the decision that admitted the batch. A reviewer needs the version the worker actually read.

The benchmark starts at the release call and asks which events to show the reviewer. A selection succeeds only if it contains every planted event, including the invocations that identify the participants. The main comparison uses a budget of 15 events. On private handoffs, Ollivier–Ricci curvature recovered 65.0% of the episodes. On shared tables it recovered 0.0%. A search that respects storage semantics recovered 54.0% on those same tables.

The [technical note](../paper/provenance-episode-recovery.pdf) gives the study in brief. The [seed-level observations](../results/metrics.csv) record the event IDs behind each decision. Unless specified otherwise, results below refer to Arch-A.

## Mathematical Formulation

### Which history could the release have used?

Start with the last event time of the release call. A predecessor can supply evidence only up to the time it sent the message or wrote the record. For a read at time $t_r$ in call $c$ with deadline $T(c)$, a candidate write at $t_w$ must satisfy

$$
t_w \le t_r \le T(c).
$$

Revisit a call when another path gives it a later deadline. Include the invocation of every reached call. The resulting set of events $E^{\mathrm{cone}}$ admits historical writes even when a newer value displaced them. This distinction matters on a corrected configuration.

For artifact $s$, let $W(s,t)$ contain all writes to $s$ through time $t$. On a mutable artifact with at least one write, select

$$
w^*(s,t)=\arg\max_{w\in W(s,t)}\bigl(\tau(w),\operatorname{id}(w)\bigr).
$$

Here $\tau$ is event time. Higher event IDs break ties. An empty history supplies no writer. An append-only read depends on every entry in $W(s,t)$.

### How does the search rank a handoff?

A directed link between calls represents a message or a write followed by a read. Where several links coincide, retain the latest source, then the earliest compatible destination, then the highest source ID. The search travels backward along these links. Only the geometric scores use the undirected graph.

Projection lets three cooperating calls form a triangle. On the original bipartite call–artifact layer the triangle count is always zero. For adjacent calls $u,v$ with neighbor sets $N(u),N(v)$ and degrees $d_u,d_v$, the Forman scores are

$$
F_1=4-d_u-d_v,\qquad F_2=F_1+3|N(u)\cap N(v)|.
$$

Ollivier–Ricci curvature (ORC) asks how far one must move probability mass to match the neighborhoods. The walk keeps mass $\alpha$ at its starting call and splits the rest evenly among neighbors. An isolated call keeps all its mass. For neighboring calls at distance $d(u,v)=1$, curvature is $\kappa_\alpha(u,v)=1-W_1/d(u,v)$.

Let $x_i$ and $y_j$ index the two neighborhoods including their centers, with respective masses $a_i$ and $b_j$. A transport plan $\Pi$ moves $\Pi_{ij}$ from $x_i$ to $y_j$. Using shortest-path distance $d$, solve

$$
W_1=\min_{\Pi\ge0}\sum_{i,j} d(x_i,y_j)\Pi_{ij},
\qquad \sum_j\Pi_{ij}=a_i,\qquad \sum_i\Pi_{ij}=b_j\quad(j<n).
$$

For $m$ rows and $n$ columns, the last column sums to $\sum_i a_i-\sum_{j<n}b_j=b_n$. Dropping that equality leaves $m+n-1$ independent constraints on $mn$ nonnegative variables. The [oracle tests](../tests/test_curvature_analytical.py) check triangles, stars and barbells at both walk settings.

VersionedHubIDF (Hub-IDF) ranks paths by cumulative cost. An artifact with $q$ active writes at the read time and $r$ reads through the audit horizon contributes

$$
\Delta=\log_2(1+q)+0.15\log_2(1+r)+0.25.
$$

The first term charges for branching. The second discounts heavily read state by raising its cost. The last charges for each step. NaiveLastWriter uses the same priorities but discards all except the latest write, even for a ledger.

## Implementation Details

The [generator](../src/provenance_bench/generator.py) produced 3,600 histories from 200 held-out seeds, 1000 through 1199. Each seed supplied the same background traffic to all architectures. Nine agents in three teams made 54, 57, 60 or 63 background calls, followed by ten additional calls after the trigger. Each of the nine selectors ran on every history, giving 32,400 rows. The unit of inference is the seed.

- M1 carries a value through private artifacts. M2 routes the handoffs through mutable configuration tables. M3 stages a result before a rollback. M4 requires every contributor's ledger entry.
- B1 repeats M1 with authorization. B2 replaces an erroneous value before anyone reads it. Benign rows have no recovery target, so their recovery fields are empty.
- Arch-A shares hubs across teams. Arch-B shards them by team. Arch-C keeps those shards and binds mutable reads to specific versions in the geometric projection. The causal BFS baseline still visits all prior writes.

**Calibration.** The initial pilot missed the shared-table gate. I reduced the M2 sink's local read count by one, keeping the board and configuration inputs mandatory. I froze the generator after the [pilot gates](../results/pilot_summary.json) passed. The held-out file records the final draw in `k_sink`. The results below show both strata so the effect of this choice is visible.

**Accounting.** A traversal emits the sink invocation first. A state handoff contributes the read, the write and the writer's invocation, in that order. A message contributes the message and the sender's invocation. Each event ID costs one slot on first insertion. A prefix may end partway through a handoff. For seed $i$, the selected prefix $E_{\mathrm{ep},i}(B)$ succeeds when it contains the target $E_i^*$.

$$
\operatorname{Recov}(B)=\frac{1}{N}\sum_{i=1}^N\mathbf{1}\{E_i^*\subseteq E_{\mathrm{ep},i}(B)\}.
$$

For $N$ seeds, $B_{90}$ is the first tested budget reaching 90% recovery. The tested budgets are 5, 10, 15, 25, 40 and 60. An unmet threshold is reported as `>60`. Exact cost $B_i^*$ is the length of the first successful prefix in an uncapped traversal. A failed traversal receives the log length and `reachable=0`. A large cost alone cannot distinguish failure from eventual recovery.

**Inference.** The [summary](../results/full_summary.json) uses 95% percentile bootstrap intervals over seeds. The [paired audit](../results/statistical_audit.json) matches observations by seed and uses the same resampled indices for both sides of each comparison. Exact two-sided McNemar tests use only discordant binary outcomes. Wilcoxon signed-rank tests use paired cost or latency differences. The corresponding bootstrap intervals estimate differences of medians. Holm adjustment covers the full family of 17 comparisons.

If every observed outcome agrees, percentile resampling gives a point interval. For example, zero successes in 200 trials gives a 95% Wilson interval from 0.00% to 1.88%. Uniform observations do not establish impossibility. The ledger failure below follows separately from the traversal rule.

## Verified Results

### A private bridge helps at a small budget

At 15 events, ORC recovered 130 of 200 M1 episodes (65.0%, 95% interval 58.5–71.5%). Neither causal BFS nor Hub-IDF recovered a complete chain. Both private handoffs connect neighborhoods with no common neighbor. Their negative curvature brings them forward in the queue. Removing the walk's holding mass raised recovery to 69.0%. The nonlazy walk gained eight seeds and lost none against the default, with Holm-adjusted $p=0.0078125$.

The advantage ended as the budget grew. At 25 events Hub-IDF reached 100.0% and ORC reached 86.5%. Median stopping costs were 19 and 10 events, respectively, but their grid $B_{90}$ values were 25 and 40. For ORC, the exact 90th percentile was 27 events, or 7.48% of the mean log length of 361.16. The [recovery curves](../figures/fig1_motifs_and_curves.pdf) show why the median alone would give a different impression.

The distractor ratio averages the fraction of each selected prefix outside its planted target. At 15 events it was 59.93% for ORC and 69.00% for Hub-IDF. A valid predecessor can still be a distractor under this definition.

### A single extra input decides the shared-table comparison

On M2, Hub-IDF recovered 54.0% (47.0–61.0%). ORC and causal BFS each recovered 0.0%. The final handoff has shared neighbors and positive curvature, so ORC delays it. Against ORC the paired difference was 54.0 percentage points, with Holm-adjusted $p=3.70\times10^{-32}$.

Grouping Hub-IDF by `k_sink` and `b_star` explains the rate. All 108 cases without a local read finished in seven events. With a local read, 48 cases took 16 events and 44 took 19. The local writer and at least two preceding calls enter before the upstream handoff. Their nine events alone leave too little room for the seven target events. Changing the frequency of local reads would change the reported advantage.

### A rollback and an unused mistake require different treatment

Hub-IDF recovered 100.0% on M3. FixedTimeWindow recovered 0.0%. The staged record identifies which version the worker read. On B2 the mistake never supplied a value, yet causal BFS included its write or invocation in 153 of 200 cases (76.5%, 70.5–82.0%). Hub-IDF included neither event in any case.

The [table](../results/table1.tex) reports the fraction of M1 episodes satisfying $E_{\mathrm{ep}}(15)\setminus E^{\mathrm{cone}}\ne\emptyset$ as **Out-of-Cone**. FixedTimeWindow and StaticBackwardBFS both scored 100.0%. The window selected unrelated work at or before the trigger. Static BFS admitted writes later than the reads they purportedly supplied. Every traversal that enforced the cone scored 0.0%.

### The ledger distinguishes a missing entry from a late one

Hub-IDF recovered 100.0% of M4. NaiveLastWriter missed all 200 targets even without a cap. Earlier appends become unreachable when the ledger is treated as mutable. Causal BFS also scored 0.0% at 15 events, yet reached 97.5% at 40. Its median stopping cost was 36 events. With simultaneous sink reads, newer board writes precede the earliest append. Static BFS groups by descending read ID and visits the ledger first.

### Sharding and version binding have different effects

Moving from Arch-A to Arch-B raised M1 betweenness recovery from 0.0% to 100.0%. On M2, median cost fell from 70.5 to 34 events for causal BFS and from 62 to seven for ORC. Sharding removes paths through other teams' hub traffic. The [architecture comparison](../figures/fig3_part3_sharding.pdf) shows the change in both medians and interquartile ranges.

Moving from Arch-B to Arch-C reduced M2 ORC recovery from 100.0% to 75.0%. The paired change was −25.0 percentage points (−31.0 to −19.0), with Holm-adjusted $p=7.11\times10^{-15}$. The earlier handoff lost priority as its curvature became less negative. Binding changes the neighborhood used for scoring. This comparison cannot isolate the contribution of the reader penalty in Hub-IDF.

### Query costs on a single core

Median M1 wall time over 50 timed seeds was 447.489 ms for ORC (interquartile range 339.606–460.184), 2.587 ms for Forman (2.101–2.633) and 0.056 ms for Hub-IDF (0.054–0.060). The [latency plot](../figures/fig2_regime_crossover.pdf) uses a logarithmic axis. ORC solves a transport problem for every edge in the undirected projection before choosing a prefix. Hub-IDF can stop as soon as the prefix fills.

## Limitations

M1 and B1 have identical event histories for each seed. A reviewer would need evidence of authorization to tell them apart. The benchmark measures access to evidence and cannot establish whether a monitor understands the payload.

The generator fixes the order of simultaneous reads and the frequency of hub traffic. The intervals describe variation under those choices. A copied value, an alias or a missing read can remove a dependency from a real log. Symmetrization also makes a shared consumer a shortcut between writers that never communicated. Timings include query preparation and search on prebuilt logs and will vary by host.

I would start an audit with task-scoped state and explicit storage semantics. Where the remaining question is which team supplied a private handoff, a small projected graph is a reasonable place to test curvature.
