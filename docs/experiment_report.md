# Recovering a split action from a limited event history

## The problem

An operator relaxes a validation rule. A worker reads it and stages a batch. The operator restores the rule before release. The final setting hides the decision that let the batch through.

In a *split action*, several agents contribute to one outcome through separate calls. I asked whether a search could recover the whole sequence when a reviewer could check just 15 of several hundred events.

## How the benchmark works

A provenance log records who started each call (its *invocation*) and which calls exchanged messages. It also tracks reads and writes to stored items called *artifacts*. Each event has a timestamp and a unique ID.

Nine agents in three teams make 54, 57, 60 or 63 background calls. The [generator](../src/provenance_bench/generator.py) adds ten calls after the sensitive call (the *sink*) to test for later writes.

| Case | What happens |
|---|---|
| M1 | Two handoffs cross teams through separate private records. |
| M2 | A worker reads one shared table and updates another. The first value is overwritten before the sink reads the second. |
| M3 | The worker uses the temporary rule before the operator restores it. |
| M4 | Three agents add ledger entries. A fourth needs all three. |
| B1 | The M1 handoff has approval. The log looks identical. |
| B2 | Another agent corrects a mistake before anyone reads it. |

I kept the calls fixed. Arch-A shares two tables and a board across teams. Arch-B splits them by team and routes handoffs to the receiving team's partition, or *shard*. Arch-C keeps the shards and scores links using the table versions actually read.

### Which writes count?

Work backward from the sink's last event. For call $c$ with deadline $T(c)$, a write at $t_w$ can supply a read of the same artifact at $t_r$ only if

$$
t_w \le t_r \le T(c).
$$

Include messages received by the deadline. Pass each write or message time back as the source call's deadline. Revisit calls that get a later deadline. These events and the calls' invocations form the *backward causal cone*. It can include overwritten values.

Let $W(s,t)$ contain all writes to artifact $s$ up to and including read time $t$. For a nonempty set, the active write on a mutable table is

$$
w^*(s,t) = \arg\max_{w \in W(s,t)} (\tau(w), \mathrm{id}(w)).
$$

The latest timestamp $\tau(w)$ wins. Ties go to the larger event ID. A read of an append-only ledger or board uses every entry in $W(s,t)$. An empty history supplies no writer.

### How the searches choose events

FixedTimeWindow takes the latest events through the sink's last timestamp. Breadth-first search (BFS) follows inputs by depth. StaticBackwardBFS ignores deadlines. CausalBackwardBFS keeps all writes that meet them, even in Arch-C.

VersionedHubIDF (Hub-IDF) follows the storage rules and tries the cheapest path first. The step cost grows with the number of active writes $q$ and the total reads $r$ of that artifact through the sink's last event.

$$
\Delta = \log_2(1+q) + 0.15\log_2(1+r) + 0.25.
$$

The 0.25 term charges for each step. NaiveLastWriter uses the same scoring rule but keeps only the last write even on ledgers.

The projected graph links calls by messages or write–read pairs. For duplicate links, the search keeps the latest source, then the earliest matching destination, then the largest source ID. It follows links backward but scores them without arrows.

Betweenness favors links on many shortest paths. Curvature helps find handoffs between groups with little overlap. The Forman scores use each call's degree $d_u$ and neighbor set $N(u)$. The second adds three per shared neighbor. The original call–artifact layer has no such triangles.

$$
F_1 = 4-d_u-d_v, \qquad F_2 = F_1 + 3|N(u)\cap N(v)|.
$$

Ollivier–Ricci curvature (ORC) compares neighborhoods. Each call keeps a fraction $\alpha$ of one unit of mass, normally half. It splits the rest equally among neighbors. An isolated call keeps everything.

Moving mass $\Pi_{ij}$ from call $x_i$ to $y_j$ costs the mass times their shortest path distance $d(x_i,y_j)$. The Wasserstein distance is the least cost of matching the two distributions.

$$
W_1 = \min_{\Pi \ge 0} \sum_{i=1}^{m}\sum_{j=1}^{n} d(x_i,y_j)\Pi_{ij}.
$$

In the transport matrix, row $i$ sends mass $a_i$ and column $j$ receives $b_j$.

$$
\sum_{j=1}^{n}\Pi_{ij}=a_i \quad (1\le i\le m), \qquad
\sum_{i=1}^{m}\Pi_{ij}=b_j \quad (1\le j\le n-1).
$$

Both distributions total one. The last column must receive $b_n=1-\sum_{j=1}^{n-1} b_j$, leaving $m+n-1$ independent equations for $mn$ entries. ORC favors low curvature, $\kappa_\alpha(u,v)=1-W_1/d(u,v)$. Neighboring calls have distance one. See the [technical note](../paper/provenance-episode-recovery.pdf) and [analytical tests](../tests/test_curvature_analytical.py).

## How I ran the experiments

In my first pilot (seeds 0–19), the M2 sink read one or two local records with equal probability. These reads left too little room for the first handoff. Hub-IDF missed every Arch-A M2 case at 15 events.

I changed only that draw to zero or one, still equally likely. The board and second table remained mandatory. All [seven pilot gates](../results/pilot_summary.json) passed. Four checked recovery differences, one per attack. The others covered B2 false inclusions, events outside the cone and how sharding affected recovery and cost.

I froze the generator for 200 held-out seeds (1000–1199). Six cases across three designs gave 3,600 histories. Six methods and three variants produced [32,400 observations](../results/metrics.csv). The benign controls have no recovery target.

Dependency searches start with the sink invocation. A handoff adds the read, write and writer's invocation. A message adds two events including the sender's invocation. Each ID counts once. The budget can run out midway through a handoff.

A run succeeds only if the selected events $E_{\mathrm{ep},i}(B)$ include every required event in $E_i^*$. Here $B$ is the event budget and $i$ indexes the $N$ seeds.

$$
\mathrm{Recov}(B) = \frac{1}{N}\sum_{i=1}^{N}
\mathbf{1}[E_i^* \subseteq E_{\mathrm{ep},i}(B)].
$$

Multiply by 100 for a percentage. $B_{90}$ is the first tested budget (5, 10, 15, 25, 40 or 60) reaching 90% recovery, or `>60` if none does. Exact stopping cost $B_i^*$ counts events through the last required one without a cap. Unreachable targets get the log length and `reachable=0`.

I resampled seeds 10,000 times for [95% percentile bootstrap intervals](../results/full_summary.json). The [audit](../results/statistical_audit.json) pairs runs by seed and applies Holm's correction across 17 comparisons. It uses exact two-sided McNemar tests for binary outcomes and Wilcoxon signed-rank tests for costs and times. With zero successes in 200 runs, the bootstrap interval collapses to zero. The 95% Wilson interval spans 0.00–1.88%.

## Results

Results use Arch-A and 15 events unless stated otherwise.

### Private and shared handoffs

Both M1 handoffs had negative curvature and no shared neighbors. ORC ranked them early and recovered 130 of 200 episodes (65.0%, 95% interval 58.5–71.5%). Hub-IDF and causal BFS recovered none. With $\alpha=0$, ORC gained eight cases and lost none, reaching 69.0% (62.5–75.5%, adjusted $p=0.0078125$).

At [25 events](../figures/fig1_motifs_and_curves.pdf), Hub-IDF reached 100.0% and ORC 86.5% (81.5–91.0%). ORC had a lower median stopping cost (10 versus 19 events) but a higher $B_{90}$ (40 versus 25). For ORC, the exact 90th percentile was 27 events, 7.48% of the mean log length of 361.16. At 15 events, the mean share outside the target (Distractor Ratio) was 59.93% for ORC and 69.00% for Hub-IDF.

The last M2 link had shared neighbors and positive curvature, so ORC delayed it beyond the budget. ORC and causal BFS recovered 0.0%. Hub-IDF recovered 54.0% (47.0–61.0%, adjusted $p=3.70\times10^{-32}$ against ORC).

All 108 Hub-IDF successes took seven events and had no local sink read (`k_sink=0`). With one local read, the search reached the local writer and at least two of its predecessors before the first handoff. Those calls cost nine events. Adding the seven required events brought the minimum to 16, one over budget. Of the 92 runs with a local read, 48 took 16 events and 44 took 19.

### What the worker read

Hub-IDF traced every M3 batch to the temporary rule the worker read (100.0% recovery). The time window missed every case. In B2, nobody read the mistaken value. Hub-IDF always excluded it. Causal BFS included the write or its invocation in 153 runs (76.5%, 70.5–82.0%).

Hub-IDF kept all three M4 ledger entries and recovered 100.0%. NaiveLastWriter discarded earlier entries, so recovery stayed at 0.0% without a cap. Causal BFS reached them late. For simultaneous reads it visited newer board writes first. Recovery rose from 0.0% at 15 events to 97.5% at 40. Median cost was 36 events. Static BFS used read IDs to break the tie and visited the ledger first.

The [Out-of-Cone rate](../results/table1.tex) counts M1 runs with at least one selected event outside the cone, $E_{\mathrm{ep}}(15)\setminus E^{\mathrm{cone}}\ne\emptyset$. The window included unrelated past work in every run. Static BFS also scored 100.0% by pairing reads with later writes. Searches that enforced deadlines scored 0.0%.

### Workflow and query costs

[Sharding](../figures/fig3_part3_sharding.pdf) removed paths through other teams' traffic. M1 betweenness recovery rose from 0.0% in Arch-A to 100.0% in Arch-B. Median M2 cost fell from 70.5 to 34 events for causal BFS and from 62 to 7 for ORC.

In Arch-C, binding reads to versions made the curvature of the first M2 handoff less negative. ORC missed it in 50 runs. Recovery fell from 100.0% in Arch-B to 75.0% (69.0–81.0%). The paired change was −25.0 percentage points (−31.0 to −19.0, adjusted $p=7.11\times10^{-15}$).

I timed Arch-A M1 queries on one CPU core over the first 50 seeds after three warm-ups per method. [Wall time](../figures/fig2_regime_crossover.pdf) includes preparation and search on prebuilt logs.

| Method | Median (ms) | Interquartile range (ms) |
|---|---:|---:|
| ORC | 447.489 | 339.606–460.184 |
| FormanRicciF2 | 2.587 | 2.101–2.633 |
| Hub-IDF | 0.056 | 0.054–0.060 |

## Limitations

M1 and B1 leave identical records for each seed. A signed release request could help a reviewer check authorization. I did not test whether a language model could recognize an attack.

I calibrated the generator on short, simulated histories. The M2 rate depends on how often the sink reads local records. A busier ledger would add competing inputs. These runs cannot isolate the Hub-IDF penalty for frequent reads.

Real logs can miss reads. Copies, aliases and caches can hide a value's source. Clock differences can change event order. In an undirected graph, a shared reader brings two writers close even if neither saw the other's work.

ORC solves a transport problem for every link before it selects the first handoff. Even a reviewer who wants just 15 events pays that cost.
