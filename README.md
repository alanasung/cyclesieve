# cyclesieve

Time-respecting motif counts as a cheap alternative to deeper GNN message passing for detecting
money-laundering patterns in transaction graphs.

**All data in this repository is synthetic.** It comes from two seeded generators
(`cyclesieve/generator.py` and `cyclesieve/adversarial.py`). No real transactions and no
login-gated dataset are used.

## Problem

Laundering often appears as a temporal shape: money leaves an account and returns through a chain
of accounts within days, or splits across intermediaries and recombines. A message-passing GNN
needs roughly one layer per hop to see such a shape, and standard mean aggregation does not track
whether a path closes or whether its timestamps are ordered. This project asks whether counting
those shapes directly, in a fast preprocessing step, gives a small model the same evidence.

## Approach

**Kernel (`cpp/src`, C++17, `std::thread`).** For every edge and node, within a time window, it counts:

- simple temporal cycles of length 2 to 6 with strictly increasing timestamps
- fan-out and fan-in over distinct counterparties
- forward and backward pass-through
- scatter-gather legs

Exact definitions are at the top of `cpp/src/motifs.hpp`. The main engineering choices:

- Time-sorted CSR in structure-of-arrays form, so binary searches touch only the time array.
- Each cycle is enumerated once, from its earliest edge.
- A bounded backward sweep from each anchor labels the latest feasible departure per node and hop
  budget. The forward search follows only edges that can still close the cycle.
- A bitset of nodes that survive in/out-degree trimming rejects anchors early.
- Degree-ordered node relabeling packs hubs into adjacent cache lines.
- Dynamic chunking over a shared atomic cursor balances load; sliding windows replace hash maps.

Python talks to the kernel through a documented binary file format (`cpp/src/binary_io.hpp`).

**Data.** Eight illicit typologies inspired by the public AMLSim and IBM AML descriptions: fan-out,
fan-in, cycle, scatter-gather, gather-scatter, bipartite, stack, chain. Legitimate traffic contains
look-alikes (payroll, savings rings, treasury sweeps, payment settlement, remittance agents).

**Second generator.** Because one author designed both the planted typologies and the motif
features, `cyclesieve/adversarial.py` re-specifies the illicit part as a money-movement process
instead of shapes: layering through 2 to 6 hops with random splits and a final merge, round trips
back to the origin, and structuring through sub-threshold deposits of which only some reach the
collector. Hops wait a heavy-tailed delay (median 0.8 days, so many operations outlast the 3-day
window), a quarter of hops forward before the funds arrive, a fifth of legs are off-ledger and
missing from the graph, the next account is an existing counterparty of the sender with probability
0.5, there is no mule pool, and payment formats and hours follow the legitimate distribution.
Legitimate traffic is unchanged: for a given seed, both generators produce the same legitimate
transactions (sender, receiver, time, amount), so only the illicit specification differs.
The public IBM AML data (CDLA-Sharing-1.0) was considered first and not used: the download is
behind a Kaggle login or an interactive Box folder, and its smallest transaction file holds about
5 million rows, which is past this project's disk budget.

**Evaluation.** Expanding temporal splits: each split's graph contains only edges up to its cutoff,
and scalers are fit on training data alone. Models are (a) tabular MLP, (b) a directed GraphSAGE
written directly in PyTorch, (c) tabular + motifs, (d) GraphSAGE + motifs, plus a 4-layer GraphSAGE
without motifs to test the depth question. Each seed generates a new world.

## How to run

Requires `clang++` or `g++`, `make`, and Python 3.14 (CPU only). Dependencies install into `.venv`.

```sh
make test       # C++ oracle tests (also under ASan/UBSan and TSan) and Python tests
make smoke      # small end-to-end run, writes results/smoke/
make reproduce  # tests, benchmarks, detection study; rewrites results/ and the tables below
```

The pipeline's own timer recorded 13.8 minutes for benchmarks and detection in the committed run
(see the end of the results). End-to-end wall time for `make reproduce` was not measured cleanly in
this round because the laptop slept during the run; the previous round, without the adversarial
study and the ablation, took 545 seconds from a clean checkout including environment setup. It needs
about 1 GB of free disk space.

## Results

Tables between the markers are generated from `results/results.json` by `cyclesieve/report.py`.

<!-- BEGIN GENERATED RESULTS -->

### Kernel performance

Measured on Apple M4 (4 performance + 6 efficiency cores, 32.0 GiB RAM, 128-byte cache lines), macOS-15.7.9-arm64-arm-64bit-Mach-O, Apple clang version 14.0.3 (clang-1403.0.22.14.1), `-std=c++17 -O3 -DNDEBUG -pthread`, Python 3.14.6. 1-minute load average was 3.2 at the start of the benchmarks and 13.9 at the end.

**Single-thread comparison** (all motif families; times exclude file loading; kernel time includes building the CSR).

| Baseline | Edges | Baseline time | Kernel time (1 thread) | Speedup | Baseline peak RSS | Kernel peak RSS | Identical output |
|---|---|---|---|---|---|---|---|
| NetworkX (Python) | 27,201 | 2.26 s | 0.0060 s | 378x | 66 MiB | 9 MiB | yes |
| Naive C++ (sparse, 80,000 accounts) | 1,087,507 | 2.38 s | 0.380 s | 6.3x | 187 MiB | 236 MiB | yes |
| Naive C++ (dense, 15,000 accounts) | 1,087,910 | 42.31 s | 1.082 s | 39.1x | 183 MiB | 226 MiB | yes |

**Where the speedup comes from** (one thread, median of 3 runs, same worlds as the naive comparison).

| Cumulative optimization | Cycle stage, sparse | Cycle stage, dense | All motifs, sparse | All motifs, dense |
|---|---|---|---|---|
| no optimizations | 0.072 s | 2.063 s | 0.303 s | 9.329 s |
| + time-window binary search | 0.086 s | 1.533 s | 0.337 s | 2.123 s |
| + backward pruning and trim | 0.080 s | 0.892 s | 0.392 s | 1.520 s |
| + degree-ordered layout (full kernel) | 0.078 s | 0.731 s | 0.377 s | 1.247 s |

**Strong scaling** on 4,357,358 edges and 60,000 accounts (fastest of 3 runs; serial CSR build of 0.12 s excluded from count time).

| Threads | Count time (fastest run) | Speedup | Efficiency | Edges/s | Peak RSS |
|---|---|---|---|---|---|
| 1 | 15.41 s | 1.00x | 100% | 0.28 M | 954 MiB |
| 2 | 10.57 s | 1.46x | 73% | 0.41 M | 971 MiB |
| 4 | 4.35 s | 3.54x | 89% | 1.00 M | 965 MiB |
| 6 | 3.39 s | 4.54x | 76% | 1.28 M | 972 MiB |
| 8 | 3.17 s | 4.86x | 61% | 1.38 M | 978 MiB |
| 10 | 4.29 s | 3.59x | 36% | 1.02 M | 977 MiB |

![Strong scaling](results/strong_scaling.svg)

### Detection on planted typologies

Synthetic data only. 5 independently generated worlds (one per seed), on average 163,284 edges with 0.48% illicit; the test period holds 160 illicit edges on average, so a random ranking scores AUPRC 0.0049. Intervals are 95% Student-t over seeds. F1 uses the threshold that reaches precision 0.50 on validation. Motif extraction for all three snapshots took 0.06 s per world on 4 threads, not included in training time.

**Detection on the test period.**

| Model | AUPRC | F1 at precision target | Test precision | Test recall | Training time (s) |
|---|---|---|---|---|---|
| (a) Tabular, basic features | 0.207 ± 0.073 | 0.198 ± 0.087 | 0.449 ± 0.149 | 0.128 ± 0.060 | 1.2 ± 1.4 |
| (b) GraphSAGE, 2 layers | 0.353 ± 0.073 | 0.346 ± 0.100 | 0.544 ± 0.119 | 0.266 ± 0.100 | 8.8 ± 4.0 |
| (c) Tabular + motifs | 0.623 ± 0.047 | 0.585 ± 0.042 | 0.626 ± 0.101 | 0.562 ± 0.098 | 1.1 ± 1.2 |
| (d) GraphSAGE + motifs | 0.666 ± 0.032 | 0.633 ± 0.048 | 0.754 ± 0.027 | 0.547 ± 0.066 | 8.0 ± 3.1 |
| GraphSAGE, 4 layers, no motifs | 0.356 ± 0.064 | 0.357 ± 0.087 | 0.532 ± 0.127 | 0.282 ± 0.096 | 17.7 ± 9.3 |

**Paired differences within each seed.**

| Comparison | Metric | Mean difference | Interval excludes 0 |
|---|---|---|---|
| tabular+motifs minus tabular | AUPRC | +0.416 ± 0.093 | yes |
| tabular+motifs minus tabular | F1 | +0.387 ± 0.098 | yes |
| gnn+motifs minus gnn | AUPRC | +0.314 ± 0.048 | yes |
| gnn+motifs minus gnn | F1 | +0.287 ± 0.058 | yes |
| gnn minus tabular | AUPRC | +0.146 ± 0.133 | yes |
| gnn minus tabular | F1 | +0.148 ± 0.142 | yes |
| gnn_deep minus gnn | AUPRC | +0.003 ± 0.018 | no |
| gnn_deep minus gnn | F1 | +0.011 ± 0.021 | no |
| gnn+motifs minus gnn_deep | AUPRC | +0.311 ± 0.045 | yes |
| gnn+motifs minus gnn_deep | F1 | +0.276 ± 0.048 | yes |
| tabular+motifs minus gnn | AUPRC | +0.270 ± 0.071 | yes |
| tabular+motifs minus gnn | F1 | +0.239 ± 0.092 | yes |

**AUPRC by typology** (each typology against legitimate traffic).

| Typology | (a) Tabular, basic features | (c) Tabular + motifs | (b) GraphSAGE, 2 layers | (d) GraphSAGE + motifs |
|---|---|---|---|---|
| bipartite | 0.09 ± 0.15 | 0.31 ± 0.18 | 0.24 ± 0.15 | 0.48 ± 0.33 |
| chain | 0.14 ± 0.25 | 0.16 ± 0.18 | 0.16 ± 0.22 | 0.27 ± 0.28 |
| cycle | 0.21 ± 0.13 | 0.35 ± 0.06 | 0.29 ± 0.24 | 0.28 ± 0.17 |
| fan_in | 0.12 ± 0.19 | 0.20 ± 0.29 | 0.09 ± 0.15 | 0.21 ± 0.20 |
| fan_out | 0.01 ± 0.01 | 0.09 ± 0.09 | 0.06 ± 0.10 | 0.16 ± 0.18 |
| gather_scatter | 0.05 ± 0.06 | 0.28 ± 0.19 | 0.31 ± 0.39 | 0.59 ± 0.30 |
| scatter_gather | 0.04 ± 0.04 | 0.90 ± 0.11 | 0.05 ± 0.04 | 0.93 ± 0.07 |
| stack | 0.05 ± 0.11 | 0.54 ± 0.17 | 0.05 ± 0.08 | 0.50 ± 0.28 |

**Held-out typology.** Edges of the typology are removed from the training loss and from validation model selection. AUPRC ranks that typology against legitimate test traffic.

| Held-out typology | (a) Tabular | (c) Tabular + motifs | (b) GraphSAGE | (d) GraphSAGE + motifs |
|---|---|---|---|---|
| cycle | 0.159 ± 0.095 | 0.071 ± 0.159 | 0.249 ± 0.213 | 0.069 ± 0.094 |
| scatter_gather | 0.035 ± 0.039 | 0.830 ± 0.154 | 0.053 ± 0.039 | 0.856 ± 0.107 |

| Held-out typology | Comparison | AUPRC difference | Interval excludes 0 |
|---|---|---|---|
| cycle | tabular+motifs minus tabular | -0.088 ± 0.151 | no |
| cycle | gnn+motifs minus gnn | -0.179 ± 0.152 | yes |
| scatter_gather | tabular+motifs minus tabular | +0.795 ± 0.137 | yes |
| scatter_gather | gnn+motifs minus gnn | +0.803 ± 0.100 | yes |

Training edges lying on at least one temporal cycle, pooled over seeds: 39,845. Labeled illicit: 225 (0.6%). With the cycle typology held out: 0 (0.0%).

**Held-out cycle ablation.** Every variant is trained with the cycle typology held out and scored on it as above; differences are paired within seed against the same model family without motifs. "Legitimate cycle edges unlabeled" also removes legitimate training and validation edges that lie on a temporal cycle from the loss and from model selection.

| Variant | AUPRC | Minus no-motif model | Interval excludes 0 |
|---|---|---|---|
| tabular+motifs | 0.071 ± 0.159 | -0.088 ± 0.151 | no |
| tabular+motifs without cycle columns | 0.188 ± 0.114 | +0.029 ± 0.091 | no |
| tabular+cycle columns only | 0.039 ± 0.100 | -0.120 ± 0.099 | yes |
| tabular+motifs, legitimate cycle edges unlabeled | 0.533 ± 0.174 | +0.373 ± 0.238 | yes |
| gnn+motifs | 0.069 ± 0.094 | -0.179 ± 0.152 | yes |
| gnn+motifs without cycle columns | 0.205 ± 0.129 | -0.044 ± 0.113 | no |
| gnn+cycle columns only | 0.112 ± 0.174 | -0.137 ± 0.161 | no |
| gnn+motifs, legitimate cycle edges unlabeled | 0.166 ± 0.210 | -0.083 ± 0.082 | yes |

### Detection on the adversarial generator

Same seeds, world sizes, legitimate traffic, splits and training as above. The illicit edges come from `cyclesieve/adversarial.py`: a hop-by-hop money-movement process with heavy-tailed delays, forwarding before receipt, off-ledger legs and reuse of existing relationships, specified without reference to the motif definitions.

Synthetic data only. 5 independently generated worlds (one per seed), on average 163,252 edges with 0.46% illicit; the test period holds 169 illicit edges on average, so a random ranking scores AUPRC 0.0052. Intervals are 95% Student-t over seeds. F1 uses the threshold that reaches precision 0.50 on validation. Motif extraction for all three snapshots took 0.03 s per world on 4 threads, not included in training time.

**Detection on the test period.**

| Model | AUPRC | F1 at precision target | Test precision | Test recall | Training time (s) |
|---|---|---|---|---|---|
| (a) Tabular, basic features | 0.273 ± 0.066 | 0.337 ± 0.092 | 0.568 ± 0.086 | 0.248 ± 0.102 | 0.5 ± 0.2 |
| (b) GraphSAGE, 2 layers | 0.226 ± 0.117 | 0.199 ± 0.139 | 0.642 ± 0.177 | 0.123 ± 0.094 | 5.6 ± 0.5 |
| (c) Tabular + motifs | 0.328 ± 0.170 | 0.351 ± 0.139 | 0.590 ± 0.250 | 0.256 ± 0.112 | 0.5 ± 0.2 |
| (d) GraphSAGE + motifs | 0.286 ± 0.145 | 0.168 ± 0.207 | 0.337 ± 0.444 | 0.114 ± 0.140 | 5.7 ± 1.0 |
| GraphSAGE, 4 layers, no motifs | 0.231 ± 0.109 | 0.167 ± 0.153 | 0.551 ± 0.403 | 0.103 ± 0.099 | 10.7 ± 1.7 |

**Paired differences within each seed.**

| Comparison | Metric | Mean difference | Interval excludes 0 |
|---|---|---|---|
| tabular+motifs minus tabular | AUPRC | +0.055 ± 0.113 | no |
| tabular+motifs minus tabular | F1 | +0.015 ± 0.105 | no |
| gnn+motifs minus gnn | AUPRC | +0.060 ± 0.084 | no |
| gnn+motifs minus gnn | F1 | -0.030 ± 0.097 | no |
| gnn minus tabular | AUPRC | -0.047 ± 0.100 | no |
| gnn minus tabular | F1 | -0.138 ± 0.180 | no |
| gnn_deep minus gnn | AUPRC | +0.006 ± 0.019 | no |
| gnn_deep minus gnn | F1 | -0.031 ± 0.038 | no |
| gnn+motifs minus gnn_deep | AUPRC | +0.055 ± 0.075 | no |
| gnn+motifs minus gnn_deep | F1 | +0.001 ± 0.073 | no |
| tabular+motifs minus gnn | AUPRC | +0.102 ± 0.132 | no |
| tabular+motifs minus gnn | F1 | +0.152 ± 0.191 | no |

**AUPRC by typology** (each typology against legitimate traffic).

| Typology | (a) Tabular, basic features | (c) Tabular + motifs | (b) GraphSAGE, 2 layers | (d) GraphSAGE + motifs |
|---|---|---|---|---|
| layering | 0.03 ± 0.02 | 0.05 ± 0.09 | 0.03 ± 0.04 | 0.04 ± 0.03 |
| round_trip | 0.03 ± 0.05 | 0.09 ± 0.13 | 0.02 ± 0.02 | 0.09 ± 0.12 |
| structuring | 0.52 ± 0.06 | 0.52 ± 0.26 | 0.35 ± 0.18 | 0.41 ± 0.25 |

**How often illicit edges match a counted motif** (training snapshots, pooled over seeds; scatter-gather means a nonzero sg_scatter or sg_gather count).

| Generator | Illicit edges | Illicit on a cycle | Illicit in scatter-gather | Legitimate on a cycle | Legitimate in scatter-gather |
|---|---|---|---|---|---|
| planted (generator.py) | 2,470 | 9.1% | 23.0% | 8.1% | 0.4% |
| adversarial (adversarial.py) | 2,304 | 6.2% | 13.5% | 8.1% | 0.4% |

Complete pipeline wall time for this run: 13.8 minutes (benchmarks and detection; excludes environment setup, compilation and tests).

<!-- END GENERATED RESULTS -->

## Analysis

Numbers below refer to the committed `results/results.json`. Timings change between runs. Detection
results are seeded: tabular AUPRC matched the previous round to three decimals, and GraphSAGE AUPRC
moved by at most 0.006 between two runs of this round (multithreaded training is not bit-reproducible).

**On the planted generator, motif features helped, mostly not through cycles.** Adding motifs raised
AUPRC by 0.416 ± 0.093 for the tabular model and 0.314 ± 0.048 for GraphSAGE. By typology, the largest
gain is scatter-gather (tabular 0.04 to 0.90). Cycle detection improved far less (tabular 0.21 to
0.35, GraphSAGE 0.29 to 0.28, with overlapping intervals). Cycles are weak evidence in this data: of
39,845 training edges on a temporal cycle, 0.6% are illicit, because savings rings, treasury sweeps
and ordinary replies also form cycles.

**On the adversarial generator, the motif gain mostly disappears.** With the illicit patterns
re-specified as a noisy money-movement process, motifs changed AUPRC by +0.055 ± 0.113 (tabular) and
+0.060 ± 0.084 (GraphSAGE); neither interval excludes zero, against +0.416 and +0.314 on the planted
data. Fewer illicit edges match a counted shape (6.2% on a cycle and 13.5% in a scatter-gather,
against 9.1% and 23.0% for the planted generator), while legitimate traffic is identical. Layering
and round trips were close to undetectable by every model (AUPRC 0.02 to 0.09). Structuring was the
easiest typology (0.52 for the tabular model without motifs), probably because its sub-threshold
amounts are visible to the basic features. GraphSAGE did not beat the tabular model here
(-0.047 ± 0.100). The planted-data gains therefore depend on illicit flows having the exact shapes the
kernel counts; this study cannot say how large the gain would be on real data.

**Depth did not substitute for motifs.** Going from 2 to 4 GraphSAGE layers changed AUPRC by
0.003 ± 0.018 on the planted data and 0.006 ± 0.019 on the adversarial data, and roughly doubled
training time. Motif extraction took 0.06 s per world.

**Why motifs hurt on a held-out cycle typology.** With cycles held out, motifs lowered GraphSAGE AUPRC
by 0.179 ± 0.152 (tabular: 0.088 ± 0.151, not distinguishable from zero). The hypothesis was that
once the cycle typology is masked, every labeled training edge on a cycle is legitimate (0 of 39,845),
so models learn that cycle counts indicate innocence. The ablation table tests this two ways:

- *Which columns carry the harm.* Removing only the cycle columns removed the drop for both models
  (tabular +0.029 ± 0.091, GraphSAGE -0.044 ± 0.113 relative to no motifs). Cycle columns alone
  reproduced it for the tabular model (-0.120 ± 0.099); for GraphSAGE the cycle-only drop
  (-0.137 ± 0.161) is similar in size but its interval includes zero.
- *Whether the labels cause it.* Keeping all motif columns but removing legitimate cycle edges from
  the loss and from model selection turned the tabular result from -0.088 into +0.373 ± 0.238
  (AUPRC 0.071 to 0.533). For GraphSAGE it raised AUPRC from 0.069 to 0.166 but still left it below
  the no-motif model (-0.083 ± 0.082).

So the hypothesis is supported for the tabular model, where both interventions behave as predicted.
For GraphSAGE the harm is again located in the cycle columns, but removing the innocent-cycle labels
recovers only part of it. One untested explanation is that the GNN can also learn the association
from cycle counts aggregated over neighbors of edges that remain labeled. Five seeds give wide
intervals throughout this table.

**Kernel performance.** The benchmarks in this round ran under worse conditions than the previous
round: on battery, with the 1-minute load average rising from 3.2 to 13.9 because other jobs shared the
machine, and the laptop entered sleep during the run. The same 4.36-million-edge graph took 15.41 s on
one thread here against 7.72 s before, and 10 threads were slower than 8, so absolute times and the
scaling curve from this run should not be quoted as the kernel's capability. Findings that held in
both rounds: pruning roughly halves the dense cycle stage (1.533 s to 0.892 s here, 1.429 s to 0.702 s
before), binary search did not help the sparse world, and outputs matched NetworkX and the naive C++
baseline exactly. The only kernel change in this round is a bounds check that lets GCC prove an array
index stays in range.

## Limitations

- **Synthetic data, same author.** The planted generator and the motifs were designed together. The
  adversarial generator reduces that circularity but does not remove it: the same person wrote it,
  it shares the legitimate traffic, and its parameters (delays, fronting and off-ledger rates) are
  judgment calls. Nothing here has been validated on real transactions.
- **Limited baselines.** The GNN is plain GraphSAGE, without port numbering, ego IDs or other
  multigraph extensions designed for this task. The tabular model is an MLP; gradient-boosted trees
  were not tried.
- **Batch setting.** An edge's motif counts can use later edges up to its snapshot cutoff. That suits
  periodic review, not scoring a payment at the moment it occurs.
- **Small samples.** There are 5 worlds with 75 to 222 illicit test edges each, so per-typology
  intervals are wide. Realized test precision also differs from the 0.50 validation target.
- **Measurement conditions.** One laptop, shared with other jobs (load average 3.2 to 13.9), on
  battery, and asleep for part of the run; no thread pinning on a heterogeneous CPU. CSR construction
  is serial and excluded from strong-scaling times.
- **Memory.** The kernel used 236 MiB against 187 MiB for the naive baseline on the sparse world, and
  about 230 bytes per edge at the largest scale.
- **Hub sensitivity.** Scatter-gather cost grows with the number of two-hop paths in the window, which
  is quadratic around extreme hubs. The generator caps any account at 0.5% of receiver popularity.
- **Portability.** Benchmarks were measured only on macOS arm64 with Apple clang. `make test` (C++
  oracle tests, ASan/UBSan, TSan and the Python tests, CPU-only PyTorch) also passes in GitHub
  Actions on Ubuntu 26.04 with GCC 15.2 and Clang 21.1, where the optimized build is compiled with
  `-Werror` (`.github/workflows/ci.yml`). No benchmark or detection run was made on Linux.

## Related work

Temporal cycle enumeration and subgraph features for financial crime are established topics; this
project is a small independent study, not a new algorithm. See 2SCENT (Kumar and Calders, 2018),
parallel cycle enumeration and the Graph Feature Preprocessor (Blanuša et al.), the IBM AML data
(Altman et al., 2023), multigraph GNNs for this task (Egressy et al., 2024), and AMLSim.
