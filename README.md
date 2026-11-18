# cyclesieve

Time-respecting motif counts as a cheap alternative to deeper GNN message passing for detecting
money-laundering patterns in transaction graphs.

**All data in this repository is synthetic.** It comes from a seeded generator
(`cyclesieve/generator.py`). No real transactions and no login-gated dataset are used.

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

From a clean checkout, `make reproduce` took 545 seconds on the machine described below, including
environment setup. It needs about 1 GB of free disk space.

## Results

Tables between the markers are generated from `results/results.json` by `cyclesieve/report.py`.

<!-- BEGIN GENERATED RESULTS -->

### Kernel performance

Measured on Apple M4 (4 performance + 6 efficiency cores, 32.0 GiB RAM, 128-byte cache lines), macOS-15.7.9-arm64-arm-64bit-Mach-O, Apple clang version 14.0.3 (clang-1403.0.22.14.1), `-std=c++17 -O3 -DNDEBUG -pthread`, Python 3.14.6. 1-minute load average was 3.6 at the start of the benchmarks and 5.0 at the end.

**Single-thread comparison** (all motif families; times exclude file loading; kernel time includes building the CSR).

| Baseline | Edges | Baseline time | Kernel time (1 thread) | Speedup | Baseline peak RSS | Kernel peak RSS | Identical output |
|---|---|---|---|---|---|---|---|
| NetworkX (Python) | 27,201 | 1.38 s | 0.0039 s | 351x | 72 MiB | 9 MiB | yes |
| Naive C++ (sparse, 80,000 accounts) | 1,087,507 | 2.11 s | 0.263 s | 8.0x | 182 MiB | 231 MiB | yes |
| Naive C++ (dense, 15,000 accounts) | 1,087,910 | 17.09 s | 1.181 s | 14.5x | 212 MiB | 231 MiB | yes |

**Where the speedup comes from** (one thread, median of 3 runs, same worlds as the naive comparison).

| Cumulative optimization | Cycle stage, sparse | Cycle stage, dense | All motifs, sparse | All motifs, dense |
|---|---|---|---|---|
| no optimizations | 0.062 s | 1.635 s | 0.271 s | 2.113 s |
| + time-window binary search | 0.071 s | 1.429 s | 0.281 s | 1.913 s |
| + backward pruning and trim | 0.054 s | 0.702 s | 0.261 s | 1.177 s |
| + degree-ordered layout (full kernel) | 0.052 s | 0.678 s | 0.262 s | 1.146 s |

**Strong scaling** on 4,357,358 edges and 60,000 accounts (fastest of 3 runs; serial CSR build of 0.09 s excluded from count time).

| Threads | Count time (fastest run) | Speedup | Efficiency | Edges/s | Peak RSS |
|---|---|---|---|---|---|
| 1 | 7.72 s | 1.00x | 100% | 0.56 M | 954 MiB |
| 2 | 4.01 s | 1.92x | 96% | 1.09 M | 959 MiB |
| 4 | 2.40 s | 3.22x | 80% | 1.82 M | 962 MiB |
| 6 | 2.05 s | 3.76x | 63% | 2.12 M | 967 MiB |
| 8 | 1.89 s | 4.09x | 51% | 2.31 M | 971 MiB |
| 10 | 1.77 s | 4.36x | 44% | 2.46 M | 973 MiB |

![Strong scaling](results/strong_scaling.svg)

### Detection

Synthetic data only. 5 independently generated worlds (one per seed), on average 163,284 edges with 0.48% illicit; the test period holds 160 illicit edges on average, so a random ranking scores AUPRC 0.0049. Intervals are 95% Student-t over seeds. F1 uses the threshold that reaches precision 0.50 on validation. Motif extraction for all three snapshots took 0.06 s per world on 4 threads, not included in training time.

**Detection on the test period.**

| Model | AUPRC | F1 at precision target | Test precision | Test recall | Training time (s) |
|---|---|---|---|---|---|
| (a) Tabular, basic features | 0.207 ± 0.073 | 0.198 ± 0.087 | 0.449 ± 0.149 | 0.128 ± 0.060 | 1.1 ± 0.7 |
| (b) GraphSAGE, 2 layers | 0.351 ± 0.075 | 0.345 ± 0.100 | 0.541 ± 0.126 | 0.266 ± 0.100 | 8.4 ± 2.3 |
| (c) Tabular + motifs | 0.623 ± 0.047 | 0.585 ± 0.042 | 0.626 ± 0.101 | 0.562 ± 0.098 | 0.7 ± 0.3 |
| (d) GraphSAGE + motifs | 0.666 ± 0.032 | 0.632 ± 0.048 | 0.754 ± 0.026 | 0.546 ± 0.067 | 8.5 ± 1.6 |
| GraphSAGE, 4 layers, no motifs | 0.352 ± 0.068 | 0.352 ± 0.093 | 0.538 ± 0.104 | 0.269 ± 0.093 | 16.4 ± 2.2 |

**Paired differences within each seed.**

| Comparison | Metric | Mean difference | Interval excludes 0 |
|---|---|---|---|
| tabular+motifs minus tabular | AUPRC | +0.416 ± 0.093 | yes |
| tabular+motifs minus tabular | F1 | +0.387 ± 0.098 | yes |
| gnn+motifs minus gnn | AUPRC | +0.315 ± 0.049 | yes |
| gnn+motifs minus gnn | F1 | +0.287 ± 0.059 | yes |
| gnn minus tabular | AUPRC | +0.144 ± 0.136 | yes |
| gnn minus tabular | F1 | +0.147 ± 0.143 | yes |
| gnn_deep minus gnn | AUPRC | +0.001 ± 0.019 | no |
| gnn_deep minus gnn | F1 | +0.006 ± 0.034 | no |
| gnn+motifs minus gnn_deep | AUPRC | +0.314 ± 0.049 | yes |
| gnn+motifs minus gnn_deep | F1 | +0.281 ± 0.059 | yes |
| tabular+motifs minus gnn | AUPRC | +0.272 ± 0.071 | yes |
| tabular+motifs minus gnn | F1 | +0.240 ± 0.092 | yes |

**AUPRC by typology** (each typology against legitimate traffic).

| Typology | (a) Tabular, basic features | (c) Tabular + motifs | (b) GraphSAGE, 2 layers | (d) GraphSAGE + motifs |
|---|---|---|---|---|
| bipartite | 0.09 ± 0.15 | 0.31 ± 0.18 | 0.24 ± 0.15 | 0.48 ± 0.33 |
| chain | 0.14 ± 0.25 | 0.16 ± 0.18 | 0.16 ± 0.22 | 0.27 ± 0.28 |
| cycle | 0.21 ± 0.13 | 0.35 ± 0.06 | 0.29 ± 0.24 | 0.28 ± 0.17 |
| fan_in | 0.12 ± 0.19 | 0.20 ± 0.29 | 0.09 ± 0.15 | 0.21 ± 0.20 |
| fan_out | 0.01 ± 0.01 | 0.09 ± 0.09 | 0.06 ± 0.10 | 0.16 ± 0.18 |
| gather_scatter | 0.05 ± 0.06 | 0.28 ± 0.19 | 0.31 ± 0.38 | 0.59 ± 0.30 |
| scatter_gather | 0.04 ± 0.04 | 0.90 ± 0.11 | 0.05 ± 0.04 | 0.93 ± 0.07 |
| stack | 0.05 ± 0.11 | 0.54 ± 0.17 | 0.05 ± 0.08 | 0.50 ± 0.28 |

**Held-out typology.** Edges of the typology are removed from the training loss and from validation model selection. AUPRC ranks that typology against legitimate test traffic.

| Held-out typology | (a) Tabular | (c) Tabular + motifs | (b) GraphSAGE | (d) GraphSAGE + motifs |
|---|---|---|---|---|
| cycle | 0.159 ± 0.095 | 0.071 ± 0.159 | 0.248 ± 0.211 | 0.069 ± 0.094 |
| scatter_gather | 0.035 ± 0.039 | 0.830 ± 0.154 | 0.053 ± 0.039 | 0.856 ± 0.107 |

| Held-out typology | Comparison | AUPRC difference | Interval excludes 0 |
|---|---|---|---|
| cycle | tabular+motifs minus tabular | -0.088 ± 0.151 | no |
| cycle | gnn+motifs minus gnn | -0.179 ± 0.150 | yes |
| scatter_gather | tabular+motifs minus tabular | +0.795 ± 0.137 | yes |
| scatter_gather | gnn+motifs minus gnn | +0.803 ± 0.100 | yes |

Training edges lying on at least one temporal cycle, pooled over seeds: 39,845. Labeled illicit: 225 (0.6%). With the cycle typology held out: 0 (0.0%).

Complete pipeline wall time for this run: 8.5 minutes (benchmarks and detection; excludes environment setup, compilation and tests).

<!-- END GENERATED RESULTS -->

## Analysis

Numbers below refer to the committed `results/results.json`. Timings change between runs.

**Motif features helped, and most of the gain did not come from cycles.** Adding motifs raised AUPRC
by 0.416 ± 0.093 for the tabular model and 0.315 ± 0.049 for GraphSAGE. By typology, the largest gain
is scatter-gather (tabular 0.04 to 0.90). Cycle detection improved far less (tabular 0.21 to 0.35,
GraphSAGE 0.29 to 0.28, with overlapping intervals). Cycles are weak evidence in this data: of 39,845
training edges on a temporal cycle, 0.6% are illicit, because savings rings, treasury sweeps and
ordinary replies also form cycles. No per-family feature ablation was run, so this attribution rests
on the per-typology tables.

**Depth did not substitute for motifs.** Going from 2 to 4 GraphSAGE layers changed AUPRC by
0.001 ± 0.019 and roughly doubled training time. Motif extraction took 0.06 s per world, and the
tabular model with motifs (0.623) beat the 4-layer GraphSAGE without them (0.352).

**Motifs can hurt on an unseen typology.** With scatter-gather held out, motif models still reached
AUPRC 0.83 to 0.86, against 0.04 to 0.05 without motifs. With cycles held out, motifs lowered AUPRC, by
0.179 ± 0.150 for GraphSAGE; the tabular drop (0.088 ± 0.151) is not distinguishable from zero. A
likely cause: once the cycle typology is masked, every training edge on a cycle is legitimate, so the
model can learn that cycles indicate innocence. That mechanism is an inference and was not isolated.

**Kernel performance depends on the workload.** Pruning roughly halves the cycle stage on the dense
world and does little on the sparse one. Binary search gave no gain on the sparse world, and
degree-ordered layout had almost no measurable effect on either. Scaling reaches 3.22x on the 4
performance cores and 4.36x on all 10; the remaining 6 cores are slower efficiency cores.

## Limitations

- **Synthetic data, same author.** The generator and the motifs were designed together, and planted
  typologies have the shapes the kernel counts. Expect real-world gains to be smaller. Nothing here
  has been validated on real transactions.
- **Limited baselines.** The GNN is plain GraphSAGE, without port numbering, ego IDs or other
  multigraph extensions designed for this task. The tabular model is an MLP; gradient-boosted trees
  were not tried.
- **Batch setting.** An edge's motif counts can use later edges up to its snapshot cutoff. That suits
  periodic review, not scoring a payment at the moment it occurs.
- **Small samples.** There are 5 worlds with 75 to 222 illicit test edges each, so per-typology
  intervals are wide. Realized test precision also differs from the 0.50 validation target.
- **Measurement conditions.** One laptop, not idle (load average 3.6 to 5.0), no thread pinning on a
  heterogeneous CPU. CSR construction is serial and excluded from strong-scaling times.
- **Memory.** The kernel used 231 MiB against 182 MiB for the naive baseline on the sparse world, and
  about 230 bytes per edge at the largest scale.
- **Hub sensitivity.** Scatter-gather cost grows with the number of two-hop paths in the window, which
  is quadratic around extreme hubs. The generator caps any account at 0.5% of receiver popularity.
- **Portability.** Tested only on macOS arm64 with Apple clang and Python 3.14. Linux and GCC are untested.

## Related work

Temporal cycle enumeration and subgraph features for financial crime are established topics; this
project is a small independent study, not a new algorithm. See 2SCENT (Kumar and Calders, 2018),
parallel cycle enumeration and the Graph Feature Preprocessor (Blanuša et al.), the IBM AML data
(Altman et al., 2023), multigraph GNNs for this task (Egressy et al., 2024), and AMLSim.
