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

## Results

Tables between the markers are generated from `results/results.json` by `cyclesieve/report.py`.

<!-- BEGIN GENERATED RESULTS -->
<!-- END GENERATED RESULTS -->
