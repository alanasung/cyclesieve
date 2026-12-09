"""Mean neighbor aggregation: the C++ CSR kernel against PyTorch's own CPU paths.

Every method computes out[d] = mean over edges (s -> d) of x[s], forward and backward with
respect to x, on the same graph and the same thread count. Outputs and gradients are checked
against the index_add_ path before anything is timed.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from .aggregate import Adjacency, aggregate
from .benchmark import machine_details
from .generator import WorldConfig, generate_world
from .idle import wait_for_idle
from .kernel import REPO_ROOT
from .models import mean_by_index

DIMS = (32, 128)
THREADS = (1, 4, 10)
REPEATS = 5
REFERENCE = "index_add_"


def _graphs(log) -> list[dict]:
    graphs = []
    try:
        from .elliptic import load_elliptic

        data = load_elliptic(log)
        graphs.append({"name": "Elliptic payments", "src": data.src, "dst": data.dst, "nodes": data.num_nodes})
    except (OSError, ValueError) as error:
        log(f"Elliptic graph unavailable ({error}); skipping it")
    world = generate_world(WorldConfig(seed=103, num_accounts=60_000, background_edges=4_000_000))
    graphs.append({"name": "synthetic transactions", "src": world.src.astype(np.int64),
                   "dst": world.dst.astype(np.int64), "nodes": 60_000})
    rng = np.random.default_rng(11)
    graphs.append({"name": "uniform random", "src": rng.integers(0, 250_000, 4_000_000),
                   "dst": rng.integers(0, 250_000, 4_000_000), "nodes": 250_000})
    return graphs


def _methods(src: np.ndarray, dst: np.ndarray, nodes: int) -> dict:
    adjacency = Adjacency.from_edges(src, dst, nodes, reduce="mean")
    s, d = torch.from_numpy(src), torch.from_numpy(dst)
    degree = torch.bincount(d, minlength=nodes).float()
    coo = torch.sparse_coo_tensor(torch.stack([d, s]), 1.0 / degree[d], (nodes, nodes)).coalesce()
    csr = coo.to_sparse_csr()

    def scatter_reduce(x):
        index = d.unsqueeze(1).expand(-1, x.shape[1])
        return torch.zeros(nodes, x.shape[1]).scatter_reduce(0, index, x[s], "mean", include_self=False)

    return {
        "csr kernel, tile 32": lambda x, t: aggregate(x, adjacency, threads=t, tile=32),
        "csr kernel, tile 64": lambda x, t: aggregate(x, adjacency, threads=t, tile=64),
        "csr kernel, untiled": lambda x, t: aggregate(x, adjacency, threads=t, tile=0),
        REFERENCE: lambda x, t: mean_by_index(x[s], d, nodes),
        "scatter_reduce mean": lambda x, t: scatter_reduce(x),
        "sparse.mm, COO": lambda x, t: torch.sparse.mm(coo, x),
        "sparse.mm, CSR": lambda x, t: csr @ x,
    }


def _check(methods: dict, nodes: int, dim: int) -> dict:
    torch.manual_seed(0)
    x = torch.randn(nodes, dim)
    grad = torch.randn(nodes, dim)
    results = {}
    for name, method in methods.items():
        leaf = x.clone().requires_grad_(True)
        out = method(leaf, 4)
        out.backward(grad)
        results[name] = (out.detach(), leaf.grad)
    ref_out, ref_grad = results[REFERENCE]
    report = {}
    for name, (out, g) in results.items():
        torch.testing.assert_close(out, ref_out, rtol=1e-4, atol=1e-5, msg=f"{name} forward")
        torch.testing.assert_close(g, ref_grad, rtol=1e-4, atol=1e-5, msg=f"{name} backward")
        report[name] = {"max_abs_diff_forward": float((out - ref_out).abs().max()),
                        "max_abs_diff_backward": float((g - ref_grad).abs().max())}
    return report


def _time(method, x: torch.Tensor, threads: int, backward: bool) -> list[float]:
    grad = torch.ones_like(x) if backward else None
    times = []
    for repeat in range(REPEATS + 1):
        leaf = x.clone().requires_grad_(backward)
        start = time.perf_counter()
        if backward:
            method(leaf, threads).backward(grad)
        else:
            with torch.no_grad():
                method(leaf, threads)
        elapsed = time.perf_counter() - start
        if repeat:  # the first run is a warm-up
            times.append(elapsed)
    return times


def run(log) -> dict:
    graphs = _graphs(log)
    gate = wait_for_idle(log)
    log(f"idle gate: {gate}")
    results = {"machine": machine_details(), "idle_gate": gate, "repeats": REPEATS,
               "torch": torch.__version__, "graphs": []}
    for graph in graphs:
        methods = _methods(graph["src"], graph["dst"], graph["nodes"])
        entry = {"name": graph["name"], "nodes": graph["nodes"], "edges": len(graph["src"]),
                 "max_in_degree": int(np.bincount(graph["dst"], minlength=graph["nodes"]).max()),
                 "correctness": {dim: _check(methods, graph["nodes"], dim) for dim in DIMS}, "timings": []}
        for dim in DIMS:
            x = torch.randn(graph["nodes"], dim)
            for threads in THREADS:
                torch.set_num_threads(threads)
                for name, method in methods.items():
                    for backward in (False, True):
                        times = _time(method, x, threads, backward)
                        entry["timings"].append({"dim": dim, "threads": threads, "method": name,
                                                 "pass": "forward+backward" if backward else "forward",
                                                 "median_seconds": statistics.median(times), "all_seconds": times,
                                                 "load_1min_after": os.getloadavg()[0]})
                log(f"{graph['name']} dim {dim} threads {threads} done")
        results["graphs"].append(entry)
    results["machine"]["load_average_at_end"] = list(os.getloadavg())
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "results" / "aggregation.json")
    args = parser.parse_args()

    def log(message: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)

    results = run(log)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    log(f"wrote {args.output}")


if __name__ == "__main__":
    main()
