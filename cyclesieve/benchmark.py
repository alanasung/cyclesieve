"""Kernel performance measurements. Every number comes from a run in this module."""

from __future__ import annotations

import json
import os
import platform
import statistics
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .features import MAX_CYCLE_LENGTH, MOTIF_WINDOW_SECONDS
from .generator import WorldConfig, generate_world
from .kernel import KERNEL_BINARY, read_counts, run_kernel, write_graph

ABLATION_STEPS = (
    ("no optimizations", ("--no-window-search", "--no-pruning", "--no-reorder")),
    ("+ time-window binary search", ("--no-pruning", "--no-reorder")),
    ("+ backward pruning and trim", ("--no-reorder",)),
    ("+ degree-ordered layout (full kernel)", ()),
)


@dataclass(frozen=True)
class BenchmarkConfig:
    networkx_accounts: int
    networkx_edges: int
    naive_worlds: tuple[tuple[str, int, int], ...]  # (label, accounts, background edges)
    scaling_accounts: int
    scaling_edges: int
    thread_counts: tuple[int, ...]
    repeats: int


FULL_BENCHMARK = BenchmarkConfig(
    networkx_accounts=3_000,
    networkx_edges=25_000,
    naive_worlds=(("sparse", 80_000, 1_000_000), ("dense", 15_000, 1_000_000)),
    scaling_accounts=60_000,
    scaling_edges=4_000_000,
    thread_counts=(1, 2, 4, 6, 8, 10),
    repeats=3,
)

SMOKE_BENCHMARK = BenchmarkConfig(
    networkx_accounts=600,
    networkx_edges=3_000,
    naive_worlds=(("sparse", 2_000, 20_000), ("dense", 500, 20_000)),
    scaling_accounts=8_000,
    scaling_edges=80_000,
    thread_counts=(1, 2, 4),
    repeats=2,
)


def _sysctl(name: str) -> str | None:
    try:
        return subprocess.run(["sysctl", "-n", name], check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def machine_details() -> dict:
    compiler = subprocess.run(["c++", "--version"], check=True, capture_output=True, text=True).stdout.splitlines()[0]
    memory = _sysctl("hw.memsize")
    return {
        "cpu": _sysctl("machdep.cpu.brand_string") or platform.processor(),
        "logical_cores": os.cpu_count(),
        "performance_cores": _sysctl("hw.perflevel0.logicalcpu"),
        "efficiency_cores": _sysctl("hw.perflevel1.logicalcpu"),
        "memory_gib": round(int(memory) / 2**30, 1) if memory else None,
        "cache_line_bytes": _sysctl("hw.cachelinesize"),
        "os": platform.platform(),
        "compiler": compiler,
        "compile_flags": "-std=c++17 -O3 -DNDEBUG -pthread",
        "python": platform.python_version(),
        "load_average_at_start": list(os.getloadavg()),
    }


def _write_world(path: Path, accounts: int, edges: int, seed: int) -> dict:
    world = generate_world(WorldConfig(seed=seed, num_accounts=accounts, background_edges=edges))
    write_graph(path, world.src, world.dst, world.time, accounts)
    return {"accounts": accounts, "edges": world.num_edges}


def _median_report(reports: list[dict]) -> dict:
    """The run with the median total time, so its fields stay mutually consistent."""
    return sorted(reports, key=lambda r: r["build_seconds"] + r["count_seconds"])[len(reports) // 2]


def _total(report: dict) -> float:
    return report["build_seconds"] + report["count_seconds"]


def _repeat_kernel(graph: Path, repeats: int, **kwargs) -> dict:
    return _median_report(
        [run_kernel(graph, MOTIF_WINDOW_SECONDS, MAX_CYCLE_LENGTH, **kwargs) for _ in range(repeats)]
    )


def _compare_networkx(config: BenchmarkConfig, workdir: Path, log) -> dict:
    graph = workdir / "bench_networkx.bin"
    info = _write_world(graph, config.networkx_accounts, config.networkx_edges, seed=101)
    kernel_counts, nx_counts = workdir / "kernel_nx.counts", workdir / "networkx.npy"

    kernel = _repeat_kernel(graph, config.repeats, threads=1, output_path=kernel_counts)
    log(f"networkx world: {info['edges']} edges, running the NetworkX baseline")
    completed = subprocess.run(
        [sys.executable, "-m", "cyclesieve.nx_baseline", str(graph), str(MOTIF_WINDOW_SECONDS), str(MAX_CYCLE_LENGTH), str(nx_counts)],
        check=True,
        capture_output=True,
        text=True,
    )
    baseline = json.loads(completed.stdout)
    identical = bool(np.array_equal(read_counts(kernel_counts).edge, np.load(nx_counts)))
    for path in (graph, kernel_counts, nx_counts):
        path.unlink()
    return {
        **info,
        "kernel_single_thread_seconds": _total(kernel),
        "kernel_peak_rss_bytes": kernel["peak_rss_bytes"],
        "networkx_seconds": baseline["count_seconds"],
        "networkx_load_seconds": baseline["load_seconds"],
        "networkx_peak_rss_bytes": baseline["peak_rss_bytes"],
        "single_thread_speedup": baseline["count_seconds"] / _total(kernel),
        "outputs_identical": identical,
    }


def _compare_naive(config: BenchmarkConfig, label: str, accounts: int, edges: int, workdir: Path, log) -> dict:
    graph = workdir / "bench_naive.bin"
    info = {"density": label, **_write_world(graph, accounts, edges, seed=102)}
    kernel = _repeat_kernel(graph, config.repeats, threads=1, flags=("--digest",))
    log(f"{label} world: {info['edges']} edges, running the naive C++ baseline")
    naive = run_kernel(graph, MOTIF_WINDOW_SECONDS, MAX_CYCLE_LENGTH, engine="naive", flags=("--digest",))
    identical = kernel["counts_digest"] == naive["counts_digest"]

    ablation = []
    for step, flags in ABLATION_STEPS:
        report = _repeat_kernel(graph, config.repeats, threads=1, flags=flags)
        cycle_seconds = sum(s["seconds"] for s in report["stages"] if s["name"] in ("cycles", "cycle_trim"))
        ablation.append({"step": step, "cycle_seconds": cycle_seconds, "total_seconds": _total(report)})
        log(f"{label} ablation {step}: cycle stage {cycle_seconds:.2f}s")
    graph.unlink()

    return {
        **info,
        "kernel_single_thread_seconds": _total(kernel),
        "kernel_peak_rss_bytes": kernel["peak_rss_bytes"],
        "naive_seconds": naive["count_seconds"],
        "naive_peak_rss_bytes": naive["peak_rss_bytes"],
        "single_thread_speedup": naive["count_seconds"] / _total(kernel),
        "outputs_identical": identical,
        "cycles_found": kernel["cycles_found"],
        "ablation_single_thread": ablation,
    }


def _strong_scaling(config: BenchmarkConfig, workdir: Path, log) -> dict:
    graph = workdir / "bench_scaling.bin"
    info = _write_world(graph, config.scaling_accounts, config.scaling_edges, seed=103)
    points = []
    for threads in config.thread_counts:
        reports = [
            run_kernel(graph, MOTIF_WINDOW_SECONDS, MAX_CYCLE_LENGTH, threads=threads)
            for _ in range(config.repeats)
        ]
        # The fastest run is the one least disturbed by other processes on a shared machine.
        best = min(reports, key=lambda r: r["count_seconds"])
        count_seconds = best["count_seconds"]
        points.append(
            {
                "threads": threads,
                "count_seconds_best": count_seconds,
                "count_seconds_all_runs": [r["count_seconds"] for r in reports],
                "build_seconds_median": statistics.median(r["build_seconds"] for r in reports),
                "edges_per_second": info["edges"] / count_seconds,
                "peak_rss_bytes": best["peak_rss_bytes"],
                "load_average_1min_after": os.getloadavg()[0],
                "stages": best["stages"],
            }
        )
        log(f"scaling {threads} threads: {count_seconds:.2f}s")

    base = points[0]["count_seconds_best"]
    for point in points:
        point["speedup"] = base / point["count_seconds_best"]
        point["parallel_efficiency"] = point["speedup"] / point["threads"]
    graph.unlink()
    return {**info, "cycles_found": reports[0]["cycles_found"], "points": points}


def run_benchmarks(config: BenchmarkConfig, workdir: Path, log) -> dict:
    if not KERNEL_BINARY.exists():
        raise FileNotFoundError(f"{KERNEL_BINARY} is missing; run `make` first")
    results = {
        "machine": machine_details(),
        "motif_window_seconds": MOTIF_WINDOW_SECONDS,
        "max_cycle_length": MAX_CYCLE_LENGTH,
        "repeats_per_measurement": config.repeats,
    }
    results["networkx_comparison"] = _compare_networkx(config, workdir, log)
    results["naive_comparisons"] = [
        _compare_naive(config, label, accounts, edges, workdir, log) for label, accounts, edges in config.naive_worlds
    ]
    results["strong_scaling"] = _strong_scaling(config, workdir, log)
    results["machine"]["load_average_at_end"] = list(os.getloadavg())
    return results
