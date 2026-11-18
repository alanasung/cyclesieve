"""Straightforward NetworkX implementation of the motif definitions in cpp/src/motifs.hpp.

Run as a module so that its time and peak memory are measured in a clean process:
    python -m cyclesieve.nx_baseline GRAPH DELTA MAX_CYCLE OUTPUT.npz
"""

from __future__ import annotations

import json
import resource
import sys
import time as clock

import networkx as nx
import numpy as np


def load_graph(path: str) -> tuple[nx.MultiDiGraph, list[tuple[int, int, int]], int]:
    header = np.fromfile(path, dtype="<u4", count=2)
    num_nodes = int(header[1])
    num_edges = int(np.fromfile(path, dtype="<u8", count=1, offset=8)[0])
    columns = np.fromfile(path, dtype="<u4", offset=16).reshape(3, num_edges)
    edges = [(int(u), int(v), int(t)) for u, v, t in columns.T]

    graph = nx.MultiDiGraph()
    graph.add_nodes_from(range(num_nodes))
    for index, (u, v, t) in enumerate(edges):
        if u != v:
            graph.add_edge(u, v, key=index, time=t)
    return graph, edges, num_nodes


def count_cycles(graph: nx.MultiDiGraph, edges, delta: int, max_cycle: int, counts: np.ndarray) -> None:
    def extend(source, node, start, last, path_nodes, path_edges):
        for _, next_node, key, data in graph.out_edges(node, keys=True, data=True):
            when = data["time"]
            if when <= last or when - start > delta:
                continue
            if next_node == source:
                length = len(path_edges) + 1
                for edge in path_edges + [key]:
                    counts[edge, length - 2] += 1
            elif len(path_edges) + 1 < max_cycle and next_node not in path_nodes:
                extend(source, next_node, start, when, path_nodes | {next_node}, path_edges + [key])

    for index, (u, v, t) in enumerate(edges):
        if u != v:
            extend(u, v, t, t, {u, v}, [index])


def scatter_gather(graph: nx.MultiDiGraph, edges, delta: int, reverse: bool) -> np.ndarray:
    """sg_scatter on the forward graph; sg_gather with directions and time mirrored."""

    def legs(node):
        if reverse:
            return [(u, k, d["time"]) for u, _, k, d in graph.in_edges(node, keys=True, data=True)]
        return [(v, k, d["time"]) for _, v, k, d in graph.out_edges(node, keys=True, data=True)]

    def follows(first, second):
        return first - delta <= second < first if reverse else first < second <= first + delta

    totals = np.zeros(len(edges), dtype=np.uint64)
    for index, (u, v, t) in enumerate(edges):
        if u == v:
            continue
        origin, middle = (v, u) if reverse else (u, v)
        sinks = {sink for sink, _, when in legs(middle) if sink != origin and follows(t, when)}
        for sink in sinks:
            others = set()
            for sibling, _, sibling_time in legs(origin):
                if sibling == middle or abs(sibling_time - t) > delta:
                    continue
                if any(far == sink and follows(sibling_time, when) for far, _, when in legs(sibling)):
                    others.add(sibling)
            totals[index] += len(others)
    return totals


def count_all(graph: nx.MultiDiGraph, edges, delta: int, max_cycle: int) -> np.ndarray:
    star_start = max_cycle - 1
    counts = np.zeros((len(edges), star_start + 6), dtype=np.uint64)
    count_cycles(graph, edges, delta, max_cycle, counts)

    for index, (u, v, t) in enumerate(edges):
        if u == v:
            continue
        out_u = [(w, d["time"]) for _, w, d in graph.out_edges(u, data=True)]
        in_v = [(w, d["time"]) for w, _, d in graph.in_edges(v, data=True)]
        counts[index, star_start] = len({w for w, when in out_u if w != v and abs(when - t) <= delta})
        counts[index, star_start + 1] = len({w for w, when in in_v if w != u and abs(when - t) <= delta})
        counts[index, star_start + 2] = sum(
            1 for _, w, d in graph.out_edges(v, data=True) if w != u and t < d["time"] <= t + delta
        )
        counts[index, star_start + 3] = sum(
            1 for w, _, d in graph.in_edges(u, data=True) if w != v and t - delta <= d["time"] < t
        )
    counts[:, star_start + 4] = scatter_gather(graph, edges, delta, reverse=False)
    counts[:, star_start + 5] = scatter_gather(graph, edges, delta, reverse=True)
    return counts


def main() -> None:
    graph_path, delta, max_cycle, output = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    sys.setrecursionlimit(10_000)

    start = clock.perf_counter()
    graph, edges, _ = load_graph(graph_path)
    load_seconds = clock.perf_counter() - start

    start = clock.perf_counter()
    counts = count_all(graph, edges, delta, max_cycle)
    count_seconds = clock.perf_counter() - start

    np.save(output, counts)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_bytes = peak if sys.platform == "darwin" else peak * 1024
    print(json.dumps({"load_seconds": load_seconds, "count_seconds": count_seconds, "peak_rss_bytes": peak_bytes}))


if __name__ == "__main__":
    main()
