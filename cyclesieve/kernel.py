"""Binary file interface to the C++ kernel. Format documented in cpp/src/binary_io.hpp."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
KERNEL_BINARY = REPO_ROOT / "build" / "cyclesieve"

_GRAPH_MAGIC = 0x31475343
_COUNTS_MAGIC = 0x314D5343
_COUNTS_HEADER = np.dtype(
    [
        ("magic", "<u4"),
        ("max_cycle_length", "<u4"),
        ("edge_columns", "<u4"),
        ("node_columns", "<u4"),
        ("num_edges", "<u8"),
        ("num_nodes", "<u8"),
    ]
)


@dataclass
class MotifMatrix:
    edge: np.ndarray  # (num_edges, edge_columns), aligned with the input edge order
    node: np.ndarray  # (num_nodes, node_columns)


def write_graph(path: Path, src: np.ndarray, dst: np.ndarray, time: np.ndarray, num_nodes: int) -> None:
    with open(path, "wb") as file:
        np.array([_GRAPH_MAGIC, num_nodes], dtype="<u4").tofile(file)
        np.array([len(src)], dtype="<u8").tofile(file)
        for column in (src, dst, time):
            np.asarray(column, dtype="<u4").tofile(file)


def read_counts(path: Path) -> MotifMatrix:
    header = np.fromfile(path, dtype=_COUNTS_HEADER, count=1)[0]
    if header["magic"] != _COUNTS_MAGIC:
        raise ValueError(f"{path} is not a CSM1 counts file")
    edge_shape = (int(header["num_edges"]), int(header["edge_columns"]))
    node_shape = (int(header["num_nodes"]), int(header["node_columns"]))
    values = np.fromfile(path, dtype="<u8", offset=_COUNTS_HEADER.itemsize)
    edge_cells = edge_shape[0] * edge_shape[1]
    return MotifMatrix(
        edge=values[:edge_cells].reshape(edge_shape),
        node=values[edge_cells:].reshape(node_shape),
    )


def run_kernel(
    graph_path: Path,
    delta: int,
    max_cycle: int,
    threads: int = 1,
    until: int | None = None,
    output_path: Path | None = None,
    engine: str = "kernel",
    flags: tuple[str, ...] = (),
) -> dict:
    """Runs the binary and returns its JSON report."""
    command = [
        str(KERNEL_BINARY),
        "--input", str(graph_path),
        "--delta", str(delta),
        "--max-cycle", str(max_cycle),
        "--threads", str(threads),
        "--engine", engine,
        *flags,
    ]
    if until is not None:
        command += ["--until", str(until)]
    if output_path is not None:
        command += ["--output", str(output_path)]
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(f"kernel failed ({completed.returncode}): {completed.stderr.strip()}")
    return json.loads(completed.stdout)
