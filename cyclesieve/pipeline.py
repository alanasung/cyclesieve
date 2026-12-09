"""Runs the benchmarks and the detection study, then writes all reported artifacts."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from .benchmark import FULL_BENCHMARK, SMOKE_BENCHMARK, run_benchmarks
from .detection import FULL_ADVERSARIAL, FULL_DETECTION, SMOKE_ADVERSARIAL, SMOKE_DETECTION, run_detection
from .idle import wait_for_idle
from .kernel import REPO_ROOT
from .report import render_results_markdown, strong_scaling_svg, update_readme


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("full", "smoke", "benchmarks"), required=True)
    mode = parser.parse_args().mode
    if mode == "benchmarks":
        rerun_benchmarks()
        return

    smoke = mode == "smoke"
    output_dir = REPO_ROOT / "results" / "smoke" if smoke else REPO_ROOT / "results"
    workdir = REPO_ROOT / "build" / "work"
    shutil.rmtree(workdir, ignore_errors=True)
    workdir.mkdir(parents=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    _log(f"benchmarks ({mode})")
    benchmark = run_benchmarks(SMOKE_BENCHMARK if smoke else FULL_BENCHMARK, workdir, _log)
    _log(f"detection ({mode})")
    detection = run_detection(SMOKE_DETECTION if smoke else FULL_DETECTION, workdir, _log)
    _log(f"detection on the adversarial generator ({mode})")
    adversarial = run_detection(SMOKE_ADVERSARIAL if smoke else FULL_ADVERSARIAL, workdir, _log)
    shutil.rmtree(workdir, ignore_errors=True)

    results = {
        "mode": mode,
        "data_notice": "All transactions are synthetic, produced by cyclesieve/generator.py and cyclesieve/adversarial.py.",
        "pipeline_seconds": time.perf_counter() - start,
        "benchmark": benchmark,
        "detection": detection,
        "adversarial_detection": adversarial,
    }
    (output_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (output_dir / "strong_scaling.svg").write_text(strong_scaling_svg(benchmark["strong_scaling"]["points"]))

    if smoke:
        (output_dir / "summary.md").write_text(render_results_markdown(results) + "\n")
    else:
        update_readme(REPO_ROOT / "README.md", results)
    _log(f"finished in {results['pipeline_seconds'] / 60:.1f} minutes; wrote {output_dir}")


def rerun_benchmarks() -> None:
    """Re-times the motif kernel on an idle machine and keeps the committed detection results."""
    path = REPO_ROOT / "results" / "results.json"
    results = json.loads(path.read_text())
    workdir = REPO_ROOT / "build" / "work"
    shutil.rmtree(workdir, ignore_errors=True)
    workdir.mkdir(parents=True)
    gate = wait_for_idle(_log)
    _log(f"idle gate: {gate}")
    benchmark = run_benchmarks(FULL_BENCHMARK, workdir, _log)
    benchmark["idle_gate"] = gate
    shutil.rmtree(workdir, ignore_errors=True)
    results["benchmark"] = benchmark
    path.write_text(json.dumps(results, indent=2) + "\n")
    (REPO_ROOT / "results" / "strong_scaling.svg").write_text(strong_scaling_svg(benchmark["strong_scaling"]["points"]))
    update_readme(REPO_ROOT / "README.md", results)
    _log("benchmarks rewritten")


if __name__ == "__main__":
    main()
