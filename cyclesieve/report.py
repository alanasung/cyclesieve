"""Renders results.json into README tables and the strong-scaling figure."""

from __future__ import annotations

from pathlib import Path

BEGIN_MARKER = "<!-- BEGIN GENERATED RESULTS -->"
END_MARKER = "<!-- END GENERATED RESULTS -->"


def _table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _interval(summary: dict, digits: int = 3) -> str:
    return f"{summary['mean']:.{digits}f} ± {summary['ci95_half_width']:.{digits}f}"


def _mib(num_bytes: float) -> str:
    return f"{num_bytes / 2**20:,.0f} MiB"


def _machine_section(machine: dict) -> str:
    return (
        f"Measured on {machine['cpu']} ({machine['performance_cores']} performance + "
        f"{machine['efficiency_cores']} efficiency cores, {machine['memory_gib']} GiB RAM, "
        f"{machine['cache_line_bytes']}-byte cache lines), {machine['os']}, {machine['compiler']}, "
        f"`{machine['compile_flags']}`, Python {machine['python']}. "
        f"1-minute load average was {machine['load_average_at_start'][0]:.1f} at the start of the "
        f"benchmarks and {machine['load_average_at_end'][0]:.1f} at the end."
    )


def _performance_section(benchmark: dict) -> str:
    nx_run = benchmark["networkx_comparison"]
    naive_runs = benchmark["naive_comparisons"]
    scaling = benchmark["strong_scaling"]

    baselines = _table(
        ["Baseline", "Edges", "Baseline time", "Kernel time (1 thread)", "Speedup", "Baseline peak RSS", "Kernel peak RSS", "Identical output"],
        [
            [
                "NetworkX (Python)",
                f"{nx_run['edges']:,}",
                f"{nx_run['networkx_seconds']:.2f} s",
                f"{nx_run['kernel_single_thread_seconds']:.4f} s",
                f"{nx_run['single_thread_speedup']:,.0f}x",
                _mib(nx_run["networkx_peak_rss_bytes"]),
                _mib(nx_run["kernel_peak_rss_bytes"]),
                "yes" if nx_run["outputs_identical"] else "NO",
            ],
            *[
                [
                    f"Naive C++ ({naive['density']}, {naive['accounts']:,} accounts)",
                    f"{naive['edges']:,}",
                    f"{naive['naive_seconds']:.2f} s",
                    f"{naive['kernel_single_thread_seconds']:.3f} s",
                    f"{naive['single_thread_speedup']:,.1f}x",
                    _mib(naive["naive_peak_rss_bytes"]),
                    _mib(naive["kernel_peak_rss_bytes"]),
                    "yes" if naive["outputs_identical"] else "NO",
                ]
                for naive in naive_runs
            ],
        ],
    )

    ablation = _table(
        ["Cumulative optimization", *[f"Cycle stage, {n['density']}" for n in naive_runs], *[f"All motifs, {n['density']}" for n in naive_runs]],
        [
            [
                step["step"],
                *[f"{n['ablation_single_thread'][i]['cycle_seconds']:.3f} s" for n in naive_runs],
                *[f"{n['ablation_single_thread'][i]['total_seconds']:.3f} s" for n in naive_runs],
            ]
            for i, step in enumerate(naive_runs[0]["ablation_single_thread"])
        ],
    )

    strong = _table(
        ["Threads", "Count time (fastest run)", "Speedup", "Efficiency", "Edges/s", "Peak RSS"],
        [
            [
                str(p["threads"]),
                f"{p['count_seconds_best']:.2f} s",
                f"{p['speedup']:.2f}x",
                f"{p['parallel_efficiency']:.0%}",
                f"{p['edges_per_second'] / 1e6:.2f} M",
                _mib(p["peak_rss_bytes"]),
            ]
            for p in scaling["points"]
        ],
    )
    build = scaling["points"][0]["build_seconds_median"]
    return "\n\n".join(
        [
            _machine_section(benchmark["machine"]),
            "**Single-thread comparison** (all motif families; times exclude file loading; kernel "
            "time includes building the CSR).\n\n" + baselines,
            f"**Where the speedup comes from** (one thread, median of "
            f"{benchmark['repeats_per_measurement']} runs, same worlds as the naive comparison).\n\n" + ablation,
            f"**Strong scaling** on {scaling['edges']:,} edges and {scaling['accounts']:,} accounts "
            f"(fastest of {benchmark['repeats_per_measurement']} runs; serial CSR build of {build:.2f} s "
            "excluded from count time).\n\n" + strong + "\n\n![Strong scaling](results/strong_scaling.svg)",
        ]
    )


def _detection_section(detection: dict) -> str:
    worlds = detection["worlds"]
    config = detection["config"]
    n = len(worlds)
    edges = sum(w["num_edges"] for w in worlds) / n
    rate = sum(w["illicit_rate"] for w in worlds) / n
    test_positive = sum(w["test_illicit_edges"] for w in worlds) / n
    prevalence = sum(w["test_prevalence"] for w in worlds) / n
    motif_seconds = sum(w["motif_extraction_seconds"] for w in worlds) / n

    context = (
        f"Synthetic data only. {n} independently generated worlds (one per seed), on average "
        f"{edges:,.0f} edges with {rate:.2%} illicit; the test period holds {test_positive:.0f} illicit "
        f"edges on average, so a random ranking scores AUPRC {prevalence:.4f}. Intervals are 95% "
        f"Student-t over seeds. F1 uses the threshold that reaches precision "
        f"{config['target_precision']:.2f} on validation. Motif extraction for all three snapshots took "
        f"{motif_seconds:.2f} s per world on {config['torch_threads']} threads, not included in training time."
    )

    labels = {
        "tabular": "(a) Tabular, basic features",
        "gnn": "(b) GraphSAGE, 2 layers",
        "tabular+motifs": "(c) Tabular + motifs",
        "gnn+motifs": "(d) GraphSAGE + motifs",
        "gnn_deep": "GraphSAGE, 4 layers, no motifs",
    }
    models = detection["models"]
    main = _table(
        ["Model", "AUPRC", "F1 at precision target", "Test precision", "Test recall", "Training time (s)"],
        [
            [
                label,
                _interval(models[name]["auprc"]),
                _interval(models[name]["f1_at_precision"]),
                _interval(models[name]["test_precision_at_threshold"]),
                _interval(models[name]["test_recall_at_threshold"]),
                _interval(models[name]["train_seconds"], 1),
            ]
            for name, label in labels.items()
        ],
    )

    paired = _table(
        ["Comparison", "Metric", "Mean difference", "Interval excludes 0"],
        [
            [
                f"{row['model']} minus {row['baseline']}",
                "AUPRC" if row["metric"] == "auprc" else "F1",
                f"{row['mean']:+.3f} ± {row['ci95_half_width']:.3f}",
                "yes" if abs(row["mean"]) > row["ci95_half_width"] else "no",
            ]
            for row in detection["paired_differences"]
        ],
    )

    typologies = sorted(models["tabular"]["per_typology_auprc"])
    per_typology = _table(
        ["Typology", *[labels[name] for name in ("tabular", "tabular+motifs", "gnn", "gnn+motifs")]],
        [
            [name, *[_interval(models[m]["per_typology_auprc"][name], 2) for m in ("tabular", "tabular+motifs", "gnn", "gnn+motifs")]]
            for name in typologies
        ],
    )

    sections = [
        context,
        "**Detection on the test period.**\n\n" + main,
        "**Paired differences within each seed.**\n\n" + paired,
        "**AUPRC by typology** (each typology against legitimate traffic).\n\n" + per_typology,
    ]
    if detection["held_out"]:
        sections.append(_held_out_section(detection))
    if detection.get("cycle_ablation"):
        sections.append(_cycle_ablation_section(detection["cycle_ablation"]))
    return "\n\n".join(sections)


def _held_out_section(detection: dict) -> str:
    worlds = detection["worlds"]
    held_rows = []
    for typology, block in detection["held_out"].items():
        held_rows.append(
            [typology, *[_interval(block["models"][m]["auprc"]) for m in ("tabular", "tabular+motifs", "gnn", "gnn+motifs")]]
        )
    held_out = _table(["Held-out typology", "(a) Tabular", "(c) Tabular + motifs", "(b) GraphSAGE", "(d) GraphSAGE + motifs"], held_rows)

    held_paired_rows = []
    for typology, block in detection["held_out"].items():
        for row in block["paired_differences"]:
            if row["metric"] == "auprc":
                held_paired_rows.append(
                    [
                        typology,
                        f"{row['model']} minus {row['baseline']}",
                        f"{row['mean']:+.3f} ± {row['ci95_half_width']:.3f}",
                        "yes" if abs(row["mean"]) > row["ci95_half_width"] else "no",
                    ]
                )
    held_paired = _table(["Held-out typology", "Comparison", "AUPRC difference", "Interval excludes 0"], held_paired_rows)

    cycle_edges = sum(w["train_cycle_edges"] for w in worlds)
    illicit_all = sum(w["train_cycle_edges_illicit"] for w in worlds)
    illicit_masked = sum(w["train_cycle_edges_illicit_without_cycle_typology"] for w in worlds)
    cycle_evidence = (
        f"Training edges lying on at least one temporal cycle, pooled over seeds: {cycle_edges:,}. "
        f"Labeled illicit: {illicit_all:,} ({illicit_all / cycle_edges:.1%}). With the cycle typology "
        f"held out: {illicit_masked:,} ({illicit_masked / cycle_edges:.1%})."
    )

    return "\n\n".join(
        [
            "**Held-out typology.** Edges of the typology are removed from the training loss and from "
            "validation model selection. AUPRC ranks that typology against legitimate test traffic.\n\n" + held_out,
            held_paired,
            cycle_evidence,
        ]
    )


def _cycle_ablation_section(ablation: dict) -> str:
    rows = [
        [
            row["variant"],
            _interval(row["auprc"]),
            f"{row['minus_baseline']['mean']:+.3f} ± {row['minus_baseline']['ci95_half_width']:.3f}",
            "yes" if abs(row["minus_baseline"]["mean"]) > row["minus_baseline"]["ci95_half_width"] else "no",
        ]
        for row in ablation["variants"]
    ]
    return (
        "**Held-out cycle ablation.** Every variant is trained with the cycle typology held out and "
        "scored on it as above; differences are paired within seed against the same model family "
        "without motifs. \"Legitimate cycle edges unlabeled\" also removes legitimate training and "
        "validation edges that lie on a temporal cycle from the loss and from model selection.\n\n"
        + _table(["Variant", "AUPRC", "Minus no-motif model", "Interval excludes 0"], rows)
    )


def _coverage_section(planted: dict, adversarial: dict) -> str:
    rows = []
    for label, detection in (("planted (generator.py)", planted), ("adversarial (adversarial.py)", adversarial)):
        worlds = detection["worlds"]
        illicit = sum(w["train_illicit_edges"] for w in worlds)
        rows.append(
            [
                label,
                f"{illicit:,}",
                f"{sum(w['train_illicit_on_cycle'] for w in worlds) / illicit:.1%}",
                f"{sum(w['train_illicit_on_scatter_gather'] for w in worlds) / illicit:.1%}",
                f"{sum(w['train_legitimate_on_cycle_rate'] for w in worlds) / len(worlds):.1%}",
                f"{sum(w['train_legitimate_on_scatter_gather_rate'] for w in worlds) / len(worlds):.1%}",
            ]
        )
    return (
        "**How often illicit edges match a counted motif** (training snapshots, pooled over seeds; "
        "scatter-gather means a nonzero sg_scatter or sg_gather count).\n\n"
        + _table(
            ["Generator", "Illicit edges", "Illicit on a cycle", "Illicit in scatter-gather", "Legitimate on a cycle", "Legitimate in scatter-gather"],
            rows,
        )
    )


def render_results_markdown(results: dict) -> str:
    return "\n\n".join(
        [
            "### Kernel performance",
            _performance_section(results["benchmark"]),
            "### Detection on planted typologies",
            _detection_section(results["detection"]),
            "### Detection on the adversarial generator",
            "Same seeds, world sizes, legitimate traffic, splits and training as above. The illicit "
            "edges come from `cyclesieve/adversarial.py`: a hop-by-hop money-movement process with "
            "heavy-tailed delays, forwarding before receipt, off-ledger legs and reuse of existing "
            "relationships, specified without reference to the motif definitions.",
            _detection_section(results["adversarial_detection"]),
            _coverage_section(results["detection"], results["adversarial_detection"]),
            f"Complete pipeline wall time for this run: {results['pipeline_seconds'] / 60:.1f} minutes "
            "(benchmarks and detection; excludes environment setup, compilation and tests).",
        ]
    )


def update_readme(readme: Path, results: dict) -> None:
    text = readme.read_text()
    begin = text.index(BEGIN_MARKER) + len(BEGIN_MARKER)
    end = text.index(END_MARKER)
    readme.write_text(text[:begin] + "\n\n" + render_results_markdown(results) + "\n\n" + text[end:])


def strong_scaling_svg(points: list[dict]) -> str:
    """Measured speedup against the ideal line, with light and dark palettes."""
    width, height = 640, 380
    left, right, top, bottom = 58, 118, 28, 52
    plot_width = width - left - right
    plot_height = height - top - bottom
    max_threads = max(p["threads"] for p in points)

    def x(threads: float) -> float:
        return left + plot_width * (threads - 1) / max(1, max_threads - 1)

    def y(speedup: float) -> float:
        return top + plot_height * (1 - (speedup - 1) / max(1, max_threads - 1))

    grid = []
    for tick in sorted({1, *range(2, max_threads + 1, 2)}):
        grid.append(f'<line class="grid" x1="{left}" x2="{left + plot_width}" y1="{y(tick):.1f}" y2="{y(tick):.1f}"/>')
        grid.append(f'<text class="tick" x="{left - 10}" y="{y(tick) + 4:.1f}" text-anchor="end">{tick}</text>')
    x_ticks = [
        f'<text class="tick" x="{x(p["threads"]):.1f}" y="{top + plot_height + 22}" text-anchor="middle">{p["threads"]}</text>'
        for p in points
    ]
    path = " ".join(f'{"M" if i == 0 else "L"}{x(p["threads"]):.1f},{y(p["speedup"]):.1f}' for i, p in enumerate(points))
    markers = [
        f'<circle class="measured-dot" cx="{x(p["threads"]):.1f}" cy="{y(p["speedup"]):.1f}" r="5">'
        f'<title>{p["threads"]} threads: {p["speedup"]:.2f}x speedup, {p["count_seconds_best"]:.2f} s</title></circle>'
        for p in points
    ]
    last = points[-1]
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">
<title id="title">Strong scaling of the motif kernel</title>
<desc id="desc">Measured speedup reaches {last['speedup']:.2f} times at {last['threads']} threads, compared with ideal linear speedup.</desc>
<style>
svg {{ --surface: #fcfcfb; --ink: #0b0b0b; --muted: #52514e; --grid: #e4e3df; --series: #2a78d6; font-family: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }}
@media (prefers-color-scheme: dark) {{ svg {{ --surface: #1a1a19; --ink: #f0efec; --muted: #c3c2b7; --grid: #383835; --series: #3987e5; }} }}
.surface {{ fill: var(--surface); }}
.grid {{ stroke: var(--grid); stroke-width: 1; }}
.tick {{ fill: var(--muted); font-size: 12px; }}
.axis-label {{ fill: var(--muted); font-size: 13px; }}
.direct {{ fill: var(--ink); font-size: 13px; }}
.ideal {{ stroke: var(--muted); stroke-width: 1.5; stroke-dasharray: 5 5; fill: none; }}
.measured {{ stroke: var(--series); stroke-width: 2; fill: none; stroke-linejoin: round; stroke-linecap: round; }}
.measured-dot {{ fill: var(--series); stroke: var(--surface); stroke-width: 2; }}
</style>
<rect class="surface" width="{width}" height="{height}"/>
{''.join(grid)}
{''.join(x_ticks)}
<line class="ideal" x1="{x(1):.1f}" y1="{y(1):.1f}" x2="{x(max_threads):.1f}" y2="{y(max_threads):.1f}"/>
<path class="measured" d="{path}"/>
{''.join(markers)}
<text class="direct" x="{x(max_threads) + 10:.1f}" y="{y(max_threads) + 4:.1f}">Ideal</text>
<text class="direct" x="{x(last['threads']) + 10:.1f}" y="{y(last['speedup']) + 4:.1f}">Measured {last['speedup']:.1f}x</text>
<text class="axis-label" x="{left + plot_width / 2:.1f}" y="{height - 12}" text-anchor="middle">Threads</text>
<text class="axis-label" transform="translate(16 {top + plot_height / 2:.1f}) rotate(-90)" text-anchor="middle">Speedup over one thread</text>
</svg>
"""
