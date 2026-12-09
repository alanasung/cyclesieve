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


def idle_sentence(gate: dict | None) -> str:
    if gate is None:
        return "These timings were not gated on an idle machine."
    if gate["idle_gate_passed"]:
        return (f"Timing started after the idle check passed (1-minute load {gate['load_1min']:.2f}, "
                f"under 2.0; AC power: {'yes' if gate['ac_power'] else 'unknown'}).")
    return (f"The machine never became idle within {gate['waited_seconds'] / 60:.0f} minutes (1-minute load "
            f"{gate['load_1min']:.2f}, AC power: {gate['ac_power']}), so these timings were taken under load.")


def _machine_section(machine: dict, gate: dict | None) -> str:
    return idle_sentence(gate) + " " + (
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
            _machine_section(benchmark["machine"], benchmark.get("idle_gate")),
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
            f"Complete pipeline wall time for the run that produced the detection results: "
            f"{results['pipeline_seconds'] / 60:.1f} minutes (benchmarks and detection; excludes environment "
            "setup, compilation and tests)."
            + (" The kernel performance tables were re-measured afterwards with `--mode benchmarks`; "
               "detection results are unchanged from that run." if "idle_gate" in results["benchmark"] else ""),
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


# ---------------------------------------------------------------------------------------------
# Elliptic study and aggregation benchmark, rendered from results/elliptic.json and
# results/aggregation.json into their own marked README sections.

ELLIPTIC_MARKERS = ("<!-- BEGIN ELLIPTIC RESULTS -->", "<!-- END ELLIPTIC RESULTS -->")
AGGREGATION_MARKERS = ("<!-- BEGIN AGGREGATION RESULTS -->", "<!-- END AGGREGATION RESULTS -->")
_ELLIPTIC_MODELS = (
    ("logistic_regression", "Logistic regression"),
    ("random_forest", "Random forest (50 trees)"),
    ("mlp", "MLP"),
    ("gcn", "GCN, 2 layers"),
    ("sage", "Directed GraphSAGE, 2 layers"),
)


def _maybe_interval(summary: dict, digits: int = 3) -> str:
    if summary["n"] < 2:
        return f"{summary['mean']:.{digits}f}"
    return _interval(summary, digits)


def render_elliptic_markdown(results: dict) -> str:
    data = results["dataset"]
    config = results["config"]
    intro = (
        f"Real data: {data['nodes']:,} Bitcoin transactions and {data['edges']:,} payment edges from the "
        f"Elliptic data set (Weber et al., 2019), downloaded from the PyTorch Geometric mirror without login. "
        f"Training uses the labelled transactions of time steps {data['train_steps'][0]} to {data['train_steps'][1]} "
        f"({data['train_illicit']:,} illicit, {data['train_licit']:,} licit); testing uses steps "
        f"{data['test_steps'][0]} to {data['test_steps'][1]} ({data['test_illicit']:,} illicit, "
        f"{data['test_licit']:,} licit). F1, precision and recall are for the illicit class at probability "
        f"0.5, as in the paper. \"Local\" is the 93 per-transaction features; \"all\" adds the 72 features "
        f"aggregated over one-hop neighbors; the time-step column is not a model input. Neural models train "
        f"full-batch for {config['epochs']} epochs at learning rate {config['learning_rate']} with hidden size "
        f"{config['hidden_dim']} and illicit class weight {config['illicit_weight']}, fixed before any test "
        f"result was seen; intervals are 95% Student-t over {len(config['seeds'])} seeds (logistic regression "
        f"is deterministic). Graph models aggregate through the C++ kernel."
    )
    rows = []
    for key, label in _ELLIPTIC_MODELS:
        for feature_set in ("local", "all"):
            s = results["models"][f"{key}/{feature_set}"]
            rows.append([
                label, feature_set,
                _maybe_interval(s["illicit_f1"]), _maybe_interval(s["illicit_precision"]),
                _maybe_interval(s["illicit_recall"]), _maybe_interval(s["auprc"]),
                _maybe_interval(s["f1_before_shutdown"]), _maybe_interval(s["f1_from_shutdown"]),
                f"{s['seconds']['mean']:.1f}",
            ])
    main = _table(
        ["Model", "Features", "Illicit F1", "Precision", "Recall", "AUPRC", "F1, steps 35-42", "F1, steps 43-49", "Train time (s)"],
        rows,
    )
    counts = data["test_counts_by_step"]
    step_rows = []
    for step in sorted(counts, key=int):
        step_rows.append([
            step, f"{counts[step]['illicit']}",
            *[f"{results['models'][f'{key}/all']['f1_by_step'][step]:.2f}" for key, _ in _ELLIPTIC_MODELS],
        ])
    by_step = _table(["Test step", "Illicit", *[label for _, label in _ELLIPTIC_MODELS]], step_rows)
    checks = results["backend_check"]
    check = " ".join(
        f"{name.upper()} seed 0 on all features: illicit F1 {c['illicit_f1_csr']:.4f} through the C++ kernel and "
        f"{c['illicit_f1_torch']:.4f} through `index_add_`; training took {c['train_seconds_csr']:.1f} s and "
        f"{c['train_seconds_torch']:.1f} s."
        for name, c in checks.items()
    )
    load = results["load_average_1min"]
    return "\n\n".join([
        intro,
        main,
        "**Illicit F1 by test step** (features: all; mean over seeds). The paper reports that models "
        "stop detecting illicit transactions after a dark market shutdown around step 43.",
        by_step,
        f"**Same model, two aggregation backends.** {check} The F1 values differ slightly because the "
        "backends add floating-point numbers in different orders and training amplifies the rounding. "
        "The time ratio is not a clean measurement: the runs happened minutes apart, without the idle "
        f"gate (1-minute load {load['start']:.1f} at the start of the study, {load['end']:.1f} at the end), "
        "partly on battery. The aggregation benchmark above is the controlled comparison.",
    ])


def _ms(seconds: float) -> str:
    return f"{seconds * 1e3:,.1f} ms" if seconds < 10 else f"{seconds:,.2f} s"


def render_aggregation_markdown(results: dict) -> str:
    machine = results["machine"]
    loads = [t["load_1min_after"] for g in results["graphs"] for t in g["timings"]]
    intro = (
        f"{idle_sentence(results['idle_gate'])} Highest 1-minute load seen after any measurement: "
        f"{max(loads):.2f}. {machine['cpu']}, {machine['compiler']}, PyTorch {results['torch']}. Each time is the "
        f"median of {results['repeats']} runs after one warm-up. All methods compute the same mean "
        f"aggregation; outputs and gradients matched `index_add_` within rtol 1e-4 and atol 1e-5 on every graph "
        f"and width (largest absolute difference "
        f"{max(v[k] for g in results['graphs'] for d in g['correctness'].values() for v in d.values() for k in v):.1e})."
    )
    graphs = _table(
        ["Graph", "Nodes", "Edges", "Max in-degree"],
        [[g["name"], f"{g['nodes']:,}", f"{g['edges']:,}", f"{g['max_in_degree']:,}"] for g in results["graphs"]],
    )
    kernel = "csr kernel, tile 32"
    rows = []
    for g in results["graphs"]:
        cells: dict = {}
        for t in g["timings"]:
            cells.setdefault((t["dim"], t["threads"], t["pass"]), {})[t["method"]] = t["median_seconds"]
        for (dim, threads, pass_name), times in sorted(cells.items(), key=lambda kv: (kv[0][2], kv[0][0], kv[0][1])):
            torch_times = {m: s for m, s in times.items() if not m.startswith("csr kernel")}
            best = min(torch_times, key=torch_times.get)
            rows.append([
                g["name"], pass_name, str(dim), str(threads), _ms(times[kernel]), _ms(times[REFERENCE_METHOD]),
                f"`{best}`, {_ms(torch_times[best])}", f"{torch_times[best] / times[kernel]:.2f}x",
            ])
    summary = _table(
        ["Graph", "Pass", "Width", "Threads", "C++ kernel (tile 32)", "`index_add_`", "Fastest PyTorch path", "Kernel speedup over it"],
        rows,
    )
    tile_rows = []
    for g in results["graphs"]:
        for dim in sorted({t["dim"] for t in g["timings"]}):
            times = {t["method"]: t["median_seconds"] for t in g["timings"]
                     if t["dim"] == dim and t["threads"] == 4 and t["pass"] == "forward"}
            tile_rows.append([g["name"], str(dim), *[_ms(times[f"csr kernel, {v}"]) for v in ("untiled", "tile 32", "tile 64")]])
    tiles = _table(["Graph", "Width", "Untiled", "Tile 32", "Tile 64"], tile_rows)
    return "\n\n".join([
        intro, graphs,
        "**C++ kernel against PyTorch.** Speedup is the fastest PyTorch path's time divided by the kernel's; "
        "below 1.00x means PyTorch was faster.",
        summary,
        "**Feature tiling** (forward, 4 threads).",
        tiles,
    ])


REFERENCE_METHOD = "index_add_"


def _replace_section(text: str, markers: tuple[str, str], body: str) -> str:
    begin = text.index(markers[0]) + len(markers[0])
    end = text.index(markers[1])
    return text[:begin] + "\n\n" + body + "\n\n" + text[end:]


def update_readme_sections(readme: Path, results_dir: Path) -> None:
    """Re-renders every README section whose results file exists."""
    import json

    text = readme.read_text()
    for name, markers, render in (
        ("elliptic.json", ELLIPTIC_MARKERS, render_elliptic_markdown),
        ("aggregation.json", AGGREGATION_MARKERS, render_aggregation_markdown),
    ):
        path = results_dir / name
        if path.exists():
            text = _replace_section(text, markers, render(json.loads(path.read_text())))
    readme.write_text(text)


if __name__ == "__main__":
    from .kernel import REPO_ROOT

    update_readme_sections(REPO_ROOT / "README.md", REPO_ROOT / "results")
