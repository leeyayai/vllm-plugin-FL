"""Render collected CSV metrics with an offscreen matplotlib backend."""

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
from html import escape


def read_csv(path):
    if not path.exists():
        return []
    with path.open() as source:
        return list(csv.DictReader(source))


def percentile(values, quantile):
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def write_svg(path, title, series, y_label):
    width, height = 1200, max(260, 70 + 34 * max((len(points) for _, points in series), default=1))
    left, right, top, bottom = 240, 30, 48, 36
    values = [value for _, points in series for value in points]
    maximum = max(values, default=1) or 1
    colors = ("#087e8b", "#ff5a5f", "#3c91e6", "#f4a261", "#6a994e", "#9b5de5")
    elements = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
                '<rect width="100%" height="100%" fill="white"/>',
                f'<text x="{left}" y="28" font-family="sans-serif" font-size="18" font-weight="bold">{escape(title)}</text>',
                f'<text x="12" y="{top + 16}" font-family="sans-serif" font-size="13">{escape(y_label)}</text>']
    plot_width = width - left - right
    plot_height = height - top - bottom
    for tick in range(5):
        y = top + plot_height * tick / 4
        elements.extend((f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#ddd"/>',
                         f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end" font-family="sans-serif" font-size="11">{maximum*(1-tick/4):.2f}</text>'))
    for index, (name, points) in enumerate(series):
        coords = []
        for point_index, value in enumerate(points):
            x = left + plot_width * point_index / max(len(points) - 1, 1)
            y = top + plot_height * (1 - value / maximum)
            coords.append(f"{x:.1f},{y:.1f}")
        color = colors[index % len(colors)]
        elements.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{" ".join(coords)}"/>')
        legend_y = top + 18 + index * 19
        elements.append(f'<text x="{left}" y="{legend_y}" font-family="sans-serif" font-size="12" fill="{color}">{escape(name)}</text>')
    elements.append("</svg>")
    path.write_text("\n".join(elements))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        plt = None

    output = args.run_dir / "plots"
    output.mkdir(exist_ok=True)
    rows = read_csv(args.run_dir / "metrics.csv")
    manifest = json.loads((args.run_dir / "manifest.json").read_text())
    start = manifest.get("workload_started_at", 0)
    finish = manifest.get("workload_finished_at", float("inf"))
    rows = [row for row in rows if start <= float(row["timestamp"]) <= finish]
    summary = {"samples": len(rows), "warnings": [], "statistics": {}}
    if not rows:
        summary["warnings"].append("No samples within workload window")
    plot_series = []
    if plt is None:
        summary["warnings"].append("matplotlib unavailable; SVG plots generated instead of PNG")
        fields = ("running_requests", "waiting_requests", "kv_cache_usage_pct", "gpu_utilization_pct",
                  "prompt_tokens_total", "generation_tokens_total")
        for field in fields:
            points = [float(row[field]) for row in rows if row.get(field)]
            if points:
                plot_series.append((field, points))
        if plot_series:
            write_svg(output / "serving_metrics.svg", "Serving metrics", plot_series, "Samples")
    else:
        figure, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True)
        panels = [
            (axes[0], ("running_requests", "waiting_requests"), "Requests"),
            (axes[1], ("kv_cache_usage_pct", "gpu_utilization_pct"), "Usage (%)"),
            (axes[2], ("prompt_tokens_total", "generation_tokens_total"), "Token counter delta"),
            (axes[3], ("prompt_tokens_total", "generation_tokens_total"), "Tokens/s (scrape delta)"),
        ]
    for axis, fields, label in panels if plt is not None else ():
        for field in fields:
            points = [(float(row["elapsed_s"]), float(row[field])) for row in rows
                      if row.get(field) and math.isfinite(float(row[field]))]
            if not points:
                summary["warnings"].append(f"Missing {field}")
                continue
            times, values = zip(*points)
            if axis is axes[2]:
                values = [value - values[0] for value in values]
            elif axis is axes[3]:
                rates = [((points[index][1] - points[index - 1][1]) /
                          (points[index][0] - points[index - 1][0]))
                         if points[index][1] >= points[index - 1][1] else float("nan")
                         for index in range(1, len(points))]
                times, values = times[1:], rates
            else:
                summary["statistics"][field] = {
                    "mean": statistics.mean(values), "p50": percentile(values, .5),
                    "p90": percentile(values, .9), "max": max(values), "samples": len(values)}
            axis.plot(times, values, label=field)
        axis.set_ylabel(label)
        axis.grid(alpha=.2)
        if axis.lines:
            axis.legend(loc="upper right")
    if plt is not None:
        axes[-1].set_xlabel("Seconds since collector start")
        figure.tight_layout()
        figure.savefig(output / "serving_metrics.png", dpi=160)
        plt.close(figure)
    utilization = [float(row["gpu_utilization_pct"]) for row in rows if row.get("gpu_utilization_pct")]
    if utilization and plt is None:
        bins = list(range(0, 111, 10))
        counts = [sum(lower <= value < lower + 10 for value in utilization) for lower in bins[:-1]]
        write_svg(output / "gpu_histogram.svg", "GPU utilization distribution", [("samples", counts)], "Count / 10% bucket")
    elif utilization:
        figure, axis = plt.subplots(figsize=(9, 4))
        axis.hist(utilization, bins=list(range(0, 111, 10)), edgecolor="white")
        stats = summary["statistics"]["gpu_utilization_pct"]
        axis.set_title("GPU utilization: " + "  ".join(f"{key}={stats[key]:.1f}%" for key in ("mean", "p50", "p90", "max")))
        axis.set_xlabel("GPU utilization (%)")
        axis.set_ylabel("Samples")
        figure.tight_layout()
        figure.savefig(output / "gpu_histogram.png", dpi=160)
        plt.close(figure)
    iterations = read_csv(args.run_dir / "iterations.csv")
    if iterations and plt is None:
        series = [(field, [int(row[field]) for row in iterations]) for field in ("ctx_tok", "gen_tok", "ctx_req", "gen_req")]
        write_svg(output / "iteration_tokens.svg", "Iteration token and request counts", series, "Count")
    elif iterations:
        figure, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
        indices = list(range(len(iterations)))
        for field in ("ctx_tok", "gen_tok"):
            axes[0].plot(indices, [int(row[field]) for row in iterations], label=field)
        for field in ("ctx_req", "gen_req"):
            axes[1].plot(indices, [int(row[field]) for row in iterations], label=field)
        axes[2].plot(indices, [float(row["ms"]) for row in iterations])
        for axis, label in zip(axes, ("Tokens / iteration", "Requests / iteration", "Elapsed (ms)")):
            axis.set_ylabel(label)
            axis.grid(alpha=.2)
        axes[0].legend()
        axes[1].legend()
        axes[-1].set_xlabel("Iteration record (worker logs may interleave)")
        figure.tight_layout()
        figure.savefig(output / "iteration_tokens.png", dpi=160)
        plt.close(figure)
        summary["iteration_types"] = {
            "mixed": sum(int(row["ctx_tok"]) > 0 and int(row["gen_tok"]) > 0 for row in iterations),
            "prefill_only": sum(int(row["ctx_tok"]) > 0 and int(row["gen_tok"]) == 0 for row in iterations),
            "decode_only": sum(int(row["ctx_tok"]) == 0 and int(row["gen_tok"]) > 0 for row in iterations),
        }
    else:
        summary["warnings"].append("No iteration details; enable --enable-logging-iteration-details and pass --server-log")
    for filename, name_field, title in (("operator_categories.csv", "category", "Captured kernel categories"),
                                        ("kernels.csv", "name", "Top captured kernels")):
        operators = sorted(read_csv(args.run_dir / filename), key=lambda row: -float(row["cuda_ms"]))[:20]
        if not operators:
            continue
        if plt is None:
            write_svg(output / filename.replace(".csv", ".svg"), title,
                      [(row[name_field], [float(row["cuda_ms"])]) for row in operators], "CUDA ms")
            continue
        figure, axis = plt.subplots(figsize=(12, 8))
        axis.barh([f"{index + 1}. {row[name_field][:90]}" for index, row in enumerate(operators)],
                  [float(row["cuda_ms"]) for row in operators])
        axis.invert_yaxis()
        axis.set_xlabel("Sum of kernel durations (ms), captured window only")
        axis.set_title(title)
        figure.tight_layout()
        figure.savefig(output / filename.replace(".csv", ".png"), dpi=160)
        plt.close(figure)
    summary["warnings"] = sorted(set(summary["warnings"]))
    (args.run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"PLOTS={output}")


if __name__ == "__main__":
    main()