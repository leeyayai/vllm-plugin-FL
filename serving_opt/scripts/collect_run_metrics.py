"""Collect one serving run (metrics, GPU util, iterations, optional warmup-window profiler & trace summary)."""

import argparse
import csv
import gzip
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from urllib.request import Request, urlopen

from parse_iter import load as load_iterations


HERE = Path(__file__).resolve().parent
METRICS = {
    "running_requests": ("vllm:num_requests_running", "num_requests_running"),
    "waiting_requests": ("vllm:num_requests_waiting", "num_requests_waiting"),
    "kv_cache_usage_pct": (
        "vllm:kv_cache_usage_perc",
        "vllm:gpu_cache_usage_perc",
        "kv_cache_usage_perc",
        "gpu_cache_usage_perc",
    ),
    "prompt_tokens_total": ("vllm:prompt_tokens_total", "prompt_tokens_total"),
    "generation_tokens_total": ("vllm:generation_tokens_total", "generation_tokens_total"),
}
SAMPLE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{.*\})?\s+([^\s]+)(?:\s+[^\s]+)?$")
CATEGORIES = {
    "attention": ("flash", "fmha", "attention", "mha"),
    "GEMM": ("gemm", "matmul", "linear", "mm_kernel", "aten::mm", "addmm", "bmm"),
    "RMSNorm": ("rms", "layer_norm", "layernorm"),
    "RoPE": ("rotary", "rope"),
    "SiLU": ("silu", "swiglu", "gelu", "act_quant"),
    "sampler": ("top_p_mask", "softmax", "topk", "sort", "argmax", "multinomial", "sampl"),
}
TARGET_KERNELS = (
    "_top_p_mask_kernel",
    "_fused_silu_and_mul_kernel",
    "silu_and_mul",
    "fused_add_rms_norm",
    "rms_norm",
    "rotary",
    "flash_fwd_splitkv",
    "linear_kernel",
    "mm_kernel",
)


def write_csv(path, rows, fields):
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_metrics(text):
    values = {}
    for line in text.splitlines():
        match = SAMPLE.match(line)
        if match:
            name, value = match.groups()
            metric_name = name.split(":", 1)[-1]
            values.setdefault(name, []).append(float(value))
            if metric_name != name:
                values.setdefault(metric_name, []).append(float(value))
    row = {}
    for field, aliases in METRICS.items():
        found = next((values[name] for name in aliases if name in values), None)
        if found is not None:
            row[field] = max(found) * 100 if field == "kv_cache_usage_pct" else sum(found)
    return row


def gpu_samples(command):
    result = subprocess.run(command, capture_output=True, text=True, timeout=5, check=True)
    if "nvidia-smi" in Path(command[0]).name:
        return [float(line.strip().split(",")[0]) for line in result.stdout.splitlines() if line.strip()]
    return [
        float(match.group(1))
        for line in result.stdout.splitlines()
        if (match := re.search(r"(\d+(?:\.\d+)?)\s*%", line))
    ]


def collect_samples(args, output_dir, stop):
    started = time.monotonic()
    gpu_command = (
        shlex.split(args.gpu_command)
        if args.gpu_command
        else (
            ["mx-smi"]
            if shutil.which("mx-smi")
            else ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]
        )
    )
    with (output_dir / "metrics.csv").open("w", newline="") as output, (
        output_dir / "metrics_raw.jsonl"
    ).open("w") as raw:
        writer = csv.DictWriter(
            output,
            fieldnames=[
                "timestamp",
                "elapsed_s",
                *METRICS,
                "gpu_utilization_pct",
                "gpu_utilization_by_device",
                "errors",
            ],
        )
        writer.writeheader()
        while True:
            tick = time.monotonic()
            row = {"timestamp": time.time(), "elapsed_s": tick - started}
            errors = []
            try:
                with urlopen(args.base_url.rstrip("/") + "/metrics", timeout=5) as response:
                    text = response.read().decode()
                row.update(parse_metrics(text))
                raw.write(json.dumps({"timestamp": row["timestamp"], "metrics": text}) + "\n")
                raw.flush()
            except Exception as error:
                errors.append(f"metrics: {error}")
            try:
                utilization = gpu_samples(gpu_command)
                if utilization:
                    row["gpu_utilization_pct"] = sum(utilization) / len(utilization)
                    row["gpu_utilization_by_device"] = json.dumps(utilization)
                else:
                    errors.append("GPU: no utilization values found")
            except Exception as error:
                errors.append(f"GPU: {error}")
            row["errors"] = "; ".join(errors)
            writer.writerow(row)
            output.flush()
            if stop.is_set():
                break
            stop.wait(max(0, args.interval - (time.monotonic() - tick)))


def stop_process(process):
    if process is not None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def summarize_trace(trace_dir, output_dir):
    """Aggregate Chrome traces into kernels.csv, operator_categories.csv, and kernel_summary.json."""
    kernels = {}
    cpu_ops = {}
    regression = {
        "memcpy_dtoh_pageable_calls": 0,
        "memcpy_dtoh_pageable_ms": 0.0,
        "aten_sort_calls": 0,
        "aten_sort_cpu_ms": 0.0,
        "aten_copy_calls": 0,
        "aten_copy_cpu_ms": 0.0,
    }
    traces = sorted(set(trace_dir.glob("**/*.pt.trace.json*")) | set(trace_dir.glob("**/*.json.gz")))
    total_events = 0
    total_kernel_events = 0

    for path in traces:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt") as source:
            events = json.load(source).get("traceEvents", [])
        total_events += len(events)
        rel = str(path.relative_to(trace_dir))
        for event in events:
            if event.get("ph") != "X":
                continue
            cat = event.get("cat", "")
            name = event.get("name", "")
            dur_ms = event.get("dur", 0.0) / 1000.0

            if cat == "kernel":
                total_kernel_events += 1
                key = (rel, name)
                row = kernels.setdefault(key, {"trace": rel, "name": name, "calls": 0, "cuda_ms": 0.0})
                row["calls"] += 1
                row["cuda_ms"] += dur_ms
            elif cat == "cpu_op":
                row = cpu_ops.setdefault(name, {"name": name, "calls": 0, "cpu_ms": 0.0})
                row["calls"] += 1
                row["cpu_ms"] += dur_ms
                if name == "aten::sort":
                    regression["aten_sort_calls"] += 1
                    regression["aten_sort_cpu_ms"] += dur_ms
                elif name == "aten::copy_":
                    regression["aten_copy_calls"] += 1
                    regression["aten_copy_cpu_ms"] += dur_ms

            if "Memcpy DtoH" in name and "Pageable" in name:
                regression["memcpy_dtoh_pageable_calls"] += 1
                regression["memcpy_dtoh_pageable_ms"] += dur_ms

    rows = sorted(kernels.values(), key=lambda row: -row["cuda_ms"])
    categories = {}
    for row in rows:
        category = next(
            (cat for cat, words in CATEGORIES.items() if any(word in row["name"].lower() for word in words)),
            "other",
        )
        row["category"] = category
        categories[category] = categories.get(category, 0.0) + row["cuda_ms"]

    write_csv(output_dir / "kernels.csv", rows, ["trace", "name", "calls", "cuda_ms", "category"])
    write_csv(
        output_dir / "operator_categories.csv",
        [{"category": name, "cuda_ms": round(duration, 3)} for name, duration in sorted(categories.items(), key=lambda kv: -kv[1])],
        ["category", "cuda_ms"],
    )

    target_counts = {
        target: sum(row["calls"] for row in rows if target in row["name"])
        for target in TARGET_KERNELS
    }
    cpu_sorted = sorted(cpu_ops.values(), key=lambda row: -row["cpu_ms"])
    summary = {
        "trace_files": [str(p.relative_to(trace_dir)) for p in traces],
        "event_count": total_events,
        "kernel_event_count": total_kernel_events,
        "target_kernel_counts": target_counts,
        "regression_watch": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in regression.items()},
        "top_kernels": [
            {"name": r["name"], "calls": r["calls"], "cuda_ms": round(r["cuda_ms"], 3), "category": r["category"]}
            for r in rows[:20]
        ],
        "top_cpu_ops": [
            {"name": r["name"], "calls": r["calls"], "cpu_ms": round(r["cpu_ms"], 3)}
            for r in cpu_sorted[:15]
        ],
        "scope": "Initial warmup profiling window (max_iterations); does not include valid scored rounds.",
    }
    (output_dir / "kernel_summary.json").write_text(json.dumps(summary, indent=2))
    return {
        "trace_files": len(traces),
        "kernel_groups": len(rows),
        "regression_watch": summary["regression_watch"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:9031")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--client-cwd", type=Path, help="Working directory for the benchmark client command")
    parser.add_argument("--interval", type=float, default=1)
    parser.add_argument("--gpu-command", help="mx-smi or nvidia-smi utilization query")
    parser.add_argument("--server-log", type=Path, help="Existing server log; only newly appended iterations are included")
    parser.add_argument("--launch-server", nargs="+", help="Server argv, e.g. --launch-server vllm serve MODEL")
    parser.add_argument("--startup-timeout", type=float, default=900)
    parser.add_argument("--trace-dir", type=Path, help="Existing profiler trace directory to summarize")
    parser.add_argument("--profile-operators", action="store_true", help="Capture warmup-window torch profiler trace")
    parser.add_argument("--profile-iterations", type=int, default=100)
    parser.add_argument("--keep-traces", action="store_true", help="Keep raw Chrome traces after aggregation")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="Workload command following --")
    args = parser.parse_args()
    args.command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not args.command or args.interval <= 0:
        parser.error("Provide a workload command after -- and a positive interval")
    if args.profile_operators and not args.launch_server and not args.trace_dir:
        parser.error("--profile-operators without --launch-server requires --trace-dir pointing to the server's torch_profiler_dir")

    output_dir = (args.output_dir or HERE.parent / "runs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"RESULT_DIR={output_dir}", flush=True)

    server = client = sampler = None
    stop = threading.Event()
    server_log = args.server_log
    log_offset = server_log.stat().st_size if server_log and server_log.exists() else 0
    manifest = {
        "command": args.command,
        "base_url": args.base_url,
        "interval_s": args.interval,
        "started_at": time.time(),
    }
    returncode = 1
    try:
        if args.launch_server:
            server_log = output_dir / "server.log"
            log_offset = 0
            command = list(args.launch_server)
            if "--enable-logging-iteration-details" not in command:
                command.append("--enable-logging-iteration-details")
            if args.profile_operators:
                if "--profiler-config" in command:
                    raise ValueError("Do not supply --profiler-config together with --profile-operators")
                command += [
                    "--profiler-config",
                    json.dumps(
                        {
                            "profiler": "torch",
                            "torch_profiler_dir": str(output_dir / "traces"),
                            "torch_profiler_with_stack": False,
                            "torch_profiler_dump_cuda_time_total": True,
                            "ignore_frontend": True,
                            "max_iterations": args.profile_iterations,
                        }
                    ),
                ]
            manifest["server_command"] = command
            with server_log.open("w") as log:
                server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            deadline = time.monotonic() + args.startup_timeout
            while True:
                if server.poll() is not None:
                    raise RuntimeError(f"Server exited: {server.returncode}; see {server_log}")
                try:
                    with urlopen(args.base_url.rstrip("/") + "/health", timeout=2):
                        break
                except OSError:
                    if time.monotonic() > deadline:
                        raise TimeoutError("Server health timeout")
                    stop.wait(1)

        sampler = threading.Thread(target=collect_samples, args=(args, output_dir, stop))
        sampler.start()
        try:
            if args.profile_operators:
                with urlopen(Request(args.base_url.rstrip("/") + "/start_profile", method="POST"), timeout=120):
                    pass
            manifest["workload_started_at"] = time.time()
            client_cwd = str(args.client_cwd.resolve()) if args.client_cwd else None
            with (output_dir / "client.log").open("w") as log:
                client = subprocess.Popen(
                    args.command,
                    cwd=client_cwd,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                returncode = client.wait()
            manifest["workload_finished_at"] = time.time()
        finally:
            if args.profile_operators and (server is None or server.poll() is None):
                try:
                    with urlopen(Request(args.base_url.rstrip("/") + "/stop_profile", method="POST"), timeout=180):
                        pass
                except Exception as error:
                    manifest["stop_profile_warning"] = repr(error)
    except Exception as error:
        manifest["error"] = repr(error)
        print(f"Collection failed: {error}", file=sys.stderr)
    finally:
        stop_process(client)
        stop.set()
        if sampler:
            sampler.join()
        stop_process(server)
        manifest["returncode"] = returncode
        if server_log and server_log.exists():
            with server_log.open("rb") as source:
                source.seek(log_offset)
                (output_dir / "iteration_window.log").write_bytes(source.read())
            iterations = load_iterations(output_dir / "iteration_window.log")
        else:
            iterations = []
        write_csv(output_dir / "iterations.csv", iterations, ["i", "ctx_req", "ctx_tok", "gen_req", "gen_tok", "ms"])
        manifest["iteration_rows"] = len(iterations)
        traces = (output_dir / "traces") if (args.profile_operators and args.launch_server) else args.trace_dir
        if traces and traces.exists():
            try:
                manifest["operators"] = summarize_trace(traces, output_dir)
                if args.profile_operators and args.launch_server and not args.keep_traces:
                    for trace in list(traces.glob("**/*.pt.trace.json*")) + list(traces.glob("**/*.json.gz")):
                        trace.unlink()
            except Exception as error:
                manifest["trace_error"] = repr(error)
        (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    plot = subprocess.run([sys.executable, str(HERE / "plot_run_metrics.py"), str(output_dir)], check=False)
    manifest["plot_returncode"] = plot.returncode
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    failed = "error" in manifest or "trace_error" in manifest or plot.returncode
    raise SystemExit(returncode or int(bool(failed)))


if __name__ == "__main__":
    main()
