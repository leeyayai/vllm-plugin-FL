import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
from datetime import datetime

import psutil


def main():
    if any(connection.laddr.port == 9031 and connection.status == "LISTEN"
           for connection in psutil.net_connections(kind="tcp")):
        raise RuntimeError("Port 9031 is already occupied")
    output_dir = Path("/workspace/benchmark_results/serving_opt") / datetime.now().strftime("device_trace_4k_%Y%m%d_%H%M%S")
    output_dir.mkdir()
    env = os.environ.copy()
    env.update({
        "PYTHONPATH": "/workspace/vllm-plugin-FL:/workspace/FlagGems/src:" + env.get("PYTHONPATH", ""),
        "VLLM_PLUGINS": "fl",
        "VLLM_CACHE_ROOT": str(output_dir / "vllm_cache"),
        "TORCHINDUCTOR_CACHE_DIR": str(output_dir / "inductor_cache"),
        "TRITON_CACHE_DIR": str(output_dir / "triton_cache"),
        "FLAGOS_PROBE": "1",
        "FLAGOS_PROBE_LIMIT": "20",
        "FLAGGEMS_ENABLE_OPLIST_PATH": str(output_dir / "flaggems_ops.log"),
        "PYTHONUNBUFFERED": "1",
    })
    config = {
        "profiler": "torch",
        "torch_profiler_dir": str(output_dir / "traces"),
        "torch_profiler_with_stack": False,
        "ignore_frontend": True,
        "max_iterations": 100,
    }
    server_command = ["vllm", "serve", "/workspace/MiniCPM5-2B", "--port", "9031",
                      "--served-model-name", "minicpm", "--gpu-memory-utilization", "0.85",
                      "--max-model-len", "131072", "--profiler-config", json.dumps(config)]
    spec = importlib.util.spec_from_file_location("serve_bench", "/workspace/vllm-plugin-FL/benchmarks/benchmark_throughput_serve.py")
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    client_command = bench.build_common_args("/workspace/MiniCPM5-2B", 9031, "minicpm") + [
        "--random-input-len", "4096", "--random-output-len", "1024",
        "--max-concurrency", "64", "--num-prompts", "256", "--profile",
        "--save-result", "--result-dir", str(output_dir), "--result-filename", "benchmark.json",
    ]
    (output_dir / "commands.json").write_text(json.dumps({
        "server": server_command,
        "client": client_command,
        "cache_root": env["VLLM_CACHE_ROOT"],
        "cache_environment": {name: env[name] for name in (
            "VLLM_CACHE_ROOT", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"
        )},
    }, indent=2))
    print(f"RESULT_DIR={output_dir}", flush=True)
    with (output_dir / "server.log").open("w") as server_log:
        server = subprocess.Popen(server_command, env=env, stdout=server_log, stderr=subprocess.STDOUT, start_new_session=True)
        print(f"SERVER_PID={server.pid}", flush=True)
        try:
            with (output_dir / "health.log").open("w") as health_log:
                subprocess.run(["curl", "-fsS", "--retry", "90", "--retry-all-errors",
                                "--retry-delay", "5", "--max-time", "3", "--retry-max-time", "600",
                                "http://127.0.0.1:9031/health"], stdout=health_log, stderr=health_log, check=True)
            print("Service ready; running exactly one 4K case with profiling.", flush=True)
            with (output_dir / "client.log").open("w") as client_log:
                subprocess.run(client_command, env=env, cwd=output_dir, stdout=client_log, stderr=subprocess.STDOUT, check=True)
            print("Single 4K case finished.", flush=True)
        finally:
            if server.poll() is None:
                parent = psutil.Process(server.pid)
                processes = [parent] + parent.children(recursive=True)
                server.send_signal(signal.SIGTERM)
                _, alive = psutil.wait_procs(processes, timeout=60)
                if alive:
                    print(f"Remaining service processes: {[process.pid for process in alive]}", flush=True)
                else:
                    print("Diagnostic service stopped.", flush=True)


if __name__ == "__main__":
    main()