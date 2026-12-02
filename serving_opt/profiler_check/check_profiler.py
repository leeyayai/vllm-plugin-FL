import json
from collections import Counter
from pathlib import Path

import torch


def capture(label, operation):
    output_dir = Path(__file__).parent
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as profile:
        for iteration in range(3):
            operation()
        torch.cuda.synchronize()
    trace_path = output_dir / f"{label}.trace.json"
    profile.export_chrome_trace(str(trace_path))
    with trace_path.open() as trace_file:
        events = json.load(trace_file)["traceEvents"]
    kernels = [event for event in events if event.get("cat") == "kernel"]
    result = {
        "label": label,
        "trace_path": str(trace_path),
        "categories": dict(Counter(event.get("cat", "") for event in events)),
        "kernel_count": len(kernels),
        "kernel_names": dict(Counter(event["name"] for event in kernels)),
        "kernel_examples": kernels[:2],
    }
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    print(f"torch={torch.__version__} device={torch.cuda.get_device_name(0)}", flush=True)
    torch.manual_seed(42)
    left = torch.randn(256, 256, device="cuda")
    right = torch.randn(256, 256, device="cuda")
    output = torch.empty_like(left)

    def multiply():
        torch.mm(left, right, out=output)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for iteration in range(3):
            multiply()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    results = [capture("eager", multiply)]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        multiply()
    torch.cuda.synchronize()
    results.append(capture("graph_replay", graph.replay))
    with (Path(__file__).parent / "results.json").open("w") as result_file:
        json.dump(results, result_file, indent=2)
    if not all(result["kernel_count"] > 0 for result in results):
        raise RuntimeError("At least one capture contains no kernel-category events")


if __name__ == "__main__":
    main()