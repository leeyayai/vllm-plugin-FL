import gzip
import json
import sys
from collections import Counter
from pathlib import Path


def main():
    output_dir = Path(sys.argv[1])
    trace_path = next((output_dir / "traces").glob("*.json.gz"))
    with gzip.open(trace_path, "rt") as trace_file:
        events = json.load(trace_file)["traceEvents"]
    kernels = [event for event in events if event.get("cat") == "kernel"]
    names = Counter(event["name"] for event in kernels)
    targets = ["_fast_rms_norm_kernel", "silu_and_mul_2d_kernel", "_metax_rope_neox_kernel"]
    result = {
        "trace": str(trace_path),
        "event_count": len(events),
        "kernel_event_count": len(kernels),
        "devices": sorted({event.get("args", {}).get("device") for event in kernels}),
        "target_kernel_counts": {target: sum(count for name, count in names.items() if target in name) for target in targets},
        "kernel_counts": dict(names.most_common()),
        "scope": "Initial profiling window of one 4K serving round; max_iterations=100, not the full round.",
    }
    assert kernels, "No device kernel events"
    with (output_dir / "kernel_summary.json").open("w") as result_file:
        json.dump(result, result_file, indent=2)
    print(json.dumps({key: value for key, value in result.items() if key != "kernel_counts"}, indent=2))
    print("Relevant executed kernels:")
    for name, count in names.items():
        if any(word in name for word in ("rms", "silu", "fused_cat", "rotary", "rope")):
            print(count, name)


if __name__ == "__main__":
    main()