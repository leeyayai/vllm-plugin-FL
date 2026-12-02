"""Verify the metax.yaml GEMM blacklist actually removes FlagGems GEMM kernels.

L1 (this file): config file -> get_flagos_blacklist() -> flag_gems.enable(unused=)
-> which kernel F.linear actually dispatches to.

The oplist is written at call time (FlagGems logging_utils puts the log inside
the public wrapper, deduped by LogOncePerLocationFilter), so it reports executed
kernels, not registered ones. Runs two child processes so neither inherits the
other's registrations.
"""

import subprocess
import sys
from pathlib import Path

CFG = "/workspace/vllm-plugin-FL/vllm_fl/dispatch/config/metax.yaml"
CHILD = r'''
import sys, torch, torch.nn.functional as F, flag_gems
mode, path, bl = sys.argv[1], sys.argv[2], sys.argv[3]
flag_gems.enable(unused=(bl.split(",") if bl else None),
                 record=True, once=True, path=path)
a = torch.randn(2048, 2048, dtype=torch.bfloat16, device="cuda")
w = torch.randn(6144, 2048, dtype=torch.bfloat16, device="cuda")
b = torch.randn(6144, dtype=torch.bfloat16, device="cuda")
F.linear(a, w, b)
torch.cuda.synchronize()
print("ROUTE", mode, "ok")
'''

GEMM = ("LINEAR", "MM", "ADDMM", "ADDMM_OUT", "BMM", "BADDMM")


def gemm_ops(path: str) -> list[str]:
    if not Path(path).exists():
        return []
    names = []
    for line in Path(path).read_text().splitlines():
        if "GEMS " not in line:
            continue
        op = line.split("GEMS ")[-1].split(",")[0].strip()
        if op in GEMM:
            names.append(op)
    return names


def run(mode: str, bl: list[str] | None) -> list[str]:
    path = f"/tmp/verify_route_{mode}.txt"
    Path(path).unlink(missing_ok=True)
    r = subprocess.run(
        [sys.executable, "-c", CHILD, mode, path, ",".join(bl or [])],
        capture_output=True, text=True, env=_ENV,
    )
    if r.returncode != 0:
        print(f"  [{mode}] FAILED\n{(r.stderr or '')[-1500:]}")
        return []
    return gemm_ops(path)


if __name__ == "__main__":
    import os
    import yaml

    sys.path.insert(0, "/workspace/vllm-plugin-FL")
    from vllm_fl.dispatch.config.utils import get_flagos_blacklist

    cfg = yaml.safe_load(open(CFG))
    bl = get_flagos_blacklist(cfg)
    want = ["linear", "mm", "addmm", "addmm_"]
    print(f"parsed flagos_blacklist: {bl}")
    missing = [w for w in want if w not in (bl or [])]
    print(f"GEMM ops missing from yaml: {missing or 'none'}")

    _ENV = dict(os.environ)
    _ENV["PYTHONPATH"] = "/workspace/vllm-plugin-FL:/workspace/FlagGems/src"
    for k in ("VLLM_FL_FLAGOS_BLACKLIST", "VLLM_FL_FLAGOS_BLACKLIST_APPEND",
              "VLLM_FL_FLAGOS_WHITELIST"):
        _ENV.pop(k, None)

    base = run("baseline", None)
    black = run("blacklisted", bl)
    print(f"F.linear -> FlagGems kernels, no blacklist : {base or 'NONE'}")
    print(f"F.linear -> FlagGems kernels, with yaml    : {black or 'NONE'}")
    ok = "LINEAR" in base and "LINEAR" not in black
    print("L1 VERDICT:", "PASS - yaml removes the FlagGems GEMM kernel"
          if ok else "FAIL - blacklist did not change GEMM dispatch")
