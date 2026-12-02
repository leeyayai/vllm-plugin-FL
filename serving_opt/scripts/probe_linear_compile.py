"""S16 probe: does F.linear still hit FlagGems under torch.compile/inductor?

Two subprocesses, identical FlagGems enable() with record=True:
  A) eager      -> CPU dispatch -> aten::linear -> FlagGems linear
  B) compiled   -> inductor emits extern_kernels.mm -> aten::mm -> FlagGems mm?

The oplist file is written by flag_gems at *call* time (logging_utils.py uses
LogOncePerLocationFilter on the public wrapper's logger.debug), so its content
tells us which FlagGems kernels actually ran -- not which were registered.

If B shows no LINEAR (and no MM/ADDMM), the compiled path bypasses FlagGems,
which would make S15 a no-treatment experiment on the prefill GEMMs.
"""

import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHILD = r'''
import os, sys, torch, torch.nn.functional as F
mode = sys.argv[1]
path = sys.argv[2]
import flag_gems
flag_gems.enable(record=True, once=True, path=path)

M, N, K = 2048, 6144, 2048
dev = "cuda"
a = torch.randn(M, K, dtype=torch.bfloat16, device=dev)
w = torch.randn(N, K, dtype=torch.bfloat16, device=dev)
b = torch.randn(N, dtype=torch.bfloat16, device=dev)

def run(a, w, b):
    return F.linear(a, w, b)

if mode == "compiled":
    run = torch.compile(run, backend="inductor")

for _ in range(3):                 # warmup / trigger compile
    out = run(a, w, b)
torch.cuda.synchronize()
print("MODE", mode, "ok", tuple(out.shape))
'''


def run_child(mode: str, path: str) -> str:
    Path(path).unlink(missing_ok=True)
    t0 = time.time()
    r = subprocess.run(
        [sys.executable, "-c", CHILD, mode, path],
        capture_output=True, text=True,
    )
    dt = time.time() - t0
    print(f"--- child mode={mode} rc={r.returncode} {dt:.1f}s ---")
    print((r.stdout or "").strip()[-800:])
    if r.returncode != 0:
        print((r.stderr or "").strip()[-2500:])
    txt = Path(path).read_text() if Path(path).exists() else ""
    ops = [ln.split("GEMS ")[-1].strip() for ln in txt.splitlines() if "GEMS " in ln]
    print(f"    oplist: {len(ops)} ops -> {ops}")
    # match on prefix: the addmm log appends "[shape info]: ..." after the op name
    gemm = [o.split(",")[0] for o in ops
            if o.upper().split(",")[0].strip() in
            ("LINEAR", "MM", "ADDMM", "ADDMM_OUT", "BMM", "BADDMM")]
    print(f"    GEMM-family ops called: {gemm or 'NONE'}")
    return ",".join(gemm) if gemm else "NONE"


if __name__ == "__main__":
    a = run_child("eager", "/tmp/probe_eager.txt")
    b = run_child("compiled", "/tmp/probe_compiled.txt")
    print()
    print(f"eager    : {a}")
    print(f"compiled : {b}")
    print("VERDICT  :",
          "compiled BYPASSES FlagGems linear" if b == "NONE"
          else "compiled still routes through FlagGems")
