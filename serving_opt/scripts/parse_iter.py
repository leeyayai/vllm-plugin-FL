#!/usr/bin/env python3
"""Summarise vLLM --enable-logging-iteration-details server log.

Each line looks like:
  Iteration(12): 3 context requests, 768 context tokens, 64 generation requests,
  64 generation tokens, iteration elapsed time: 41.23 ms
Prefix noise (pid, logger name, timestamp) varies, so match with regex.
"""
import re
import statistics
import sys

PAT = re.compile(
    r"Iteration\((\d+)\):\s*(\d+) context requests,\s*(\d+) context tokens,\s*"
    r"(\d+) generation requests,\s*(\d+) generation tokens,\s*"
    r"iteration elapsed time:\s*([\d.]+) ms"
)


def load(path):
    rows = []
    with open(path, errors="replace") as fh:
        for line in fh:
            m = PAT.search(line)
            if m:
                i, ctx_req, ctx_tok, gen_req, gen_tok, ms = m.groups()
                rows.append(
                    dict(
                        i=int(i),
                        ctx_req=int(ctx_req),
                        ctx_tok=int(ctx_tok),
                        gen_req=int(gen_req),
                        gen_tok=int(gen_tok),
                        ms=float(ms),
                    )
                )
    return rows


def stats(vals):
    if not vals:
        return "n=0"
    s = sorted(vals)
    return (
        f"n={len(s)} mean={statistics.mean(s):.2f} p50={s[len(s) // 2]:.2f} "
        f"p90={s[int(len(s) * 0.9)]:.2f} max={s[-1]:.2f}"
    )


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/srv_iter4k.log"
    rows = load(path)
    if not rows:
        print(f"no iteration lines found in {path}")
        print("hint: server must be started with --enable-logging-iteration-details")
        return

    print(f"iterations parsed: {len(rows)}")
    print()
    print("== per-iteration token mix (ms) ==")
    print(f"  context tokens : {stats([r['ctx_tok'] for r in rows])}")
    print(f"  gen tokens     : {stats([r['gen_tok'] for r in rows])}")
    print(f"  elapsed        : {stats([r['ms'] for r in rows])}")

    pure = [r for r in rows if r["ctx_tok"] == 0]
    mixed = [r for r in rows if r["ctx_tok"] > 0]
    print()
    print("== pure decode vs mixed ==")
    print(f"  pure decode (ctx_tok==0): {len(pure)} steps ({len(pure) / len(rows):.1%})")
    print(f"    elapsed ms: {stats([r['ms'] for r in pure])}")
    print(f"  mixed (ctx_tok>0)      : {len(mixed)} steps ({len(mixed) / len(rows):.1%})")
    print(f"    elapsed ms: {stats([r['ms'] for r in mixed])}")
    if mixed:
        print(f"    ctx_tok  : {stats([r['ctx_tok'] for r in mixed])}")

    print()
    print("== context-token histogram ==")
    buckets = {}
    for r in rows:
        b = (r["ctx_tok"] // 256) * 256
        buckets[b] = buckets.get(b, 0) + 1
    for b in sorted(buckets):
        print(f"  {b:>6}-{b + 255:<6}: {buckets[b]:>5} steps")


if __name__ == "__main__":
    main()
