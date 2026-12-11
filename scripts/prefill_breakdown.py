#!/usr/bin/env python3
"""Break one sglang-jax prefill step into cost categories, per 8,192 prompt tokens.

usage: scripts/prefill_breakdown.py TRACE.json.gz [--dev 7] [--tokens 16384] [--step 1]

TRACE is a jax profiler trace from vm_sglang.sh (profile/<mode>/prefill/...).
--dev picks the chip (7 is an expert rank under row_snake, 0 an attention rank).
--tokens is the prompt tokens in one prefill step; the scheduler log's
"Prefill batch ... #new-token" line gives it (16,384 for the diag modes).
--step picks which run_model call longer than 100 ms to analyse.
"""
import argparse
import collections
import gzip
import json

VOCAB = "151936"


def category(name, long_name):
    if name.startswith("gmm"):
        return "expert matmuls"
    if name.startswith("scatter"):
        return "reassembly (scatter-add)"
    if name.startswith(("convert_multiply_fusion", "multiply_multiply_fusion")):
        return "expert elementwise (weighting, SiLU*up)"
    if name.startswith(("all-reduce", "reduce-scatter", "reduce_scatter")):
        return "combine collective"
    if name.startswith("all-gather"):
        return "dispatch collective"
    if name.startswith("collective-permute"):
        return "point-to-point (collective-permute)"
    if name.startswith("gather"):
        return "embedding lookup" if f"[{VOCAB}," in long_name else "gather rows"
    if name.startswith("sort"):
        return "routing sort"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--dev", type=int, default=7)
    ap.add_argument("--tokens", type=int, default=16384)
    ap.add_argument("--step", type=int, default=1)
    a = ap.parse_args()

    ev = json.load(gzip.open(a.trace))["traceEvents"]
    names = {e["pid"]: e["args"]["name"] for e in ev if e.get("ph") == "M" and e["name"] == "process_name"}
    pid = next(p for p, n in names.items() if n.endswith(f"/device:TPU:{a.dev}"))
    xs = [e for e in ev if e.get("ph") == "X" and e["pid"] == pid]
    steps = sorted(
        (e for e in xs if e.get("tid") == 2 and "run_model" in e["name"] and e["dur"] > 100_000),
        key=lambda e: e["ts"],
    )
    step = steps[a.step]
    ops = sorted(
        (e for e in xs if e.get("tid") == 3 and step["ts"] <= e["ts"] < step["ts"] + step["dur"]),
        key=lambda e: (e["ts"], -e["dur"]),
    )
    self_us = collections.defaultdict(float)
    stack = []
    for o in ops:
        while stack and stack[-1]["ts"] + stack[-1]["dur"] <= o["ts"]:
            stack.pop()
        if stack:
            self_us[id(stack[-1])] -= o["dur"]
        self_us[id(o)] += o["dur"]
        stack.append(o)

    by_cat = collections.Counter()
    by_op = collections.Counter()
    for o in ops:
        long_name = o.get("args", {}).get("long_name", "")
        by_cat[category(o["name"], long_name)] += self_us[id(o)]
        by_op[o["name"].split(".")[0][:48]] += self_us[id(o)]

    scale = 8192 / a.tokens / 1000
    print(f"TPU:{a.dev} step {a.step}: {step['dur'] / 1000:.1f} ms for {a.tokens} tokens "
          f"= {step['dur'] * scale:.1f} ms per 8,192 (steps found: {[round(s['dur'] / 1000) for s in steps]})")
    print("\nper 8,192 tokens:")
    for c, us in by_cat.most_common():
        print(f"  {us * scale:7.1f} ms  {c}")
    print("\ntop ops (ms per 8,192 tokens):")
    for n, us in by_op.most_common(12):
        print(f"  {us * scale:7.1f}  {n}")


if __name__ == "__main__":
    main()
