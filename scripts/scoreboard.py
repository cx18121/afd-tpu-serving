#!/usr/bin/env python3
"""AFD vs vLLM scoreboard: throughput per workload and users, spread, GSM8K.

usage: uv run --with matplotlib scripts/scoreboard.py results/scoreboard

Reads colocated/dp2_tp4_ep_hi/sglang_w{isl}x{osl}_c{c}_r{r}.json (vLLM) and
sglang/sglang_score_afd_{chat,4k,dec}/sglang_c{c}_r{r}.json (AFD), writes
scoreboard.csv and pareto.png next to them, and prints Markdown tables.
"""
import csv
import json
import math
import statistics
import sys
from pathlib import Path

WORKLOADS = [("chat", 1024, 256), ("4k", 4096, 256), ("dec", 256, 1024)]
USERS = [16, 64, 128, 256, 384, 512]
SPREAD_FLAG = 0.03


def load(path):
    d = json.loads(path.read_text())
    assert d["failed"] == 0 and d["ended_early"] == 0, path
    return d


def point(files):
    runs = [load(f) for f in files]
    tps = [r["output_throughput"] for r in runs]
    med = statistics.median(tps)
    return {
        "tok_s": med,
        "min": min(tps),
        "max": max(tps),
        "spread": (max(tps) - min(tps)) / med,
        "per_user": statistics.median(r["per_user_tok_s"] for r in runs),
        "ttft_ms": statistics.median(r["mean_ttft_ms"] for r in runs),
        "tpot_ms": statistics.median(r["mean_tpot_ms"] for r in runs),
    }


def mcnemar(a, b):
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    z = (only_b - only_a) / math.sqrt(only_a + only_b) if only_a + only_b else 0.0
    return only_a, only_b, z


def main(root):
    root = Path(root)
    vllm_dir = root / "colocated/dp2_tp4_ep_hi"
    rows = []
    for name, isl, osl in WORKLOADS:
        afd_dir = root / f"sglang/sglang_score_afd_{name}"
        for c in USERS:
            v = point([vllm_dir / f"sglang_w{isl}x{osl}_c{c}_r{r}.json" for r in (1, 2, 3)])
            a = point([afd_dir / f"sglang_c{c}_r{r}.json" for r in (1, 2, 3)])
            rows.append({"workload": f"{name} {isl}/{osl}", "users": c, "vllm": v, "afd": a})

    with open(root / "scoreboard.csv", "w", newline="") as f:
        w = csv.writer(f)
        cols = ["tok_s", "min", "max", "spread", "per_user", "ttft_ms", "tpot_ms"]
        w.writerow(["workload", "users"] + [f"{s}_{k}" for s in ("vllm", "afd") for k in cols] + ["afd_over_vllm"])
        for r in rows:
            w.writerow([r["workload"], r["users"]]
                       + [round(r[s][k], 4) for s in ("vllm", "afd") for k in cols]
                       + [round(r["afd"]["tok_s"] / r["vllm"]["tok_s"], 4)])

    def fmt(p):
        flag = " ⚠" if p["spread"] > SPREAD_FLAG else ""
        return f"{p['tok_s']:,.0f} ({p['spread']:.1%}{flag})"

    for name, isl, osl in WORKLOADS:
        print(f"\n### {name} ({isl} in / {osl} out)\n")
        print("| Users | vLLM tok/s (spread) | AFD tok/s (spread) | AFD/vLLM | vLLM TTFT / TPOT | AFD TTFT / TPOT |")
        print("|---|---|---|---|---|---|")
        for r in (r for r in rows if r["workload"].startswith(name + " ")):
            v, a = r["vllm"], r["afd"]
            ratio = a["tok_s"] / v["tok_s"]
            print(f"| {r['users']} | {fmt(v)} | {fmt(a)} | {ratio:.2f} | "
                  f"{v['ttft_ms']/1000:.2f} s / {v['tpot_ms']:.1f} ms | {a['ttft_ms']/1000:.2f} s / {a['tpot_ms']:.1f} ms |")

    gv = json.loads((vllm_dir / "gsm8k.json").read_text())
    ga = json.loads((root / "sglang/sglang_score_afd_chat/gsm8k.json").read_text())
    only_v, only_a, z = mcnemar(gv["per_question"], ga["per_question"])
    print("\n### GSM8K (full, 1,319 problems)\n")
    print("| System | Correct | Accuracy |\n|---|---|---|")
    print(f"| vLLM dp2_tp4_ep | {gv['correct']} | {gv['accuracy']:.2%} |")
    print(f"| AFD cap 2.0x | {ga['correct']} | {ga['accuracy']:.2%} |")
    print(f"\nSolved only by vLLM: {only_v}. Solved only by AFD: {only_a}. McNemar z = {z:.1f}.")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (name, isl, osl) in zip(axes, WORKLOADS):
        sel = [r for r in rows if r["workload"].startswith(name + " ")]
        for sys_key, label, style in (("vllm", "vLLM dp2_tp4_ep", "o-"), ("afd", "AFD cap 2.0x", "s-")):
            xs = [r[sys_key]["per_user"] for r in sel]
            ys = [r[sys_key]["tok_s"] for r in sel]
            ax.plot(xs, ys, style, label=label)
            for r, x, y in zip(sel, xs, ys):
                ax.annotate(str(r["users"]), (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7)
        ax.set_title(f"{name}: {isl} in / {osl} out")
        ax.set_xlabel("per-user tok/s")
        ax.set_ylabel("total output tok/s")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("Qwen3-30B-A3B on 8x v6e, median of 3 sweeps (labels = users)")
    fig.tight_layout()
    fig.savefig(root / "pareto.png", dpi=120)


if __name__ == "__main__":
    main(sys.argv[1])
