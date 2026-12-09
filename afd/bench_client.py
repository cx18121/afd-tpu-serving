import concurrent.futures, json, random, statistics, sys, time, urllib.request

model, port, conc, n_prompts, out_file = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
in_len, out_len = int(sys.argv[6]), int(sys.argv[7])
rng = random.Random(42)
prompts = [[rng.randint(100, 10000) for _ in range(in_len)] for _ in range(n_prompts)]

def run_one(prompt):
    body = {
        "model": model,
        "prompt": prompt,
        "temperature": 0,
        "max_tokens": out_len,
        "ignore_eos": True,
        "stream": True,
    }
    req = urllib.request.Request(
        f"http://localhost:{port}/v1/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first = None
    chunks = 0
    finish = None
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if not obj.get("choices"):
                continue
            finish = obj["choices"][0].get("finish_reason") or finish
            txt = obj["choices"][0].get("text", "")
            if txt:
                if first is None:
                    first = time.perf_counter()
                chunks += 1
    t1 = time.perf_counter()
    # A request that stops for "length" generated exactly out_len tokens; servers
    # may pack several tokens into one stream chunk, so count tokens, not chunks.
    full = finish == "length" or (isinstance(finish, dict) and finish.get("type") == "length")
    tokens = out_len if full else chunks
    ttft_ms = (first - t0) * 1000.0 if first else (t1 - t0) * 1000.0
    tpot_ms = ((t1 - first) * 1000.0 / max(tokens - 1, 1)) if first and tokens > 1 else 0.0
    return {"ok": chunks > 0, "full": full, "tokens": tokens, "chunks": chunks,
            "ttft_ms": ttft_ms, "tpot_ms": tpot_ms, "e2el_ms": (t1 - t0) * 1000.0}

t_start = time.perf_counter()
with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
    rows = list(pool.map(run_one, prompts))
wall = time.perf_counter() - t_start

ok_rows = [r for r in rows if r["ok"]]
total_out = sum(r["tokens"] for r in ok_rows)
ttfts = sorted(r["ttft_ms"] for r in ok_rows)
tpots = sorted(r["tpot_ms"] for r in ok_rows if r["tpot_ms"] > 0)
p99 = lambda arr: arr[min(len(arr) - 1, int(len(arr) * 0.99))] if arr else 0.0

summary = {
    "concurrency": conc,
    "completed": len(ok_rows),
    "failed": len(rows) - len(ok_rows),
    "duration_s": wall,
    "total_output_tokens": total_out,
    "ended_early": sum(1 for r in ok_rows if not r["full"]),
    "streamed_chunks": sum(r["chunks"] for r in ok_rows),
    "output_throughput": total_out / wall if wall > 0 else 0.0,
    "mean_ttft_ms": statistics.mean(ttfts) if ttfts else 0.0,
    "p99_ttft_ms": p99(ttfts),
    "mean_tpot_ms": statistics.mean(tpots) if tpots else 0.0,
    "p99_tpot_ms": p99(tpots),
    "per_user_tok_s": (1000.0 / statistics.mean(tpots)) if tpots else 0.0,
}
print(json.dumps(summary, indent=2))
json.dump(summary, open(out_file, "w"), indent=2)
