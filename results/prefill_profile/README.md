# AFD prefill cost breakdown (run 20261210-225659)

Current AFD stack (`sglang_diag_afd`: cap 2.0, chunked reduce-scatter, decode ping-pong fix),
chat at 128 users: 5,054 tok/s, TTFT 1.85 s, TPOT 18.1 ms. Profile of one prefill step
(16,384 prompt tokens, from the scheduler's "Prefill batch ... #new-token: 16384" lines),
produced by `scripts/prefill_breakdown.py` from the trace under
`gs://cs5470-fa26-team27-data/colocated/runs/20261210-225659-rohananne-spot-asia-south1-c/profile/sglang_diag_afd/prefill/`.
Full output: `afd_tpu7.txt` (expert chip) and `afd_tpu0.txt` (attention chip).

| Per 8,192 prompt tokens, expert chip (TPU:7) | Now | `perf_diag/` (run 20261208-150106) |
|---|---|---|
| Step | **188.8 ms** | 200.8 ms |
| Reassembly: fp32 scatter-add of [32768, 2048] into [8192, 2048] | 44.4 | 44.5 |
| Expert matmuls (`gmm_v2`, m = 32,768 rows, tm = 64) | 38.6 | 38.4 |
| Combine collective | 30.4 (reduce-scatter) | 43.7 (all-reduce) |
| Gather rows for the experts | 26.5 | 26.5 |
| Expert elementwise: fp32 weighting, SiLU x up | 18.4 | 18.4 |
| Dispatch all-gather | 17.0 | 18.0 |
| Routing sort, other | 13.2 | 11.2 |

vLLM `dp2_tp4_ep` takes about 127 ms per 8,192 tokens (`perf_diag/`).

On the attention chip (TPU:0), the step is the same 189 ms, but 154.5 ms of it sits inside
the combine and dispatch collectives, mostly waiting for the expert chips. Its own work,
including attention, is 34.4 ms. In prefill the 4 expert chips are the bottleneck, and the
4 attention chips are idle about 80% of the time.
