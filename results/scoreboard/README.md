# Scoreboard: AFD vs vLLM dp2_tp4_ep (run 20261209-131829)

Qwen3-30B-A3B on one 8 x v6e spot VM, both systems on the same VM. Random-token
prompts with exact lengths, n = clamp(5c, 40, 256) and at least c requests per point,
the same `afd/bench_client.py` for both. Each sweep covers 16, 64, 128, 256, 384 and
512 users. The whole sweep ran 3 times (outer loop). The tables show the median and
the spread, (max - min) / median. ⚠ marks a spread above 3%. A difference under
about 3% is a tie.

- vLLM: `colocated/dp2_tp4_ep_hi/`, torch_tpu, `--max-model-len 8192`, `max-num-seqs`
  256 per DP rank, one server for all workloads, a discarded warm-up per workload.
- AFD: `sglang/sglang_score_afd_{chat,4k,dec}/`, 4 attention + 4 expert ranks,
  `AFD_COMPACT_CAP=2.0`, request-assignment fix, chunked reduce-scatter, INT8 experts.

Trust checks: every point has 0 failed and 0 `ended_early` requests, all four
servers pass the sanity prompts, and every AFD step logs `AFD_VERIFY_OK` (expert
ranks held 0 requests in every sample).

Generate the tables, `scoreboard.csv` and `pareto.png` with
`uv run --with matplotlib scripts/scoreboard.py results/scoreboard`.

## Result

AFD is slower than vLLM everywhere except decode-heavy at 512 users, where it ties.

- Chat: AFD reaches 0.72x to 0.83x of vLLM.
- Long prompt: AFD reaches 0.62x to 0.69x. AFD throughput stops growing past 128
  users at about 1,870 tok/s because prefill is the bottleneck. AFD time per output
  token is lower than vLLM's at 384 and 512 users (57 vs 69 ms, 56 vs 86 ms), but
  its time to first token is 1.7x vLLM's.
- Decode-heavy: the ratio rises from 0.76x to 0.81x at 128 to 256 users, to 0.92x
  at 384 and 1.02x at 512. The 512-user AFD repeats (18,584 to 18,825) sit inside
  the vLLM range (16,992 to 18,685).
- Accuracy: AFD solves 3.4 points fewer GSM8K problems (McNemar z = 5.1).

In the Pareto view (`pareto.png`), vLLM gives more total throughput at every
per-user speed in all three workloads, except the 512-user decode-heavy point.

## Chat (1024 in / 256 out)

| Users | vLLM tok/s (spread) | AFD tok/s (spread) | AFD/vLLM | vLLM TTFT / TPOT | AFD TTFT / TPOT |
|---|---|---|---|---|---|
| 16 | 1,781 (6.4% ⚠) | 1,472 (1.4%) | 0.83 | 0.29 s / 7.8 ms | 0.44 s / 9.2 ms |
| 64 | 4,975 (5.6% ⚠) | 3,582 (0.5%) | 0.72 | 0.44 s / 11.1 ms | 1.09 s / 13.6 ms |
| 128 | 6,818 (4.5% ⚠) | 5,023 (1.1%) | 0.74 | 0.77 s / 15.6 ms | 1.82 s / 18.3 ms |
| 256 | 8,447 (0.7%) | 6,305 (0.9%) | 0.75 | 2.13 s / 21.2 ms | 3.29 s / 27.5 ms |
| 384 | 8,410 (10.8% ⚠) | 6,472 (0.5%) | 0.77 | 3.11 s / 32.0 ms | 4.81 s / 40.2 ms |
| 512 | 9,247 (0.8%) | 7,103 (0.5%) | 0.77 | 4.15 s / 37.7 ms | 6.30 s / 47.0 ms |

## Long prompt (4096 in / 256 out)

| Users | vLLM tok/s (spread) | AFD tok/s (spread) | AFD/vLLM | vLLM TTFT / TPOT | AFD TTFT / TPOT |
|---|---|---|---|---|---|
| 16 | 1,440 (0.6%) | 967 (1.9%) | 0.67 | 0.50 s / 9.2 ms | 1.16 s / 11.8 ms |
| 64 | 2,444 (3.7% ⚠) | 1,683 (1.0%) | 0.69 | 0.99 s / 22.3 ms | 3.56 s / 24.1 ms |
| 128 | 2,817 (0.3%) | 1,869 (0.1%) | 0.66 | 2.55 s / 34.9 ms | 6.66 s / 42.5 ms |
| 256 | 2,996 (0.9%) | 1,859 (0.3%) | 0.62 | 8.78 s / 48.0 ms | 14.43 s / 50.9 ms |
| 384 | 3,034 (0.6%) | 1,876 (0.0%) | 0.62 | 13.20 s / 69.3 ms | 22.46 s / 57.0 ms |
| 512 | 2,981 (5.8% ⚠) | 1,918 (0.0%) | 0.64 | 18.14 s / 86.3 ms | 30.89 s / 56.3 ms |

## Decode-heavy (256 in / 1024 out)

| Users | vLLM tok/s (spread) | AFD tok/s (spread) | AFD/vLLM | vLLM TTFT / TPOT | AFD TTFT / TPOT |
|---|---|---|---|---|---|
| 16 | 2,161 (1.8%) | 1,737 (5.0% ⚠) | 0.80 | 0.13 s / 7.3 ms | 0.13 s / 9.1 ms |
| 64 | 6,149 (13.5% ⚠) | 5,096 (0.3%) | 0.83 | 0.26 s / 10.1 ms | 0.46 s / 12.1 ms |
| 128 | 10,689 (0.6%) | 8,077 (3.3% ⚠) | 0.76 | 0.37 s / 11.6 ms | 0.65 s / 15.2 ms |
| 256 | 16,092 (0.9%) | 13,059 (0.2%) | 0.81 | 0.63 s / 15.2 ms | 1.02 s / 18.5 ms |
| 384 | 15,730 (3.4% ⚠) | 14,535 (0.9%) | 0.92 | 0.89 s / 23.4 ms | 1.45 s / 25.0 ms |
| 512 | 18,385 (9.2% ⚠) | 18,787 (1.3%) | 1.02 | 1.15 s / 26.5 ms | 1.75 s / 25.4 ms |

Most large spreads come from one slow vLLM repeat. Examples: chat at 384 users is
7,506 / 8,410 / 8,416, and decode-heavy at 512 is 18,685 / 16,992 / 18,385. AFD
spreads stay at 1.3% or less, except decode-heavy at 16 and 128 users.

## GSM8K (full test set, 1,319 problems, `afd/gsm8k_client.py`)

| System | Correct | Accuracy |
|---|---|---|
| vLLM dp2_tp4_ep | 1,212 | 91.89% |
| AFD cap 2.0x | 1,167 | 88.48% |

62 problems were solved only by vLLM and 17 only by AFD (McNemar z = 5.1). This
matches the gap found in `final_cap/` between AFD and sglang-jax colocated.

Superseded: the gap was a decode ping-pong page-offset bug, fixed afterwards. With the
fix, AFD scores 1,204 after a chat sweep, level with vLLM (z = 1.3), and chat throughput
is unchanged. See `acc_bisect/`.
