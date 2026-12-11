# Above 512 users: AFD vs vLLM dp2_tp4_ep, and AFD's KV capacity

Long prompt (4096 in / 256 out) and decode-heavy (256 in / 1024 out) at 512, 768 and
1,024 users. Same protocol as `scoreboard/`: 3 sweeps, `afd/bench_client.py`, n =
clamp(5c, 40, 256) and at least c. Spread is (max - min) / median.

- vLLM `dp2_tp4_ep_xl`: `--max-num-seqs 512` per DP rank (1,024 running), run 20261210-135108.
- AFD `sglang_score_afd_{dec,4k}_xl`: the scoreboard stack with the decode ping-pong fix
  and `--max-running-requests 2048`, run 20261210-152302. That limit is split over all
  8 DP ranks, and only the 4 attention ranks take requests, so 2048 allows 1,024 running.

The two systems ran on different VMs in asia-south1-c. At 512 users each matches its own
scoreboard number within 1.4%, so the VMs are comparable.

## Result

AFD loses at every point above 512 users. It runs out of KV cache space first.

| Users | Decode-heavy vLLM | Decode-heavy AFD | AFD/vLLM | Long prompt vLLM | Long prompt AFD | AFD/vLLM |
|---|---|---|---|---|---|---|
| 512 | 18,296 (1.5%) | 18,719 (0.7%) | 1.02 | 2,941 (8.9% ⚠) | 1,916 (0.0%) | 0.65 |
| 768 | 16,428 (6.9% ⚠) | 12,622 (0.3%) | 0.77 | 3,047 (3.4% ⚠) | 1,914 (0.1%) | 0.63 |
| 1,024 | 16,545 (3.4% ⚠) | 14,680 (0.4%) | 0.89 | 3,147 (0.7%) | 1,940 (0.3%) | 0.62 |

Time to first token / time per output token (medians):

| Users | Decode-heavy vLLM | Decode-heavy AFD | Long prompt vLLM | Long prompt AFD |
|---|---|---|---|---|
| 512 | 1.3 s / 26.5 ms | 1.8 s / 25.6 ms | 18.4 s / 88.8 ms | 30.9 s / 56.4 ms |
| 768 | 1.8 s / 42.8 ms | 9.9 s / 37.2 ms | 27.9 s / 100.5 ms | 47.5 s / 57.3 ms |
| 1,024 | 3.1 s / 58.7 ms | 19.0 s / 35.2 ms | 37.9 s / 104.5 ms | 64.1 s / 56.7 ms |

AFD's time per output token is lower than vLLM's at every point. Its time to first
token is much higher because requests queue for KV space.

## Why: KV capacity

| | KV cache capacity |
|---|---|
| vLLM | 905,216 tokens per DP group x 2 = 1.81M tokens (`server_dp2_tp4_ep_xl.log`) |
| AFD | 1,611,776 tokens split over 8 DP ranks = 201,472 per rank; only the 4 attention ranks hold requests, so about 806,000 tokens |

The sglang-jax scheduler reserves space for each request's full output before admitting it.

- Decode-heavy needs 1,280 tokens per request, which fits about 156 per attention rank. AFD
  ran at most 628 requests. At 768 and 1,024 users the rest queued.
- Long prompt needs about 4,350 tokens per request, which fits about 185. AFD ran at most
  184 requests at every user count from 128 up. That is why its long-prompt throughput
  stays flat at about 1,900 tok/s, here and in `scoreboard/`.

Per chip, both systems use about 20 GB for KV. The difference is structure:
- vLLM keeps KV on all 8 chips.
- AFD keeps KV only on its 4 attention chips. The expert chips hold none.
- Each AFD attention chip also stores all 4 KV heads of its requests. Each vLLM chip
  stores one of the 4 heads.

## Accuracy

Full GSM8K: vLLM 1,204 (GSM8K before the sweep), AFD 1,212 (after the decode-heavy sweep).
19 problems were solved only by vLLM and 27 only by AFD (McNemar z = 1.2). Both AFD
steps logged `AFD_VERIFY_OK`, the sanity prompts pass, and every point has 0 failed and
0 `ended_early` requests.

## Runs not kept

- Run 20261210-125244: vLLM failed at 1,024 users because the client hit the open-file
  limit (`Errno 24`, fixed in `vm_baseline.sh`). The VM was then preempted.
- Run 20261210-135108: AFD used `--max-running-requests 1024`, which caps it at 512 running
  requests. Above 512 users, decode nearly stalled while the extra requests waited. That
  stall when requests queue beyond the configured cap is not explained yet.
