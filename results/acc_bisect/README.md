# AFD accuracy gap: bisection and fix

AFD scored about 3 GSM8K points below colocated serving (`final_cap/`, `scoreboard/`).
The cause was a bug in decode ping-pong. When it split a decode batch into two halves,
it shifted the second half's page table by `kv_off` tokens instead of
`kv_off // page_size` pages. The kernel looks pages up at `cu_kv_lens / page_size`.
So second-half requests could read and write the wrong KV pages. The fix is one line
in `afd/sglang_pingpong.py`, in the decode branch of `split_meta`. The prefill branch
already divided by `page_size` (`ce52016`).

All runs below use full GSM8K (1,319 problems), greedy decoding, 32 concurrent requests,
`afd/gsm8k_client.py`, one 8 x v6e spot VM per run. Stages:

| Stage | Adds |
|---|---|
| s1 | minimal AFD: 4 attention + 4 expert ranks, INT8 experts, reduce-scatter return |
| s2 | decode ping-pong |
| s3 | Pallas ring all-gather, expert LM-head skip |
| s4 | compact prefill (cap 2.0x), prefill ping-pong (the scoreboard stack) |

## 1. Fresh server: no stage loses accuracy (`sglang/sglang_acc_*`, run 20261209-154435)

| Server | Correct |
|---|---|
| sglang-jax colocated, INT8 | 1,211 |
| s1 | 1,206 |
| s2 | 1,199 |
| s3 | 1,200 |
| s4 | 1,205 |

No adjacent pair differs significantly (McNemar |z| ≤ 1.4). The earlier AFD runs that
scored about 88.5% ran GSM8K after a throughput sweep. These ran it first.

## 2. Same server, before and after a chat sweep (`sglang/sglang_accstate_*`)

Each server ran full GSM8K fresh, then the chat sweep (1024 in / 256 out, 16 to 512 users,
two passes), then full GSM8K again. The suffix is `--max-running-requests`.

| Server | Fresh | After sweep | Only fresh / only after | z | Run |
|---|---|---|---|---|---|
| s1, 1024 | 1,210 | 1,203 | 12 / 5 | 1.7 | 20261209-164140 |
| s2, 1024 | 1,194 | 1,156 | 60 / 22 | 4.2 | 20261209-175422 |
| s3, 1024 | 1,193 | 1,154 | 56 / 17 | 4.6 | 20261209-175422 |
| s4, 1024 | 1,204 | 1,171 | 47 / 14 | 4.2 | 20261209-164140 |
| s4, 512 | 1,202 | 1,166 | 46 / 10 | 4.8 | 20261209-164140 |

Accuracy drops after load once decode ping-pong is on (s2 to s4), with either request
limit. Minimal AFD (s1) does not drop.

## 3. With the fix (`fixcheck/`, run 20261209-191357)

| Server | Fresh | After sweep | Only fresh / only after | z |
|---|---|---|---|---|
| s2, 1024 | 1,206 | 1,205 | 10 / 9 | 0.2 |
| s4, 1024 | 1,207 | 1,204 | 10 / 7 | 0.7 |

Fixed s4 after the sweep against vLLM `dp2_tp4_ep` (1,212, `scoreboard/`): 23 solved only
by vLLM, 15 only by AFD, z = 1.3. AFD now matches vLLM accuracy. Chat throughput of the
fixed s4 at 128 to 512 users is within 1% of the scoreboard, so the scoreboard's
throughput numbers still hold.

Why the bug only showed after load is not fully explained. The second-half reads
land on wrong page-table entries. sglang-jax reuses its page-table host buffer
without zeroing it (`_merge_cache_loc` in `schedule_batch.py`), so after heavy load
those entries hold stale page ids from earlier requests.

Every server passed the sanity prompts. Every AFD server logged `AFD_VERIFY_OK`, and every
sweep point had 0 failed and 0 `ended_early` requests.
