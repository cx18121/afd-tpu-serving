# Why sglang-jax AFD trails vLLM colocated serving (run 20261208-150106)

Chat workload (1,024 in / 256 out) at 128 users, all on one VM. sglang-jax modes
are single runs; vLLM is 3 repeats. Profiles are in
`gs://cs5470-fa26-team27-data/colocated/runs/20261208-150106-rohananne-spot-asia-south1-c/profile/`.

| Mode | tok/s | TTFT | TPOT |
|---|---|---|---|
| `sglang_diag_afd` (final AFD stack) | 4,506 | 1.98 s | 20.67 ms |
| `sglang_diag_coloc` (sglang-jax colocated, INT8) | 4,313 | 2.73 s | 19.01 ms |
| `sglang_diag_coloc_mixed` (+ `--enable-mixed-chunk`) | 3,942 | 2.60 s | 22.22 ms |
| `dp2_tp4_ep_hi` (vLLM colocated, BF16, mean of 3) | see `dp2_tp4_ep_hi/` | | |

Charlie's run 20261206-145342 measured 5,180 tok/s for the same AFD flags; both
AFD numbers are single runs.

## Prefill (per 8,192 prompt tokens, from the device profiles)

| | vLLM | AFD expert chip | sglang-jax colocated |
|---|---|---|---|
| Step time | 127 ms | 201 ms | 290 ms |
| Combine | ~13 ms | 44 ms: full all-reduce of [16384, 2048], then slice | 21 ms |
| Per-token reassembly of expert outputs | 9 ms (SparseCore gather-reduce) | 44 ms (fp32 scatter-add) | 78 ms (TensorCore gather over all pairs) |
| Gathering rows for experts | 3 ms (SparseCore) | 27 ms | 79 ms |
| Expert matmuls | 4.6 ms (2 per layer, fused SiLU) | 38 ms (3 per layer, rows padded 2x) | 22 ms |

## Decode (steady state, 128 users)

| | Device step | Device idle between steps | Host work per step |
|---|---|---|---|
| vLLM colocated | 11.24 ms | 0.31 ms | hidden |
| sglang-jax colocated | 10.76 ms | 2.31 ms | ~12.6 ms |
| AFD | 13.17 ms | 0.12 ms | ~12.5 ms |

sglang-jax's host loop (per-array host-to-device copies of ~0.3 ms each, a
blocking `device_get`) caps decode; its colocated device step matches vLLM's.
At 128 users, prefill is ~73% of AFD's gap to vLLM and decode ~27%.
