# Larger GMM row tiles in AFD's compact prefill (run 20261210-234141)

With INT8 experts and bf16 activations, the sglang-jax GMM auto-tiler picks `tile_m = 64`.
`afd/launch_sglang_afd.py` now forces `tile_m = 256` for the compact-prefill expert
matmuls (`AFD_PREFILL_TILE_M`, default 256, 0 restores the auto-tiler). Decode is unchanged.
Only the row blocking changes. The fp32 accumulation over k is the same.

## Microbenchmark (`bench/`, `afd/bench_prefill_moe.py`, one v6e chip, run 20261210-233232)

One layer and one 8,192-token micro-batch at AFD's shapes, scaled to 48 layers:

| Expert matmuls | ms per 8,192 tokens |
|---|---|
| auto-tiler (tile_m 64) | 42.4 |
| tile_m 128 | 31.5 |
| tile_m 256 | 27.2 |
| tile_m 512 | 27.2 |
| int8 activations (`maybe_quantize_lhs`) | 30.7, but 12x the error of bf16 (4.9e-2 vs 3.9e-3) |

Other findings:
- Folding the routing weights in before the last matmul does not help (133.1 vs 132.5 ms).
- The optimization barrier makes no difference.
- GMM already skips the cap's padding rows: 42.4 ms as routed, 69.1 ms with every row filled.
- The fp32 scatter-add alone costs 46.7 ms and the fp32 weighting 21.1 ms.

## Prefill profile (`afd_tpu7_tile256.txt`)

Expert chip, per 8,192 tokens: **188.8 → 165.3 ms**. Expert matmuls 38.6 → 21.7 ms (kernels
now `tm_256`), combine 30.4 → 23.8 ms. The combine drops because there is less waiting on
the expert chip. Reassembly is unchanged at 44.4 ms and is now the largest cost.

## Same-VM A/B (`sglang_tile_0/`, `sglang_tile_256/`)

Scoreboard stack, chat (1024 in / 256 out), 3 sweeps, full GSM8K after the sweep.

| Users | tile 0 (spread) | tile 256 (spread) | Gain | TTFT 0 / 256 | TPOT 0 / 256 |
|---|---|---|---|---|---|
| 16 | 1,463 (2.6%) | 1,535 (3.1%) | +4.9% | 0.48 / 0.40 s | 9.1 / 8.9 ms |
| 64 | 3,679 (2.0%) | 3,867 (0.7%) | +5.1% | 1.09 / 0.95 s | 13.2 / 12.9 ms |
| 128 | 5,049 (1.7%) | 5,390 (1.4%) | +6.7% | 1.85 / 1.58 s | 18.1 / 17.5 ms |
| 256 | 6,335 (0.2%) | 6,844 (0.4%) | +8.0% | 3.29 / 2.86 s | 27.3 / 26.0 ms |
| 384 | 6,495 (0.7%) | 7,015 (0.2%) | +8.0% | 4.78 / 4.16 s | 40.1 / 38.1 ms |
| 512 | 7,102 (0.3%) | 7,764 (0.0%) | +9.3% | 6.32 / 5.52 s | 46.9 / 43.9 ms |

GSM8K after the sweep: tile 0 scores 1,209 and tile 256 scores 1,204. 10 problems were
solved only with tile 0 and 5 only with tile 256 (McNemar z = 1.3, no difference). Both
logged `AFD_VERIFY_OK`, and every point has 0 failed and 0 `ended_early` requests.

Against vLLM `dp2_tp4_ep` on chat (`scoreboard/`, a different VM), tile 256 moves AFD from
0.72–0.83x to 0.78–0.86x.
