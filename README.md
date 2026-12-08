# Improving the LLM Serving Pareto Frontier with AFD on TPUs

We implement and optimize attention-FFN disaggregation for `Qwen/Qwen3-30B-A3B` on 8 Cloud TPU v6e chips in `sglang-jax`. Separating 4 attention chips from 4 expert chips beats colocated serving by up to **46% higher output throughput** and **3x lower TPOT** at 512 concurrent users.

[![Improving the LLM serving Pareto frontier with AFD on TPUs](poster/poster.png)](poster/poster.pdf)

## Key Results

At 512 concurrent users on 8 TPU v6e chips, with 8-bit expert weights for both AFD and colocated serving:

| Workload                | AFD output tok/s | Colocated output tok/s | Throughput delta |    AFD TPOT | Colocated TPOT |
| ----------------------- | ---------------: | ---------------------: | ---------------: | ----------: | -------------: |
| Default chat, 1K / 256  |        **7,420** |                  5,085 |       **+45.9%** | **45.5 ms** |        62.6 ms |
| Long prompt, 4K / 256   |        **2,023** |                  1,426 |       **+41.9%** | **54.2 ms** |       164.4 ms |
| Long output, 256 / 1K   |       **18,886** |                 15,905 |       **+18.7%** | **25.4 ms** |        29.3 ms |

Our midpoint prototype on vLLM with `vllm-torchtpu` trailed colocated serving by 44% at 128 users. Three fixes turned that into a win:

1. **Removing wasted work.** Rebuilding AFD in pure JAX with `sglang-jax` lets each chip branch on its role via `lax.cond` so expert chips skip attention. In prefill, compact routing gathers only routes to each chip's 32 local experts.
2. **Overlapping attention and experts.** Splitting every decode and prefill batch into two micro-batches keeps attention and expert chips busy at the same time.
3. **Speeding up the exchange.** Ordering the 2x4 TPU mesh as a snake puts every ring hop on a direct link and cuts exchange time by 25%. A 2-way Pallas ring all-gather then overlaps one micro-batch's token exchange with the other's Q projection.
