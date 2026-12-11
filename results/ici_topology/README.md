# ICI topology of our v6e-8 and what it means for AFD communication (run 20261211-094239)

## The slice has no wraparound links

The VM's libtpu configuration (`tpu-env.txt`, instance metadata) says `TOPOLOGY: '2x4'`,
`WRAP: 'false,false,false'`, `CHIPS_PER_HOST_BOUNDS: '2,4,1'`. This matches the published
rule for v5e and v6e. A full pod is a 16x16 2D torus, and an axis wraps only when it is 16
chips long. Smaller slices, including our 2x4 and a v6e-16 (4x4), are open meshes.

Sources:
- [JAX scaling book, "How to Think About TPUs"](https://jax-ml.github.io/scaling-book/tpus/)
- [Cloud TPU v6e](https://docs.cloud.google.com/tpu/docs/v6e): 4 ICI ports per chip, 800 GB/s bidirectional ICI per chip
- [kubernetes-sigs/dra-driver-google-tpu `wrapLitePod`](https://github.com/kubernetes-sigs/dra-driver-google-tpu/blob/v0.2.0/cmd/tpu-dra-kubeletplugin/util.go): v6e axes wrap only at length 16

AFD's `row_snake` placement (device coordinates in `bench_ici.json`):

```
attention  A0[0,0] - A1[0,1] - A2[0,2] - A3[0,3]
              |         |         |         |
expert     E0[1,0] - E1[1,1] - E2[1,2] - E3[1,3]
```

There is no A0-A3 or E0-E3 link. The two rows plus the end columns form a ring of all 8
chips (`A0 A1 A2 A3 E3 E2 E1 E0`), which the 8-chip collectives use.

## Measurements (`afd/bench_ici.py`, all 8 chips)

Each number is device time per call, (t_50 - t_1) / 49 inside one jit, so host launch
overhead (about 0.35 ms per call) cancels out.

| Point-to-point | 64 KB | 8.4 MB |
|---|---|---|
| A0 -> E0 (column, 1 hop) | 3 us | 85 GB/s |
| A0 -> A1 (row, 1 hop) | 3 us | 85 GB/s |
| A0 -> A3 (3 hops) | 5 us | 83 GB/s |
| A0 -> E3 (4 hops) | 7 us | 82 GB/s |

A link carries about 85 GB/s one way (spec: 90). Each extra hop adds about 1.5 to 2 us.

By rows per attention chip (t), us per layer, from run 20261211-095117. Decode is t = 16 to
128, and prefill is t = 2,048 (one 8,192-token micro-batch). `direct` means every attention
chip sends to all 4 expert chips at once (or the reverse, with an fp32 sum).

| t | Dispatch: xla8 / col_row / split / direct | Combine: xla8 / col_row / split / direct |
|---|---|---|
| 16 | 13.9 / 13.7 / 16.3 / **10.9** | 9.9 / 14.2 / 15.4 / **8.7** |
| 32 | 16.7 / 16.2 / 18.3 / **12.7** | **11.3** / 16.3 / 17.1 / 11.6 |
| 64 | 21.8 / 23.0 / 21.1 / **18.6** | **16.1** / 21.2 / 19.9 / 17.6 |
| 128 | 31.5 / 33.9 / **27.8** / 31.3 | 28.3 / 32.6 / **26.5** / 29.4 |
| 2,048 | **334.8** / 387.7 / 475.0 / 443.4 | 460.0 / 409.7 / **332.5** / 403.9 |

At decode sizes the best pattern saves only 1 to 4 us per collective. Over 48 layers that is
about 0.2 ms of a roughly 13 ms decode step (1 to 2%). AFD's decode dispatch also already uses
the Pallas ring all-gather when the half batch is at least 8, which this benchmark does not cover.

The first version of the prefill comparison, one layer and one 8,192-token micro-batch (run
20261211-094239):

| Pattern | Dispatch (every expert gets all attention rows) | Combine (every attention chip gets the sum of 4 expert partials) |
|---|---|---|
| XLA collective over all 8 chips (AFD today) | **0.335 ms** | 0.460 ms |
| Column, then XLA collective along the row | 0.388 ms | 0.409 ms |
| Balanced split, row collectives from `ppermute` | 0.474 ms | **0.336 ms** |

- **Dispatch.** The all-gather is already at the ring bound: 3.5 x 8.45 MB / 90 GB/s = 0.329 ms.
  The balanced split would load each link with about 2S instead of 3.5S, but as written it is
  slower. Its `ppermute`s do not run concurrently enough.
- **Combine.** The balanced split is 27% faster than the 8-chip reduce-scatter. Its pattern:
  2/3 of each token slice is reduced along the expert row and then sent up the column, and
  1/3 is sent up the column and then reduced along the attention row. It accumulates in
  fp32, so its error is half that of the bf16 ring (max 0.031 vs 0.0625). Per 8,192 tokens
  that is 22.1 -> 16.1 ms.

## In AFD: topology-aware prefill combine, same-VM A/B (`topo_ab/`, run 20261211-095852)

The prefill ping-pong combine (`psum_scatter_rows` in `afd/sglang_pingpong.py`) was
replaced by the balanced split from `afd/bench_ici.py`, for prefill sizes only. The
attention chip still received the exact sum (fp32 accumulation). Both arms used
256-row GMM tiles.

On the expert chip, the prefill step went from 165.3 to 162.3 ms per 8,192 tokens
(`topo_ab/afd_tpu7_topo_combine.txt`):
- the combine fell from 23.8 ms (reduce-scatter) to about 19 ms (`collective-permute` plus slicing);
- the dispatch all-gather rose from 17.0 to 18.4 ms.

Chat, 3 sweeps each, AFD_TOPO_COMBINE=0 vs 1:

| Users | Old combine (spread) | Topology combine (spread) | Ratio |
|---|---|---|---|
| 16 | 1,518 (0.9%) | 1,531 (2.0%) | 1.009 |
| 64 | 3,894 (1.6%) | 3,874 (0.6%) | 0.995 |
| 128 | 5,417 (0.9%) | 5,421 (1.7%) | 1.001 |
| 256 | 6,831 (0.8%) | 6,918 (0.3%) | 1.013 |
| 384 | 7,017 (0.7%) | 7,083 (1.0%) | 1.009 |
| 512 | 7,711 (0.5%) | 7,815 (0.7%) | 1.014 |

GSM8K after the sweep: 1,202 with the old combine, 1,209 with the topology combine
(z = 1.3). Every difference is within the 3% tie threshold, so the change was not kept.

## Conclusion

On a 2x4 v6e slice without wraparound, AFD's communication is close to what the links allow:
- the dispatch all-gather runs at the 8-chip ring bound;
- decode collectives are within a few us of the best pattern measured;
- fixing the prefill combine is worth under 1.5% end to end.

The remaining communication cost is the volume the ring must carry. On the expert chip,
that traffic runs serially with its compute (about 41 ms per 8,192 prefill tokens).
