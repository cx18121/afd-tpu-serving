# Corrected AFD stack: compact prefill cap and full GSM8K (run 20261208-230853)

Chat (1,024 in / 256 out) at 128 users, 3 repeats, one VM. Both AFD modes include
the request-assignment fix and chunked reduce-scatter (`AFD_RS_CHUNK_MB=16`).
GSM8K is the full test set (1,319 problems) with per-question results in `gsm8k.json`.

| Mode | tok/s | TTFT | TPOT | GSM8K |
|---|---|---|---|---|
| `sglang_final_cap15` (`AFD_COMPACT_CAP=1.5`) | 5,335 (5,332 to 5,339) | 1.59 s | 17.78 ms | 1,167 = 88.5% |
| `sglang_final_cap20` (`AFD_COMPACT_CAP=2.0`, default) | 4,923 (4,865 to 4,966) | 1.85 s | 18.76 ms | 1,171 = 88.8% |
| `sglang_final_coloc` (sglang-jax colocated, INT8) | 4,271 (4,236 to 4,314) | 2.83 s | 18.89 ms | 1,207 = 91.5% |
| `sglang_final_capstats` (cap 2.0 with load logging, not comparable) | 4,703 | 2.12 s | 18.93 ms | — |

Expert load per compact-prefill call (`cap_stats_last.txt`, ~25,000 calls, random-token
prompts): p99 2.05x and max 3.5x the average share. Pairs dropped: 7.9% at 1.25x,
3.0% at 1.5x, 1.0% at 1.75x, 0.29% at 2.0x.

Paired GSM8K (problems solved by only one of the two):

| Pair | Only first | Only second | McNemar z |
|---|---|---|---|
| cap 2.0 vs colocated | 13 | 49 | 4.5 |
| cap 1.5 vs colocated | 16 | 56 | 4.6 |
| cap 1.5 vs cap 2.0 | 47 | 51 | 0.3 |

AFD is about 3 points less accurate than colocated, independent of the cap
(short GSM8K prompts rarely trigger compact prefill). Cause found later: a decode
ping-pong page-offset bug, fixed in `afd/sglang_pingpong.py` (see `acc_bisect/`).
