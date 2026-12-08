# AFD prefill combine fixes (run 20261208-160621)

Final AFD stack, chat (1,024 in / 256 out), 128 users, 3 repeats, one VM.

| Mode | tok/s | TTFT | TPOT | Prefill step (16,384 tokens) | GSM8K |
|---|---|---|---|---|---|
| `base`: combine as one 64 MB reduce-scatter (XLA runs it as all-reduce + slice) | 4,511 | 1.93 s | 20.82 ms | 402 ms | 169/200 |
| `rs`: combine in 16 MB column chunks (real reduce-scatters) | **4,867 (+7.9%)** | 1.86 s | 19.07 ms | 378 ms | — |
| `gather`: compact-prefill combine as index map + gather-sum | 3,795 (−15.9%) | 2.90 s | 22.42 ms | 621 ms | — |
| `both` | 3,786 | 2.79 s | 22.92 ms | — | 172/200 |

`rs` is now the default (`AFD_RS_CHUNK_MB=16`). The gather-sum was removed:
row gathers on the TensorCore cost 356 ms per prefill step, more than the
fp32 scatter-add (89 ms) they replaced. vLLM runs these on the SparseCore.
