"""Microbenchmark of AFD's compact-prefill expert path on one TPU chip.

Times the expert-chip work for one layer and one 8,192-token micro-batch with the
shapes AFD serves (Qwen3-30B-A3B, 32 of 128 experts local, top-8, cap 2.0x, INT8
experts), and measures each variant's error against an fp32 reference.

  python3 bench_prefill_moe.py --out DIR      (inside the sglang-jax image)

Variants:
  current       launch_sglang_afd.py today: fp32 weighting pass, barrier, fp32 scatter-add
  current_nb    the same without the optimization barrier
  fold          routing weights folded into SiLU*up before the last matmul, fp32 scatter-add
  fold_nb       the same without the optimization barrier
  experts_*     the three expert matmuls alone: current group sizes, all cap rows valid,
                forced tile_m, and int8 activations (maybe_quantize_lhs)
"""
import argparse
import dataclasses
import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np
from sgl_jax.srt.kernels.gmm.megablox_gmm_backend import gmm
from sgl_jax.srt.kernels.gmm.megablox_gmm_kernel import gmm_v2
from sgl_jax.srt.utils.quantization.quantization_utils import quantize_tensor

T = int(os.environ.get("BENCH_T", 8192))
ITERS = int(os.environ.get("BENCH_ITERS", 30))
TOP_K, N_EXP, N_LOCAL, HID, INTER = 8, 128, 32, 2048, 768
CAP = int(T * TOP_K // (N_EXP // N_LOCAL) * 2.0)
BF16, F32 = jnp.bfloat16, jnp.float32
_ORIG_TILING = gmm_v2.calculate_tiling


def make_problem(seed=0):
    rng = np.random.default_rng(seed)
    h = jnp.asarray(rng.standard_normal((T, HID)), BF16)
    logits = rng.standard_normal((T, N_EXP)).astype(np.float32)
    ids = np.argsort(-logits, axis=1)[:, :TOP_K].astype(np.int32)
    top = np.take_along_axis(logits, ids, axis=1)
    w = np.exp(top - top.max(1, keepdims=True))
    w = w / w.sum(1, keepdims=True)
    weights = {}
    for name, shape in (("w0", (N_LOCAL, HID, INTER)), ("w1", (N_LOCAL, HID, INTER)), ("wo", (N_LOCAL, INTER, HID))):
        dense = jnp.asarray(rng.standard_normal(shape) * 0.02, BF16)
        q, s = quantize_tensor(jnp.int8, dense, axis=1)
        weights[name] = q
        weights[name + "_s"] = s.reshape(s.shape[0], 1, 1, s.shape[-1])
        weights[name + "_deq"] = q.astype(F32) * weights[name + "_s"].reshape(N_LOCAL, 1, -1)
    return h, jnp.asarray(ids), jnp.asarray(w, BF16), weights


def compact(ids):
    flat = ids.reshape(-1)
    local = flat < N_LOCAL
    key = jnp.where(local, flat, N_LOCAL)
    order = jnp.argsort(key, stable=True)
    idx = order[:CAP]
    groups = jnp.bincount(key[idx], length=N_LOCAL + 1).astype(jnp.int32)
    return idx, idx // TOP_K, groups, jnp.sum(local, dtype=jnp.int32)


def experts(x, groups, wt, fold_w=None, quantize_lhs=False, tile_m=None):
    kw = dict(group_sizes=groups, preferred_element_type=BF16, group_offset=jnp.array(0, jnp.int32),
              maybe_quantize_lhs=quantize_lhs, acc_dtype=F32)
    if tile_m:
        kw["v2_tile_info"] = lambda *a, **k: dataclasses.replace(_ORIG_TILING(*a, **k), tile_m=tile_m)
    a = gmm(lhs=x, rhs=wt["w0"], rhs_scale=wt["w0_s"], zero_initialize=False, **kw)
    b = gmm(lhs=x, rhs=wt["w1"], rhs_scale=wt["w1_s"], zero_initialize=False, **kw)
    act = jax.nn.silu(a) * b
    if fold_w is not None:
        act = (act.astype(F32) * fold_w[:, None]).astype(BF16)
    return gmm(lhs=act, rhs=wt["wo"], rhs_scale=wt["wo_s"], zero_initialize=True, **kw)


def pipeline(h, ids, w, wt, fold, barrier):
    idx, tok, groups, hits = compact(ids)
    sel_w = w.reshape(-1).astype(F32)[idx] * (jnp.arange(CAP) < hits).astype(F32)
    if fold:
        upd = experts(h[tok], groups, wt, fold_w=sel_w).astype(F32)
    else:
        upd = experts(h[tok], groups, wt).astype(F32) * sel_w[:, None]
    if barrier:
        upd, tok = jax.lax.optimization_barrier((upd, tok))
    return jnp.zeros((T, HID), F32).at[tok].add(upd).astype(BF16)


def reference(h, ids, w, wt):
    hf = h.astype(F32)
    out = jnp.zeros((T, HID), F32)
    hp = jax.lax.Precision.HIGHEST
    for e in range(N_LOCAL):
        a = jnp.dot(hf, wt["w0_deq"][e], precision=hp)
        b = jnp.dot(hf, wt["w1_deq"][e], precision=hp)
        y = jnp.dot(jax.nn.silu(a) * b, wt["wo_deq"][e], precision=hp)
        coef = jnp.sum(jnp.where(ids == e, w.astype(F32), 0.0), axis=1)
        out = out + coef[:, None] * y
    return out


def timed(fn, args, iters=ITERS):
    out = jax.block_until_ready(fn(*args))
    for _ in range(3):
        jax.block_until_ready(fn(*args))
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn(*args)
    jax.block_until_ready(out)
    return (time.perf_counter() - t0) * 1000 / iters, out


def rel_err(out, ref):
    return float(jnp.linalg.norm(out.astype(F32) - ref) / jnp.linalg.norm(ref))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=".")
    args = ap.parse_args()
    print(f"JAX {jax.__version__} device={jax.devices()[0].device_kind} T={T} cap={CAP}", flush=True)
    h, ids, w, wt = make_problem()
    ref = jax.block_until_ready(jax.jit(reference)(h, ids, w, wt))
    results = {"T": T, "cap": CAP, "per_layer_ms": {}, "rel_err": {}}

    for name, fold, barrier in (("current", False, True), ("current_nb", False, False),
                                ("fold", True, True), ("fold_nb", True, False)):
        f = jax.jit(lambda h, ids, w, wt, fold=fold, barrier=barrier: pipeline(h, ids, w, wt, fold, barrier))
        ms, out = timed(f, (h, ids, w, wt))
        results["per_layer_ms"][name] = ms
        results["rel_err"][name] = rel_err(out, ref)
        print(f"{name:12s} {ms:7.3f} ms/layer ({ms * 48:6.1f} ms/48 layers)  rel_err={results['rel_err'][name]:.2e}", flush=True)

    idx, tok, groups, hits = jax.jit(compact)(ids)
    x = jax.block_until_ready(h[tok])
    all_valid = jnp.concatenate([jnp.full((N_LOCAL,), CAP // N_LOCAL, jnp.int32), jnp.zeros((1,), jnp.int32)])
    ms, _ = timed(jax.jit(lambda h, tok: h[tok]), (h, tok))
    results["per_layer_ms"]["gather_rows"] = ms
    print(f"{'gather_rows':12s} {ms:7.3f} ms/layer ({ms * 48:6.1f} ms/48 layers)", flush=True)
    cases = [("experts", groups, None, False), ("experts_allvalid", all_valid, None, False),
             ("experts_tm128", groups, 128, False), ("experts_tm256", groups, 256, False),
             ("experts_tm512", groups, 512, False), ("experts_a8", groups, None, True)]
    for name, g, tm, qlhs in cases:
        try:
            ms, _ = timed(jax.jit(lambda x, g, wt, q=qlhs, tm=tm: experts(x, g, wt, quantize_lhs=q, tile_m=tm)), (x, g, wt))
            results["per_layer_ms"][name] = ms
            print(f"{name:16s} {ms:7.3f} ms/layer ({ms * 48:6.1f} ms/48 layers)", flush=True)
        except Exception as exc:
            results["per_layer_ms"][name] = f"error: {type(exc).__name__}: {str(exc)[:200]}"
            print(f"{name:16s} failed: {exc}", flush=True)

    upd = jax.block_until_ready(jnp.ones((CAP, HID), F32))
    ms, _ = timed(jax.jit(lambda upd, tok: jnp.zeros((T, HID), F32).at[tok].add(upd)), (upd, tok))
    results["per_layer_ms"]["scatter_add_f32"] = ms
    print(f"{'scatter_add_f32':16s} {ms:7.3f} ms/layer ({ms * 48:6.1f} ms/48 layers)", flush=True)
    ms, _ = timed(jax.jit(lambda upd, w: upd * w[:, None]), (upd, jnp.ones((CAP,), F32)))
    results["per_layer_ms"]["weighting_f32"] = ms
    print(f"{'weighting_f32':16s} {ms:7.3f} ms/layer ({ms * 48:6.1f} ms/48 layers)", flush=True)

    a8 = jax.jit(lambda h, ids, w, wt: pipeline_a8(h, ids, w, wt))
    ms, out = timed(a8, (h, ids, w, wt))
    results["per_layer_ms"]["fold_a8"] = ms
    results["rel_err"]["fold_a8"] = rel_err(out, ref)
    print(f"{'fold_a8':12s} {ms:7.3f} ms/layer ({ms * 48:6.1f} ms/48 layers)  rel_err={results['rel_err']['fold_a8']:.2e}", flush=True)

    with open(f"{args.out}/bench_prefill_moe.json", "w") as fh:
        json.dump(results, fh, indent=2)


def pipeline_a8(h, ids, w, wt):
    idx, tok, groups, hits = compact(ids)
    sel_w = w.reshape(-1).astype(F32)[idx] * (jnp.arange(CAP) < hits).astype(F32)
    upd = experts(h[tok], groups, wt, fold_w=sel_w, quantize_lhs=True).astype(F32)
    upd, tok = jax.lax.optimization_barrier((upd, tok))
    return jnp.zeros((T, HID), F32).at[tok].add(upd).astype(BF16)


if __name__ == "__main__":
    main()
