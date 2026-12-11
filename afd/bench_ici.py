"""ICI microbenchmark on a v6e 2x4 slice, with AFD's row_snake placement.

  python3 bench_ici.py --out DIR      (inside the sglang-jax image, all 8 chips)

For each size t (rows per attention chip: decode 16 to 128, prefill 2048), one layer:
  dispatch: every expert chip gets all 4 attention chips' packed rows [t, 2064]
  combine:  every attention chip gets the sum of the 4 expert chips' partial outputs
            for its own t tokens [t, 2048]
Patterns:
  xla8     one XLA collective over all 8 chips, as AFD does today
           (all_gather / psum_scatter, attention or expert halves padded)
  col_row  column hop plus an XLA collective along one row
  split    2/3 of the rows go column then expert row, 1/3 attention row then column,
           row collectives built from ppermutes so only the needed row takes part
  direct   every attention chip sends to (or receives from) all 4 expert chips at once,
           4 concurrent ppermutes of at most 4 hops, fp32 sum for combine
Also point-to-point at 64 KB and 8.4 MB between chips 1, 3 and 4 hops apart.
Times are device time per call: (t_50 - t_1) / 49 inside one jit.
"""
import argparse
import json
import os
import statistics
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from sglang_afd_layer import order_devices_2x4_for_afd

try:
    from jax import shard_map
except ImportError:
    from jax.experimental.shard_map import shard_map

HID, PACK = 2048, 2064
BF16, F32 = jnp.bfloat16, jnp.float32
AXES = ("role", "pos")
DOWN = [(i, 4 + i) for i in range(4)]
UP = [(4 + i, i) for i in range(4)]
SIZES = tuple(int(v) for v in os.environ.get("BENCH_SIZES", "16,32,64,128,2048").split(","))


def wall_ms(fn, x, iters=10):
    jax.block_until_ready(fn(x))
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        jax.block_until_ready(fn(x))
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times)


def timed(body, feed, mesh, spec, x, k=50):
    step = shard_map(lambda b: feed(body(b)), mesh=mesh, in_specs=spec, out_specs=spec)

    def looped(n):
        return jax.jit(lambda x: jax.lax.fori_loop(0, n, lambda i, c: step(c), x))

    return (wall_ms(looped(k), x) - wall_ms(looped(1), x)) / (k - 1)


def by_source(outs):
    """outs[o] on row position p came from position (p - o) % 4; reorder by source."""
    pos = jax.lax.axis_index("pos")
    return jnp.stack(outs)[jnp.argsort((pos - jnp.arange(4)) % 4)]


def row_gather(x, row):
    return by_source([x] + [jax.lax.ppermute(x, AXES, [(row * 4 + i, row * 4 + (i + o) % 4) for i in range(4)])
                            for o in (1, 2, 3)])


def row_reduce_scatter(x4, row):
    pos = jax.lax.axis_index("pos")
    acc = jnp.take(x4, pos, axis=0).astype(F32)
    for o in (1, 2, 3):
        payload = jnp.take(x4, (pos + o) % 4, axis=0)
        acc = acc + jax.lax.ppermute(payload, AXES, [(row * 4 + i, row * 4 + (i + o) % 4) for i in range(4)]).astype(F32)
    return acc.astype(x4.dtype)


def patterns(t):
    split = max(8, (2 * t // 3) // 8 * 8)

    def d_xla8(b):
        return jax.lax.all_gather(b, "data", tiled=False)[:4].reshape(4 * t, PACK)

    def d_col_row(b):
        return jax.lax.all_gather(jax.lax.ppermute(b, "role", [(0, 1)])[0], "pos", tiled=True)[None]

    def d_split(b):
        x = b[0]
        g1 = row_gather(jax.lax.ppermute(x[:split], AXES, DOWN), row=1)
        g2 = jax.lax.ppermute(row_gather(x[split:], row=0), AXES, DOWN)
        return jnp.concatenate([g1, g2], axis=1).reshape(4 * t, PACK)[None]

    def d_direct(b):
        x = b[0]
        outs = [jax.lax.ppermute(x, AXES, [(i, 4 + (i + o) % 4) for i in range(4)]) for o in range(4)]
        return by_source(outs).reshape(4 * t, PACK)[None]

    def c_xla8(b):
        full = jnp.concatenate([b, jnp.zeros((4 * t, HID), BF16)], axis=0)
        return jax.lax.psum_scatter(full, "data", scatter_dimension=0, tiled=True)

    def c_col_row(b):
        return jax.lax.ppermute(jax.lax.psum_scatter(b[0], "pos", scatter_dimension=0, tiled=True), "role", [(1, 0)])[None]

    def c_split(b):
        x = b[0].reshape(4, t, HID)
        u1 = jax.lax.ppermute(row_reduce_scatter(x[:, :split], row=1), AXES, UP)
        u2 = row_reduce_scatter(jax.lax.ppermute(x[:, split:], AXES, UP), row=0)
        return jnp.concatenate([u1, u2], axis=0)[None]

    def c_direct(b):
        x = b[0].reshape(4, t, HID)
        pos = jax.lax.axis_index("pos")
        acc = jnp.zeros((t, HID), F32)
        for o in range(4):
            payload = jnp.take(x, (pos + o) % 4, axis=0)
            acc = acc + jax.lax.ppermute(payload, AXES, [(4 + i, (i + o) % 4) for i in range(4)]).astype(F32)
        return acc.astype(BF16)[None]

    dispatch = {"xla8": d_xla8, "col_row": d_col_row, "split": d_split, "direct": d_direct}
    combine = {"xla8": c_xla8, "col_row": c_col_row, "split": c_split, "direct": c_direct}
    return dispatch, combine


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=".")
    args = ap.parse_args()
    res = {"devices": [], "ms": {}, "checks": {}}

    snake = order_devices_2x4_for_afd(jax.devices(), 4, "row_snake")
    attn, exp = snake[:4], list(reversed(snake[4:]))
    for role, devs in (("attn", attn), ("expert", exp)):
        for i, d in enumerate(devs):
            res["devices"].append({"role": role, "pos": i, "id": d.id, "coords": list(getattr(d, "coords", []))})
    print("devices (role, pos, id, coords):", [(r["role"], r["pos"], r["id"], r["coords"]) for r in res["devices"]], flush=True)
    mesh8 = Mesh(np.array(snake), ("data",))
    mesh2 = Mesh(np.array([attn, exp]), AXES)
    spec8, spec2 = P("data"), P("role", "pos")

    for name, (s, d) in {"col_A0_E0": (0, 7), "row_A0_A1": (0, 1), "row_A0_A3": (0, 3), "far_A0_E3": (0, 4)}.items():
        for label, nbytes in (("64KB", 64 * 1024), ("8MB", 2048 * PACK * 2)):
            rows = max(1, nbytes // (PACK * 2))
            x = jax.device_put(jnp.ones((8 * rows, PACK), BF16), NamedSharding(mesh8, spec8))
            ms = timed(lambda b, s=s, d=d: jax.lax.ppermute(b, "data", [(s, d)]), lambda o: o, mesh8, spec8, x)
            res["ms"][f"p2p_{name}_{label}"] = ms
            print(f"p2p {name:10s} {label:5s} {ms * 1000:8.1f} us  {rows * PACK * 2 / ms / 1e6:6.1f} GB/s", flush=True)

    rng = np.random.default_rng(0)
    for t in SIZES:
        dispatch, combine = patterns(t)
        packed = jnp.asarray(rng.standard_normal((8 * t, PACK)), BF16)
        x8 = jax.device_put(packed, NamedSharding(mesh8, spec8))
        x2 = jax.device_put(packed.reshape(2, 4 * t, PACK), NamedSharding(mesh2, spec2))
        ref = np.asarray(packed[: 4 * t])
        for name, fn in dispatch.items():
            mesh, spec, x = (mesh8, spec8, x8) if name == "xla8" else (mesh2, spec2, x2)
            feed = (lambda o: o[:t]) if name == "xla8" else (lambda o: o[:, :t])
            res["ms"][f"dispatch_{name}_t{t}"] = timed(fn, feed, mesh, spec, x)
            out = np.asarray(jax.jit(shard_map(fn, mesh=mesh, in_specs=spec, out_specs=spec))(x))
            if name == "xla8":
                ok = all(np.array_equal(out.reshape(8, 4 * t, PACK)[7 - i], ref) for i in range(4))
            else:
                ok = all(np.array_equal(out.reshape(2, 4, 4 * t, PACK)[1, i], ref) for i in range(4))
            res["checks"][f"dispatch_{name}_t{t}_ok"] = bool(ok)

        part = jnp.asarray(rng.standard_normal((8, 4 * t, HID)), BF16).at[:4].set(0)
        expect = np.asarray(part[4:].astype(F32).sum(0)).reshape(4, t, HID)
        y8 = jax.device_put(part.reshape(8 * 4 * t, HID), NamedSharding(mesh8, spec8))
        y2 = jax.device_put(part.reshape(2, 16 * t, HID), NamedSharding(mesh2, spec2))
        for name, fn in combine.items():
            mesh, spec, y = (mesh8, spec8, y8) if name == "xla8" else (mesh2, spec2, y2)
            feed = (lambda o: jnp.tile(o, (4, 1))) if name == "xla8" else (lambda o: jnp.tile(o, (1, 4, 1)))
            res["ms"][f"combine_{name}_t{t}"] = timed(fn, feed, mesh, spec, y)
            out = np.asarray(jax.jit(shard_map(fn, mesh=mesh, in_specs=spec, out_specs=spec))(y).astype(F32))
            got = out.reshape(8, t, HID)[:4] if name == "xla8" else out.reshape(2, 4, t, HID)[0]
            res["checks"][f"combine_{name}_t{t}_max_abs_err"] = float(np.max(np.abs(got - expect)))

        line = "  ".join(f"{k}={res['ms'][f'dispatch_{k}_t{t}'] * 1000:7.1f}" for k in dispatch)
        print(f"t={t:5d} dispatch us: {line}", flush=True)
        line = "  ".join(f"{k}={res['ms'][f'combine_{k}_t{t}'] * 1000:7.1f}" for k in combine)
        print(f"t={t:5d} combine  us: {line}", flush=True)

    print("checks:", res["checks"], flush=True)
    with open(f"{args.out}/bench_ici.json", "w") as fh:
        json.dump(res, fh, indent=2)


if __name__ == "__main__":
    main()
