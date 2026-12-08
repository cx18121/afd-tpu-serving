#!/usr/bin/env python3
"""psum_scatter_rows with AFD_RS_CHUNK_MB column chunks must match one
psum_scatter exactly, on 8 CPU devices.

  uv run --with jax==0.10.2 python tests/test_afd_prefill_combine.py
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=8"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "afd"))

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from sglang_pingpong import psum_scatter_rows

failures = []


def check(name, a, b, tol):
    err = float(np.abs(np.asarray(a, np.float32) - np.asarray(b, np.float32)).max())
    ok = err <= tol
    print(("PASS " if ok else "FAIL ") + f"{name}: max abs diff {err:.2e}")
    if not ok:
        failures.append(name)


rng = np.random.default_rng(0)
mesh = Mesh(np.array(jax.devices()), ("data",))
x = jax.device_put(jnp.asarray(rng.standard_normal((8 * 8 * 64, 2048)), jnp.bfloat16), NamedSharding(mesh, P("data")))
fns = {}
for mb in ("0", "1"):
    os.environ["AFD_RS_CHUNK_MB"] = mb
    fns[mb] = jax.jit(jax.shard_map(psum_scatter_rows, mesh=mesh, in_specs=P("data"), out_specs=P("data"), check_vma=False))(x)
check("psum_scatter_rows chunked == single", fns["1"], fns["0"], 0.0)

sys.exit(1 if failures else 0)
