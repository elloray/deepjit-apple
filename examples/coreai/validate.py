"""Run each variant in a separate worker, never probe ANE slice_update."""
import asyncio
import json
import sys

import numpy as np

from deep_jit.coreai import Runtime
from .graphs import graph, ENCODERS
from .reference import inputs, forward, error, projected_cache, cache_error
from .session import Decoder


async def prepare(n, kind, device):
    if kind == "slice" and device != "gpu":
        raise ValueError("unsafe preference for slice_update")
    jit = Runtime(device=device)
    kernel, origin = await jit.compile(graph(n, kind), options={"variant": kind})
    if kind in ENCODERS:
        async def run(x):
            return (await jit.launch(kernel, {"x": x}))["y"]
        return run, origin
    return Decoder(jit, kernel, n, kind), origin


def vectors(n, seed):
    data = inputs(n + 16, seed)
    return np.ascontiguousarray(data[..., :n]), [
        np.ascontiguousarray(data[..., i:i+1]) for i in range(n, n + 16)]


async def check(model, n, seed):
    if not isinstance(model, Decoder):
        x = inputs(n, seed)
        return [error(await model(x), forward(x))]
    a, b = model.session(), model.session()
    p, t = vectors(n, seed)
    other, u = vectors(n, seed + 1)
    ref = forward(np.concatenate([p, *t], axis=3), causal=True)
    ref_b = forward(np.concatenate([other, *u[:2]], axis=3), causal=True)
    errors = [error(await a.prefill(p), ref[..., :n]), error(await b.prefill(other), ref_b[..., :n])]
    pa = projected_cache(np.concatenate([p, *t], axis=3))
    pb = projected_cache(np.concatenate([other, *u[:2]], axis=3))
    errors[0] = max(errors[0], cache_error(a, pa, n))
    errors[1] = max(errors[1], cache_error(b, pb, n))
    for i, x in enumerate(t):
        pos = n + i
        errors.append(error(await a.decode(x), ref[..., pos:pos+1]))
        errors[-1] = max(errors[-1], cache_error(a, pa, pos+1))
        if i < 2:
            errors.append(error(await b.decode(u[i]), ref_b[..., pos:pos+1]))
            errors[-1] = max(errors[-1], cache_error(b, pb, pos+1))
    for bad in (a.decode(t[0]), a.prefill(p.astype(np.float32)), a.prefill(t[0]), a.request(p, []),
                a.request(p, t + t)):
        try:
            await bad
        except ValueError:
            continue
        raise AssertionError("invalid input accepted")
    a.reset()
    try:
        await a.decode(t[0])
    except ValueError:
        pass
    else:
        raise AssertionError("decode without prefill")
    await b.prefill(p)
    errors.append(error(await b.decode(t[0]), ref[..., n:n+1]))
    errors[-1] = max(errors[-1], cache_error(b, pa, n+1))
    return errors


async def main(n, kind, device, seed):
    model, origin = await prepare(int(n), kind, device)
    errors = await check(model, int(n), int(seed))
    print(json.dumps(dict(device=device, variant=kind, length=int(n), cache=origin,
                          seed=int(seed), errors=errors, max_error=max(errors))))


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:]))
