"""One real request using the plan for this host and prompt shape."""
import argparse
import asyncio
import json
from pathlib import Path

from deep_jit.coreai.routing import Router, GOALS, DEVICES
from .benchmark import candidates, context, environment
from .graphs import graph, entry_name
from .reference import error, forward, inputs
from .session import Decoder
from .validate import vectors


async def run(args):
    n = args.length
    steps = args.steps if args.task == "decoder" else 0
    phase = f"request{steps}" if steps else "encode"
    key = dict(**context(environment(), args.task, n, args.ablate), phase=phase, steps=steps)
    router = Router(args.out / "plans", key, candidates(args.task, args.ablate))

    def factory(kind):
        return graph(n, kind), {"variant": kind}

    choice, jit, kernel, origin = await router.compile(factory, goal=args.goal, device=args.device,
                                                       required=lambda c: ("prefill", "decode") if steps else (entry_name(n, c.variant),))
    if not steps:
        x = inputs(n, 1234)
        y = (await jit.launch(kernel, {"x": x}, entry=entry_name(n, choice.variant)))["y"]
        ref = forward(x)
    else:
        import numpy as np
        prompt, tokens = vectors(n, 1234)
        session = Decoder(jit, kernel, n, choice.variant, host_steps=args.ablate).session()
        y = await session.request(prompt, tokens[:steps])
        ref = forward(np.concatenate([prompt, *tokens[:steps]], axis=3), causal=True)[..., -1:]
    print(json.dumps(dict(**vars(choice), phase=phase, cache=origin, relative_l2=error(y, ref))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("encoder", "decoder"))
    parser.add_argument("length", type=int)
    parser.add_argument("--steps", type=int, default=16, choices=range(1, 17))
    parser.add_argument("--ablate", action="store_true")
    parser.add_argument("--device", default="auto", choices=DEVICES)
    parser.add_argument("--goal", default="latency", choices=GOALS)
    parser.add_argument("--out", type=Path, default=Path("build/coreai/results"))
    from .power import exclusive
    with exclusive():
        asyncio.run(run(parser.parse_args()))
