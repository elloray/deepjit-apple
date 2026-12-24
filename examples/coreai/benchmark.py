"""Serial benchmark controller with crash isolation and reusable route plans."""
import argparse
from contextlib import nullcontext
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import tempfile

from deep_jit.coreai import canonical
from deep_jit.coreai.routing import Router, GOALS, DEVICES
from .power import exclusive, integrate, monitor, read_log


ENCODER = (256, 512, 1024, 2048, 4096)
DECODER = (32, 64, 128, 256, 1024, 2048)


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def environment():
    from deep_jit.coreai._bridge import compiler_info
    power = command("pmset", "-g", "batt").splitlines()[0]
    return dict(toolchain=json.loads(compiler_info()), python=platform.python_version(),
                hardware=command("sysctl", "-n", "machdep.cpu.brand_string"),
                memory=command("sysctl", "-n", "hw.memsize"), supply=power,
                macmon=command("macmon", "--version") if shutil.which("macmon") else None,
                pybind=version("pybind11"), clang=command("clang++", "--version").splitlines()[0],
                idle_subtracted=False, load_avg=os.getloadavg(), timestamp=time.time())


def candidates(task, ablate=False, long_context=False):
    from .graphs import ENCODERS, DECODERS, CHUNKED, FIXED
    if long_context:
        if task == "encoder":
            return ["gpu/original", "ane/original", "ane/heads", *["ane/" + k for k in CHUNKED]]
        return ["gpu/full", "ane/full", "gpu/explicit", "ane/explicit", "ane/gated",
                "ane/fixed", "ane/split_channels", "ane/split_heads"]
    if ablate:
        names = (["original", "heads", "fused", "dynamic", "multi", *CHUNKED]
                 if task == "encoder" else ["full", "explicit", "gated", *FIXED])
        return [f"{d}/{names[0]}" for d in ("gpu", "ane", "default", "cpu")] + [
            f"ane/{name}" for name in names[1:]]
    kinds = ([k for k in ENCODERS if k not in CHUNKED and k != "multi"]
             if task == "encoder" else [k for k in DECODERS if k not in FIXED])
    legacy = [d + "/" + k for k in kinds for d in ("gpu", "ane") if k != "slice" or d == "gpu"]
    return legacy + [d + "/" + kinds[0] for d in ("default", "cpu")]


def context(env, task, n, ablate=False, long_context=False, fresh_workers=False):
    from .graphs import graph
    spec, _ = graph(n, "original" if task == "encoder" else "full").snapshot()
    key = {k: env[k] for k in ("hardware", "memory", "toolchain", "supply", "macmon")}
    return dict(**key, task=task, length=n, model=hashlib.sha256(spec.encode()).hexdigest(),
                suite=2, ablate=ablate, long_context=long_context, fresh_workers=fresh_workers,
                revisions=revisions())


def revisions():
    from deep_jit.coreai import attention, layout, reuse
    paths = [Path(m.__file__) for m in (attention, layout, reuse)]
    paths += [Path(__file__).with_name(k + ".py") for k in
              ("benchmark", "graphs", "session", "validate", "measure", "reference", "state_compat")]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def routes(out, ctx, pool):
    phases = {"encode": 0} if ctx["task"] == "encoder" else {"request1": 1, "request16": 16}
    if ctx.get("ablate"):
        phases.pop("request1", None)
    return {p: Router(out / "plans", dict(**ctx, phase=p, steps=s), pool) for p, s in phases.items()}


def home_env(home):
    # Set before the worker imports the SDK. No process-wide environment mutation.
    home = Path(home).resolve()
    (home / "Library/Caches").mkdir(parents=True, exist_ok=True)
    return dict(os.environ, HOME=str(home), CFFIXED_USER_HOME=str(home),
                XDG_CACHE_HOME=str(home / ".cache"))


def child(job, timeout, *, fresh_root=None):
    cmd = [sys.executable, "-X", "faulthandler", "-m", "examples.coreai.measure", canonical(job)]
    try:
        with (tempfile.TemporaryDirectory(dir=fresh_root, prefix="worker-")
              if fresh_root is not None else nullcontext()) as home:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                               env=home_env(home) if home else None)
    except subprocess.TimeoutExpired as e:
        return None, dict(reason=f"timeout after {timeout}s", exit_code=None,
                          stderr=(e.stderr or b"").decode(errors="replace")[-3000:])
    if p.returncode == 0:
        try:
            return json.loads(p.stdout.splitlines()[-1]), None
        except (ValueError, IndexError):
            pass
    return None, dict(reason="worker failed", exit_code=p.returncode, stderr=p.stderr[-4000:])


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def group(args, task, n, mode):
    out = args.out
    name = f"{mode}-{task}-{n}"
    env = environment()
    pool = candidates(task, args.ablate, args.long_context)
    ctx = context(env, task, n, args.ablate, args.long_context, args.fresh_workers)
    routers = routes(out, ctx, pool)
    selection = []
    phases = ["encode"] if task == "encoder" else ["prefill", "decode", "chain16", "request1", "request16"]
    if args.ablate and task == "decoder":
        phases = ["prefill", "decode", "request16"]
    targets = {c: phases for c in pool}
    if mode == "evaluate":
        targets = {}
        for phase, router in routers.items():
            if not router.path.exists():
                raise RuntimeError(f"no current calibration for {task} {n}, run calibrate")
            for goal in GOALS:
                for device in DEVICES:
                    try:
                        choice = router.choose(goal, device)
                    except RuntimeError as err:
                        selection.append(dict(phase=phase, goal=goal, device=device, error=str(err)))
                        continue
                    selection.append(dict(phase=phase, goal=goal, device=device, **vars(choice)))
                    requested = targets.setdefault(choice.candidate, [])
                    if phase not in requested:
                        requested.append(phase)
        # Re-measure fixed baselines independently on the evaluation seed too.
        for c in (pool if args.ablate else pool[:2]):
            if c not in json.loads(next(iter(routers.values())).path.read_text())["failed"]:
                targets[c] = list(routers)
    seed = 907 if mode == "evaluate" else 71
    rows, failures, errors = [], [], {}
    data = dict(mode=mode, seed=seed, context=ctx, environment=env, selection=selection,
                errors=errors, failures=failures, rows=rows, complete=False)
    path = out / (name + ".json")
    raw = out / (name + ".jsonl")
    active = list(targets)
    rounds = 1 if mode == "validate" else 3
    with monitor(raw) if mode != "validate" else nullcontext():
        for i in range(rounds):
            for candidate in active[i:] + active[:i]:
                if any(f["candidate"] == candidate for f in failures):
                    continue
                if min(shutil.disk_usage(out).free, shutil.disk_usage("/").free) < 2 * 1024**3:
                    raise RuntimeError("low disk space")
                job = dict(mode=mode, length=n, seed=seed, candidate=candidate,
                           phases=targets[candidate], errors=errors.get(candidate), ablate=args.ablate,
                           long_context=args.long_context)
                print(name, i, candidate, flush=True)
                result, failure = child(job, args.timeout, fresh_root=out if args.fresh_workers else None)
                if failure:
                    failures.append(dict(candidate=candidate, round=i, **failure))
                    print(failure["reason"], failure["exit_code"], flush=True)
                else:
                    errors[candidate] = result["errors"]
                    for r in result["rows"]:
                        rows.append(dict(candidate=candidate, round=i, cache=result["cache"],
                                         max_error=max(result["errors"]), **r))
                write(path, data)
    if mode != "validate":
        samples = read_log(raw)
        for row in rows:
            row.update(integrate(row, samples))
    if mode == "calibrate":
        failed = {f["candidate"] for f in failures}
        for phase, router in routers.items():
            router.fit(rows, phase, 0 if phase == "encode" else int(phase[7:]), failed)
    data["complete"] = True
    write(path, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["validate", "calibrate", "evaluate", "all"])
    parser.add_argument("--out", type=Path, default=Path("build/coreai/results"))
    parser.add_argument("--encoder", nargs="*", type=int, default=ENCODER)
    parser.add_argument("--decoder", nargs="*", type=int, default=DECODER)
    parser.add_argument("--ablate", action="store_true", help="compare individual optimizations, replay every qualified candidate")
    parser.add_argument("--long-context", action="store_true",
                        help="matched full/KV and query-block ablations, up to 384 head/chunk groups")
    parser.add_argument("--fresh-workers", action="store_true",
                        help="use a disposable SDK home per process, sharing committed DeepJIT assets")
    parser.add_argument("--timeout", type=int, default=150)
    args = parser.parse_args()
    if args.long_context:
        args.ablate = True
    args.out.mkdir(parents=True, exist_ok=True)
    for task, lengths in [("encoder", args.encoder), ("decoder", args.decoder)]:
        for n in lengths:
            with exclusive():
                for mode in (["calibrate", "evaluate"] if args.mode == "all" else [args.mode]):
                    group(args, task, n, mode)


if __name__ == "__main__":
    main()
