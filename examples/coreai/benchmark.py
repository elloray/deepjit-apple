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
import tempfile
import time

from deep_jit.coreai import canonical
from deep_jit.coreai.routing import Router, GOALS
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


def candidates(task):
    from .graphs import ENCODERS, DECODERS
    kinds = ENCODERS if task == "encoder" else DECODERS
    return [d + "/" + k for k in kinds for d in ("gpu", "ane") if k != "slice" or d == "gpu"]


def context(env, task, n):
    from .graphs import graph
    spec, _ = graph(n, "original" if task == "encoder" else "full").snapshot()
    key = {k: env[k] for k in ("hardware", "memory", "toolchain", "supply", "macmon")}
    return dict(**key, task=task, length=n, model=hashlib.sha256(spec.encode()).hexdigest(),
                suite=1)


def routes(out, ctx, pool):
    phases = {"encode": 0} if ctx["task"] == "encoder" else {"request1": 1, "request16": 16}
    return {p: Router(out / "plans", dict(**ctx, phase=p, steps=s), pool) for p, s in phases.items()}


def child(job, timeout):
    cmd = [sys.executable, "-X", "faulthandler", "-m", "examples.coreai.measure", canonical(job)]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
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


def check_space(out):
    """Reserve scratch space where the worker actually writes its artifacts."""
    home = Path(os.environ.get("CFFIXED_USER_HOME") or Path.home())
    cache = os.getenv("COREAI_JIT_CACHE_DIR") or os.getenv("DJ_JIT_CACHE_DIR") or str(Path.home() / ".dj")
    roots = [out, home, Path(tempfile.gettempdir()), *(Path(p) for p in cache.split(":"))]
    for path, gib in [(Path("/"), 1)] + [(root, 2) for root in roots]:
        # A cache miss can create a previously absent directory.
        parent = path.resolve()
        while not parent.exists():
            parent = parent.parent
        reserve = gib * 1024**3
        free = shutil.disk_usage(parent).free
        if free < reserve:
            raise RuntimeError(f"low disk space at {parent}: {free} bytes free, {reserve} required")


def group(args, task, n, mode):
    out = args.out
    name = f"{mode}-{task}-{n}"
    env = environment()
    pool = candidates(task)
    ctx = context(env, task, n)
    routers = routes(out, ctx, pool)
    selection = []
    phases = ["encode"] if task == "encoder" else ["prefill", "decode", "chain16", "request1", "request16"]
    targets = {c: phases for c in pool}
    if mode == "evaluate":
        targets = {}
        for phase, router in routers.items():
            if not router.path.exists():
                raise RuntimeError(f"no current calibration for {task} {n}, run calibrate")
            for goal in GOALS:
                for device in ("auto", "gpu", "ane"):
                    try:
                        choice = router.choose(goal, device)
                    except RuntimeError as err:
                        selection.append(dict(phase=phase, goal=goal, device=device, error=str(err)))
                        continue
                    selection.append(dict(phase=phase, goal=goal, device=device, **vars(choice)))
                    requested = targets.setdefault(choice.candidate, [])
                    if phase not in requested:
                        requested.append(phase)
        # Also compare against fixed baselines, or every qualified alternative.
        for phase, router in routers.items():
            failed = json.loads(router.path.read_text())["failed"]
            for c in (pool if args.evaluate_all else pool[:2]):
                if c in failed:
                    continue
                requested = targets.setdefault(c, [])
                if phase not in requested:
                    requested.append(phase)
    seed = args.evaluation_seed if mode == "evaluate" else args.calibration_seed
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
                check_space(out)
                job = dict(mode=mode, length=n, seed=seed, candidate=candidate,
                           phases=targets[candidate], errors=errors.get(candidate))
                print(name, i, candidate, flush=True)
                result, failure = child(job, args.timeout)
                if failure:
                    failures.append(dict(candidate=candidate, round=i, **failure))
                    print(failure["reason"], failure["exit_code"], flush=True)
                else:
                    errors[candidate] = result["errors"]
                    for r in result["rows"]:
                        rows.append(dict(candidate=candidate, round=i, cache=result["cache"],
                                         recovered=result["recovered"],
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
    parser.add_argument("--timeout", type=int, default=150)
    parser.add_argument("--calibration-seed", type=int, default=71)
    parser.add_argument("--evaluation-seed", type=int, default=907)
    parser.add_argument("--evaluate-all", action="store_true",
                        help="independently time all qualified full requests, including unselected peers")
    args = parser.parse_args()
    if abs(args.calibration_seed - args.evaluation_seed) < 2:
        parser.error("keep both evaluation sessions independent of the calibration seeds")
    args.out.mkdir(parents=True, exist_ok=True)
    for task, lengths in [("encoder", args.encoder), ("decoder", args.decoder)]:
        for n in lengths:
            with exclusive():
                for mode in (["calibrate", "evaluate"] if args.mode == "all" else [args.mode]):
                    group(args, task, n, mode)


if __name__ == "__main__":
    main()
