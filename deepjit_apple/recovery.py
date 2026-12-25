"""Inspect a verified asset under its publication marker, without running a graph."""
import asyncio
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback


_MARKER = "Foundation._GenericObjCError"


def lookup_failure(error):
    """The Python SDK uses RuntimeError for both model and function load failures."""
    if _MARKER not in str(error):
        return False
    from coreai import runtime as rt
    # Match the public SDK method itself, never a line number or a DeepJIT frame.
    # A static family with no usable entries may have lost the individual traces.
    method = getattr(rt.AIModel.load_function, "__code__", None)
    return (any(frame.f_code is method for frame, _ in traceback.walk_tb(error.__traceback__))
            or str(error).startswith("no usable entries: "))


def _open(model):
    from coreai import runtime as rt
    from .diagnostics import specialization_options
    return asyncio.run(rt.AIModel.load(model, specialization_options("ane")))


def _failed_entries(model_path, entries):
    """Recheck the SDK under the lock. Never evict a usable sibling or a mixed failure."""
    model = _open(model_path)
    failed = []
    for name in entries:
        try:
            model.load_function(name)
        except RuntimeError as err:
            if _MARKER not in str(err):
                raise
            failed.append(name)
    if failed and len(failed) != len(entries):
        raise RuntimeError("refusing to invalidate a partially usable entry family")
    return failed


def _prime(asset, scratch):
    # The parent owns the marker. This child must never take it again or launch.
    with tempfile.TemporaryDirectory(dir=scratch, prefix="ane-prime-") as home:
        (Path(home) / "Library/Caches").mkdir(parents=True)
        env = dict(os.environ, HOME=home, CFFIXED_USER_HOME=home, TMPDIR=home,
                   XDG_CACHE_HOME=str(Path(home) / ".cache"), PYTHONDONTWRITEBYTECODE="1")
        proc = subprocess.run([sys.executable, "-m", "deepjit_apple.recovery", str(asset)],
                              capture_output=True, timeout=60, env=env, text=True)
        if proc.returncode:
            raise RuntimeError(f"prime exit {proc.returncode}: {proc.stderr[-600:]}")


def repair(asset, *, invalidate, scratch):
    """Synchronous worker. DeepJIT must be free to take its own lock on retry."""
    import fcntl
    from deep_jit.coreai import verify_asset

    asset = Path(asset).resolve()
    model = asset / "model.aimodel"
    with (asset / ".committed").open("rb") as marker:
        fcntl.flock(marker, fcntl.LOCK_EX)
        entries = verify_asset(asset)["entries"]
        failed = _failed_entries(model, entries)
        if not failed:
            # A transient lookup or another process may already have fixed it.
            return {"method": "reopen", "entry": None}
        if invalidate is not None:
            invalidate(model)
            method = "invalidate"
        elif scratch is not None:
            _prime(asset, scratch)
            method = "prime"
        else:
            raise RuntimeError("missing ANE repair policy")
        return {"method": method, "entry": failed[0]}


if __name__ == "__main__":
    from deep_jit.coreai import verify_asset

    path = Path(sys.argv[1])
    graph = verify_asset(path)
    if _failed_entries(path / "model.aimodel", graph["entries"]):
        raise RuntimeError("could not reopen ANE functions in isolated home")
