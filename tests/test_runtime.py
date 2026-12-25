import os
from pathlib import Path
import subprocess
import sys

import pytest


def test_backend_hooks(tmp_path):
    if not os.getenv("DEEPJIT_ROOT"):
        pytest.skip("set DEEPJIT_ROOT for the C++ backend contract tests")
    root = Path(os.environ["DEEPJIT_ROOT"])
    exe = tmp_path / "runtime"
    subprocess.run([
        os.environ.get("CXX", "c++"), "-std=c++20", "-pthread", "-I", root / "include",
        root / "tests/test_runtime.cpp", "-o", exe, *(["-ldl"] if sys.platform == "linux" else []),
    ], check=True, timeout=60)
    env = dict(os.environ, TEST_JIT_CACHE_DIR=f"{tmp_path}/a:{tmp_path}/b",
               TEST_JIT_DRY_RUN="0", DJ_DISABLE_CACHE_FALLBACK="0")
    subprocess.run([exe, tmp_path], env=env, check=True, timeout=20)
