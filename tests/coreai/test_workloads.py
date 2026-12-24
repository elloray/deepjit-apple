"""Small, opt-in device regressions. Crash-prone SDK work stays in children."""
import json
import os
import subprocess
import sys

import pytest

from examples.coreai.power import exclusive

pytestmark = pytest.mark.skipif(os.getenv("DEEPJIT_COREAI_TEST_DEVICE") != "1",
                                reason="opt-in Core AI device tests")


@pytest.fixture(scope="module", autouse=True)
def device_lock():
    with exclusive():
        yield


@pytest.mark.parametrize("kind,device", [
    ("original", "gpu"), ("heads", "ane"), ("fused", "ane"), ("dynamic", "gpu"),
    ("fixed", "ane"), ("split_channels", "ane"), ("split_heads", "ane"),
    ("q128", "ane"), ("hq256", "ane"),
    ("full", "gpu"), ("explicit", "gpu"), ("slice", "gpu"), ("gated", "ane"),
])
def test_transformer(tmp_path, kind, device):
    p = subprocess.run([sys.executable, "-m", "examples.coreai.validate", "32", kind, device, "907"],
                       capture_output=True, timeout=150, text=True,
                       env={**os.environ, "COREAI_JIT_CACHE_DIR": str(tmp_path)})
    assert p.returncode == 0, (p.returncode, p.stderr)
    result = json.loads(p.stdout)
    assert result["max_error"] < .005
    if kind in {"full", "explicit", "slice", "gated", "fixed", "split_channels", "split_heads"}:
        assert len(result["errors"]) == 21
