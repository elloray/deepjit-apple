#!/bin/sh
# A private run directory keeps all generated assets and caches out of the repo.
set -eu
# Resolve the examples/coreai compatibility link before walking up to the repository.
CDPATH= cd -P "$(dirname "$0")/../../.."
parent=${D:-"$PWD/build/coreai"}
mkdir -p "$parent"
D=$(mktemp -d "$parent/run.XXXXXXXX")
export D
echo "Run directory: $D"
mkdir -p "$D/build" "$D/tmp" "$D/home/Library/Caches"
export UV_CACHE_DIR="$D/uv-cache" TMPDIR="$D/tmp" CLANG_MODULE_CACHE_PATH="$D/modules"
export UV_PYTHON_INSTALL_DIR="$D/python" PYTHONDONTWRITEBYTECODE=1
if [ -n "${DEEPJIT_COREAI_VENV:-}" ]; then
    export PATH="$DEEPJIT_COREAI_VENV/bin:$PATH"
    python -c 'from importlib.metadata import version; assert version("coreai-core") == "1.0.0"'
else
    uv venv --python 3.12 "$D/venv"
    . "$D/venv/bin/activate"
    uv pip install coreai-core==1.0.0 numpy==2.5.5 pybind11==3.1.0 pytest==9.2.0
fi
export PYTHONPATH="$PWD:$D/build" COREAI_JIT_CACHE_DIR="$D/cache"
export HOME="$D/home" CFFIXED_USER_HOME="$D/home" USE_OS_COREAI=1
unset USE_LOCAL_COREAI
python - <<'CHECKS'
import os
import subprocess
import sys
from examples.coreai.power import exclusive
with exclusive():
    subprocess.run(["apple/examples/coreai/build.sh", os.path.join(os.environ["D"], "build")], check=True)
    dest = os.path.join(os.environ["D"], "hello.aimodel")
    for mode in ("save", "run"):
        subprocess.run([sys.executable, "apple/examples/coreai/smoke.py", mode, dest], check=True)
    subprocess.run([sys.executable, "apple/examples/coreai/basic.py"], check=True)
    # The workload tests take this lock themselves.
    subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                    "--ignore=apple/tests/coreai/test_workloads.py", "apple/tests/coreai", "tests/test_executor.py"],
                   check=True)
CHECKS
DEEPJIT_COREAI_TEST_DEVICE=1 python -m pytest -q -p no:cacheprovider apple/tests/coreai/test_workloads.py
if [ "${1:-}" = "--check-only" ]; then
    exit 0
fi
out="$D/build/results"
python -m examples.coreai.lifecycle "$out"
python -m examples.coreai.layouts "$out" 32
python -m examples.coreai.benchmark all --out "$out" "$@"
python -m examples.coreai.report "$out"

for flag in "$@"; do
    if [ "$flag" = "--ablate" ]; then
        python -m examples.coreai.probes "$out/probes.json"
        python -m examples.coreai.boundaries --out "$out"
        python -m examples.coreai.boundaries --out "$out" --backings
        python -m examples.coreai.audit "$out"
        break
    fi
done
