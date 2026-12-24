#!/bin/sh
# A private run directory keeps all generated assets and caches out of the repo.
set -eu
cd "$(dirname "$0")/../.."
parent=${D:-"$PWD/build/coreai"}
mkdir -p "$parent"
D=$(mktemp -d "$parent/run.XXXXXXXX")
export D
echo "Run directory: $D"
mkdir -p "$D/build" "$D/tmp" "$D/home/Library/Caches"
export UV_CACHE_DIR="$D/uv-cache" TMPDIR="$D/tmp" CLANG_MODULE_CACHE_PATH="$D/modules"
export UV_PYTHON_INSTALL_DIR="$D/python" PYTHONDONTWRITEBYTECODE=1
uv venv --python 3.12 "$D/venv"
. "$D/venv/bin/activate"
uv pip install coreai-core==1.0.0 numpy==2.5.5 pybind11==3.1.0 pytest==9.2.0
examples/coreai/build.sh "$D/build"
export PYTHONPATH="$PWD:$D/build" COREAI_JIT_CACHE_DIR="$D/cache"
export HOME="$D/home" CFFIXED_USER_HOME="$D/home" USE_OS_COREAI=1
unset USE_LOCAL_COREAI
python examples/coreai/smoke.py save "$D/hello.aimodel"
python examples/coreai/smoke.py run "$D/hello.aimodel"
python examples/coreai/basic.py
DEEPJIT_COREAI_TEST_DEVICE=1 python -m pytest -q -p no:cacheprovider tests/coreai tests/test_executor.py
out="$D/build/results"
python -m examples.coreai.lifecycle "$out"
python -m examples.coreai.layouts "$out" 32
python -m examples.coreai.benchmark all --out "$out" "$@"
python -m examples.coreai.report "$out"
