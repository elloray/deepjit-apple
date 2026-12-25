# DeepJIT Apple

Optional Core AI graph optimizations, benchmark workloads, request routing
and offline reports for Apple silicon. The generic Core AI backend is built
from a separate DeepJIT checkout. This project neither patches its package
nor adds a dependency to DeepJIT.

## Start with the portable checks

Run these commands from this repository with Python 3.11 or later.

```sh
uv venv --python 3.12 .venv
. .venv/bin/activate
uv pip install '.[test]'
python -m pytest -q
```

Device-dependent tests are skipped when the SDK, backend or explicit test
flag is absent. Routing and report replay do not load Core AI or PyTorch.

## Run on a Mac

Use Apple silicon with macOS 27, Apple Clang and Python 3.12. Set
`DEEPJIT_ROOT` to a checkout exposing `deep_jit.coreai` and
`csrc/coreai/build.sh`. The split was tested against `codex/coreai-upstream`
based on upstream `ca6c35f`. Use an absolute path when calling from elsewhere.

```sh
export DEEPJIT_ROOT=/path/to/DeepJIT
export D=/path/to/writable/benchmark-area
./run.sh --check-only
```

The [runner](run.sh) builds the extension inside a new run directory, checks
a weighted graph through the C++ runtime, runs portable tests, then exercises
13 device cases including fresh-process disk reload. It uses `uv` to create
a private environment by default. To reuse an environment with coreai-core
1.0.0, NumPy, pybind11 and pytest, set `DEEPJIT_COREAI_VENV` to its root.
Use `--invalidate-ane-cache` for the optional Swift build and explicit targeted
recovery. Plain checks require both a cold load and an unaided reload. A failed
lookup fails that test. With `./run.sh --check-only --invalidate-ane-cache`,
an ANE test may recover a matching SDK failure once. Each recovery emits a
warning. Other failures remain visible. Run one suite at a time.
The scripts share `/tmp/ane-optimization-benchmark.lock`.

[Reproduction guide](docs/README.md) covers calibration, independent evaluation,
the report viewer and replay from archived inputs.

## Modules

| Module | Responsibility |
| --- | --- |
| [attention](deepjit_apple/attention.py) | Head grouping and query tiles with all keys visible |
| [layout](deepjit_apple/layout.py) | Strides, estimated storage and window transforms |
| [reuse](deepjit_apple/reuse.py) | Request-scoped reuse and slot updates |
| [routing](deepjit_apple/routing.py) | Plan persistence, candidate ranking and runtime selection |
| [diagnostics](deepjit_apple/diagnostics.py) | Optional SDK model and function inspection |
| [benchmarks](deepjit_apple/benchmarks/) | Transformer builders, numerical validation, workers, power and reports |

Input binding, asset integrity, device loading and the C++ caches remain in
DeepJIT. The experimental Adaptive Inference engine is an independent project.
A device preference does not identify operator placement.

## Provenance

Extracted by path from the DeepJIT fork at `2da3d13` with the [MIT license](LICENSE).
Filtered commits have new IDs. IDs and observations in [design notes](docs/DESIGN.md),
[baseline](docs/RESULTS.zh.md), [ablations](docs/OPTIMIZATIONS.zh.md)
and [long-context experiments](docs/LONG_CONTEXT.zh.md) refer to the original
fork and its hardware. The wheel includes the Python package and HTML template.
Historical measurements, tests and the runner remain in the source checkout.
