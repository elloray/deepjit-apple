# DeepJIT Apple

Optional Core AI graph optimizations, ANE specialization recovery, workloads,
request routing and offline reports for Apple silicon. This project uses
the public APIs of a separate, unmodified DeepJIT checkout.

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
`csrc/coreai/build.sh`. The verified slim backend is
[`codex/coreai-upstream` at `a62bae2`](https://github.com/elloray/DeepJIT/tree/a62bae22b56b32875294e9293f4537ab44f9d8de).
Use absolute paths. For a fresh checkout, run the following from this repository.

```sh
git clone -b codex/coreai-upstream https://github.com/elloray/DeepJIT.git ../DeepJIT-coreai
export DEEPJIT_ROOT="$(cd ../DeepJIT-coreai && pwd)"
export D=/path/to/writable/benchmark-area
./run.sh --check-only
```

The [runner](run.sh) builds the extension inside a new run directory, checks
a weighted graph through the C++ runtime, runs portable tests, then exercises
13 workload cases including fresh-process disk reload, plus isolated recovery
checks. It uses `uv` to create
a private environment by default. To reuse an environment with coreai-core
1.0.0, NumPy, pybind11 and pytest, set `DEEPJIT_COREAI_VENV` to its root.
Plain workload checks require both a cold load and an unaided reload.
To allow one targeted repair before inference, run
`./run.sh --check-only --invalidate-ane-cache`. The runner compiles
[this package's Swift helper](deepjit_apple/ane_cache.swift) in the run
directory. Both modes use the same standard DeepJIT build command.
The [recovery guide](docs/README.md#ane-specialization-recovery) includes
Python usage and a subprocess alternative without Swift. Run one suite at a time.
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
| [runtime](deepjit_apple/runtime.py) | Explicit ANE recovery around DeepJIT compile and load |
| [recovery](deepjit_apple/recovery.py) | Verified, serialized recheck and one targeted repair |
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
fork and its hardware. The wheel includes the Python package, Swift source and HTML template.
Historical measurements, tests and the runner remain in the source checkout.
