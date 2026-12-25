# Python graph authoring and Core AI bindings

Use `from deepjit_apple.coreai import Graph, Runtime`. This replaces the
earlier `deep_jit.coreai` import. Remove the old extension from `PYTHONPATH`
and rebuild in a fresh directory. DeepJIT supplies C++ headers and a native
Swift library. This package supplies the author, binding sources and SDK
adapter. Only the build needs the DeepJIT checkout. No import of DeepJIT's
Python package, PyTorch or another accelerator SDK is required.

## Installation

See the [quick start](../../README.md#run-on-a-mac) for the corresponding
DeepJIT revision. From this checkout with an active Python 3.12 environment
on Apple silicon and `DEEPJIT_ROOT` exported, run these commands.

```sh
uv pip install '.[device,test]'
export USE_OS_COREAI=1
unset USE_LOCAL_COREAI
python -m deepjit_apple.coreai.build "$PWD/build/coreai"
export PYTHONPATH="$PWD/build/coreai"
export COREAI_JIT_CACHE_DIR="$PWD/build/cache"
python -m deepjit_apple.benchmarks.basic
```

The same build command works from an installed wheel with the device extra.
Keep the extension and the native library together. Choose the system
runtime before importing `coreai`. Use the [reproduction guide](../../docs/README.md)
for pinned versions and an isolated build and cache.

## Author, load and run

The [small graph](../benchmarks/basic.py) adds a constant bias. The first
line it prints gives an export directory and the cache source. Pass that
directory to the DeepJIT `standalone` client to run it without an interpreter.
Keep all files, including `.committed`, when moving a verified export.
The [client tests](../../tests/test_coreai_proj/test_clients.py) also cover a
stateful model and check the dynamic libraries loaded by the process.

```python
import asyncio
import numpy as np
from deepjit_apple.coreai import Runtime
from deepjit_apple.benchmarks.basic import graph

async def run():
    runtime = Runtime(device="gpu", extra_signature="app-v1")
    g = graph().freeze()
    path, source = await runtime.compile_without_load(g)
    explicit = await runtime.load(path)
    kernel, source = await runtime.compile(g)
    x = np.arange(4, dtype=np.float32)
    for model in (explicit, kernel):
        result = await runtime.launch(model, {"x": x}, entry="main")
        np.testing.assert_array_equal(result["y"].numpy(), x + 1)
    runtime.close()

asyncio.run(run())
```

The Python builder receives a private specification, immutable weight views
and effective graph options. It returns an authoring Module or AIProgram.
The default `kernel.executor` is `native`. The async facade runs blocking calls
on worker threads, releasing the GIL for model loading and inference. NumPy
inputs are packed as needed. Use `runtime.tensor(array)` for native session
state and `runtime.bind(kernel, inputs)` for reusable inputs. `.numpy()`
materializes a copy. Descriptor requests report `bytes-fallback` when a packed
native copy is used.

For applications that own Python SDK NDArrays, use `COREAI_JIT_EXECUTOR=python`
before runtime construction. This explicit adapter retains SDK state, Metal
and IOSurface bindings and Python SDK error handling. It needs the Python
runtime on every call. The native executor never switches adapters on error.
Use `USE_OS_COREAI=1` for explicit device preferences with coreai-core 1.0.0.
For the optional ANE repair policy, use [the recovery wrapper](../../docs/README.md#ane-specialization-recovery).
The base runtime propagates load errors directly.

## Graph identity and cache semantics

* Provide a stable graph ID, dependency versions, inputs, named entry schemas
  and all weights. Update the dependencies when a builder or captured
  constant changes. `freeze()` snapshots the actual bytes of each weight.
  Keys include weight order, names, storage and scalar types, shapes,
  content digests, graph options, constraints, toolchain and application
  signature. Use plain NumPy or ml_dtypes scalars without dtype metadata.
  `extra_meta` is diagnostic and a hit preserves the original metadata.
* Declare a subset of program inputs in `Graph.inputs`. Each declaration
  must match at least one usable entry by name, shape and dtype. Use native
  byte order. A dimension of `None` or `-1` is a wildcard. Prefill and decode
  may have different shapes for the same name. Additional controls are
  allowed. The actual function descriptors govern each launch. This
  binding canonicalizes scalar names before computing the graph key.
  Rebuild old exports that used NumPy aliases such as `f4` in descriptors.
  Native manifests use Core AI names such as `float32`.
* `Graph.static_shapes` maps entries to named concrete input shapes.
  For example `{"main": {"small": {"x": [1, 32]}}}` produces `main_small`.
  Use the generated entry names in `Graph.constraints`. Misspelled tensor
  names fail before publication. Check `runtime.entry_errors(kernel)` and
  `runtime.require(kernel, *entries)` before allocating state. Each state
  maps its name to `[dtype, *shape]`. The
  [test fixture](../../tests/test_coreai_proj/accumulator.py) and
  [decoder compatibility code](../benchmarks/state_compat.py) use a private
  coreai-core 1.0.0 authoring attribute for mutation.
* Use a trusted local cache. `compile` returns the loaded kernel and
  `build`, `disk` or `memory`. `compile_without_load` returns a verified
  directory and its source without specializing. Both can try the next
  root on verification failure unless `DJ_DISABLE_CACHE_FALLBACK=1`.
  Neither overwrites a damaged entry. Explicit `load(path)` checks that
  directory against the producer toolchain. `verify_asset(path)` does the
  same without opening functions. Use `runtime.verify_asset(path)` to
  pin the owning instance's toolchain, or pass `prefix=` to the module-level
  verifier. The system and bundled runtimes have distinct identities.
  Checksums detect corruption. Only use
  assets from trusted producers. The cache holds no Python code.
* The graph is shared across device preferences. Keep one runtime and
  memory cache per preference. `auto` and `default` delegate to the system,
  `cpu` requests CPU only, `gpu` and `ane` are preferences. A preference
  cannot establish per-operator placement. Apple's specialization cache
  remains under system control. Opening a published asset takes an exclusive
  marker lock, released before inference. `DJ_FS_TIMEOUT_MS` limits the
  lock wait (10000 ms by default, 0 waits indefinitely). It cannot interrupt
  a running SDK operation or bound local hashing and serialization time.
* Runtime defaults use the configured prefix (`COREAI` by default), then
  `DJ_` fallback. `JIT_DEVICE`, `JIT_ENTRY`, `JIT_GRAPH_OPTIONS` and
  `JIT_EXECUTOR` are read at construction. Graph flags are JSON objects.
  Python canonicalizes environment defaults and per-call replacements.
  C++ callers supply canonical JSON directly. The entry defaults to `main`.
* Await outstanding calls before closing the runtime. Compile requests
  serialize per Python instance. `close()` drains builders and releases the
  runtime's references. Builders must not re-enter or close the runtime
  that submitted them. `COREAI_JIT_DRY_RUN=1` queues compile requests and
  skips launch. `compile_without_load` still waits for publication. A queued
  failure is fatal during precompiler teardown. Use a dedicated process.
  The optional [CPython binding](csrc/python.hpp) supports one
  main interpreter with GIL support. Release its owners before shutdown.

Without an Apple SDK or extension, run `python -m pytest -q tests/test_coreai_proj`
for portable graph checks. With `DEEPJIT_ROOT` set and the host build dependencies,
`python -m pytest -q tests/test_runtime.py` checks the optional backend hooks
without Python headers, pybind11 or device SDKs.
