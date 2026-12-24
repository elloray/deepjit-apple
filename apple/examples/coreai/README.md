# Apple Core AI graph backend

The optional [extension](../../csrc/coreai.cpp) hosts `deep_jit::Runtime<deep_jit::CoreAI>` in CPython. It accepts builders for general tensor graphs. The Transformer is a workload under this directory. The regular CUDA and Ascend builds do not import the SDK or include this header.

## Reproduce from the repository root

For an isolated end-to-end run, put uv and optionally macmon on PATH, then run
`D=/absolute/path/to/build-area apple/examples/coreai/run.sh`. It creates a new run directory and prints the final report path. Append `--encoder 256 --decoder 32` to limit the benchmark to two lengths. Set `DEEPJIT_COREAI_VENV` to an existing compatible virtual environment for read-only reuse. `--check-only` runs the smoke and integration tests without the benchmark. See [the optimization experiments](OPTIMIZATIONS.zh.md) for the opt-in matrix.

Use an Apple silicon Mac with macOS 27 or later, an SDK with C++20 and Python 3.12. The commands below assume a POSIX shell and a writable volume. Substitute an absolute directory on a volume with several GB free. Run them in a dedicated shell so other projects retain their environment.

```sh
export D="$PWD/build/apple"
mkdir -p "$D/build" "$D/tmp" "$D/home/Library/Caches"
export UV_CACHE_DIR="$D/uv-cache" TMPDIR="$D/tmp" CLANG_MODULE_CACHE_PATH="$D/modules"
uv venv --python 3.12 "$D/venv"
. "$D/venv/bin/activate"
uv pip install coreai-core==1.0.0 numpy==2.5.5 pybind11==3.1.0 pytest==9.2.0
apple/examples/coreai/build.sh "$D/build"
export PYTHONPATH="$PWD:$D/build" COREAI_JIT_CACHE_DIR="$D/cache"
export USE_OS_COREAI=1
# Optional isolation of Apple's own specialization cache for these processes.
export HOME="$D/home" CFFIXED_USER_HOME="$D/home"
python apple/examples/coreai/smoke.py save "$D/hello.aimodel"
python apple/examples/coreai/smoke.py run "$D/hello.aimodel"
python apple/examples/coreai/basic.py
DEEPJIT_COREAI_TEST_DEVICE=1 python -m pytest -q apple/tests/coreai tests/test_executor.py
```

Each device workload test has a private SDK home and DeepJIT cache. It builds the graph in one process and requires a disk hit in another process using the same directories. Both calls must pass the numerical checks without recovery. This isolates unrelated variants. Use the benchmark without `--fresh-workers` to investigate shared SDK cache behavior across variants.

The two smoke commands check the standalone SDK. `basic.py` goes through the extension. The build script uses the selected Python's pybind11, clang++ and the macOS 27 SDK's Swift compiler. Rebuild the extension after updating, as it now includes a small Swift cache bridge. No Torch, model download, CUDA toolkit, CANN, Metal toolchain or AOT build is required. Set `USE_OS_COREAI=1` before importing Core AI and leave `USE_LOCAL_COREAI` unset. The packaged runtime does not support device preferences in the tested release. Python version, system framework and SDK can all change the result.

For the long-context controls, see [M4 load investigation and 2048/4096 measurements](LONG_CONTEXT.zh.md).
The benchmark and route CLIs accept `--long-context` for the paired matrix and `--fresh-workers` for a disposable SDK home per process. Use a separate output directory per mode.

## API and ownership

```python
import asyncio
import numpy as np
from deep_jit.coreai import Runtime
from examples.coreai.basic import graph

async def run():
    jit = Runtime(device="gpu", extra_signature="app-v1")
    g = graph(n=4, bias=2)
    directory, origin = await jit.compile_without_load(g)
    explicit = await jit.load(directory)
    kernel, source = await jit.compile(g)
    for k in (explicit, kernel):
        out = await jit.launch(k, {"x": np.arange(4, dtype=np.float32)}, entry="main")
        print(source, out["y"].numpy())

asyncio.run(run())
```

* Construct a `Graph(id, builder, dependencies, inputs, entries, weights)`. Supply a stable graph ID, a version or content digest for **every** builder dependency, named input specs including layout, dtype and allowed shapes, and an entry-to-state-schema mapping. An empty state mapping denotes a stateless function. Include output or other semantic constraints in the spec or dependency signature. Builders must be deterministic functions of the supplied values. A changed Python closure requires a changed dependency signature.
* `builder(spec, weights, flags)` receives the decoded descriptor, read-only C-contiguous snapshots and effective JSON graph options. It must return an `ai.Module` or `ai.AIProgram`. Write actual `Annotated` types for the decorator. Cache hits need no builder code. A full input snapshot and SHA-256 per weight protect against same-shape changes. Compile once per setup, outside the inference loop.
* `compile` returns a loaded Kernel and `build`, `disk` or `memory`. `compile_without_load` returns the committed directory and its source. `load` opens a committed directory explicitly and resolves each named function. A dry-run compile returns `(None, "queued")` and uses DeepJIT's normal precompiler semantics. Release the runtime before interpreter shutdown to drain jobs. A failed dry-run queue exits with failure as in the other backends.
* `launch` returns an awaitable. NumPy inputs are bound as SDK NDArrays, existing NDArrays pass through, and `state=` takes a request-owned dictionary of NDArrays. The coroutine holds the model, function and bindings through completion. Keep input backing storage alive and unchanged through the await. Outputs are SDK objects. Await all pending work before releasing session state, then kernels and the runtime. Never issue concurrent writes to the same state or use it with a different specialization. The sample decoder serializes entry calls and invalidates a failed write. Use one session per request.
* Python dispatches compilation and load to worker threads. A per-runtime mutex protects the single-producer precompiler and unsynchronized C++ memory cache. DeepJIT releases the GIL for disk operations. The backend reacquires it for SDK work and Python reference destruction. Load uses a worker event loop, inference uses the caller's loop. The interpreter stays in-process. SDK errors propagate through pybind11 or the awaited call. Experimental candidates run in separate processes because a native abort cannot be caught by Python.
* The prefix defaults to `COREAI`. `COREAI_JIT_CACHE_DIR`, `_JIT_DEBUG`, `_JIT_DRY_RUN`, `_JIT_COMPILE_THREADS`, `_JIT_DEVICE`, `_JIT_ENTRY` and `_JIT_GRAPH_OPTIONS` follow the normal Env lookup with `DJ_` fallback. Per-call `options=` replaces the graph-options JSON object. `extra_meta` records JSON diagnostics without changing the key. Use `extra_signature` for application dependencies. Device is fixed per Runtime. `auto` without a Router means the SDK default.

### Optional graph and request APIs

* `Runtime(device="ane", recovery_dir=scratch)` opts into one bounded recovery for a specific SDK error while opening a function. Supply a private, existing writable directory. The loader may start a Python subprocess with its own temporary home, verify and open the same asset, then retry in the parent. The child never runs inference. This can take seconds and is disabled by default. Inspect `jit.load_recovery(kernel)` for the original load record. Reuse kernels where possible.

* `frozen = g.freeze()` snapshots the weight bytes and metadata once. Keep the immutable object to reuse the digest on subsequent compile calls. Changes to the original graph require a new freeze. Include implementation revisions in `dependencies` and keep closures immutable. A frozen snapshot owns a copy of the tensors.
* For an input declared with a dynamic last dimension, `g.static_shapes = {"main": {"a": {"x": (1, 64)}, "b": {"x": (1, 65)}}}` replaces the dynamic function with `main_a` and `main_b`. Use the names of the resulting functions for constraints. Graph options, shape families and hardware constraints participate in the disk key. `jit.entry_errors(kernel)` describes isolated load failures after a model opens. Use `jit.require(kernel, "main_a")` before allocating state. An SDK failure to open the entire model still fails that candidate.
* `jit.bind(kernel, inputs, entry="main", mode="descriptor")` returns a mapping of Binding objects. Pass their `.value` fields to `launch`. The `.packed` flag reports host normalization, and `.method` reports the selected constructor or fallback. Neither measures internal SDK copies. Also supported are `bytes`, `io_surface` and `metal`. Keep resident inputs unchanged. Rebind on input changes. See [layout.py](../../deep_jit/coreai/layout.py) and [the exact probes](probes.py).
* [AttentionPlan](../../deep_jit/coreai/attention.py) receives projected Q, K, V in channel-first layout and an optional global additive mask shaped `[batch, keys, queries]`. It partitions queries only. Each row of the conceptual query-major attention matrix must have at least one visible key. The default expansion limit is 128 products of query chunks and head groups.
* [RequestScope](../../deep_jit/coreai/reuse.py) memoizes only explicitly declared deterministic functions. Use one scope per request, bind each dependency, supply an immutable model/entry revision and use read-only values. Rebind after changing a source, even in-place. Avoid RNG, mutable state, hidden dependencies or recursive scope calls inside the producer. [Cross-attention](cross.py) reuses the SDK projection outputs directly. See [diagnostics.py](../../deep_jit/coreai/diagnostics.py) for separate, opt-in stateless tracing.

### Backend contract

CUDA and Ascend merge defaults, hash effective options and source, reuse a kernel in `MemCache`, or build inside a `DiskCacheEntry`, commit and load. Launch forwards effective options to the Kernel. The [CoreAI header](../../../include/deep_jit/backend/coreai/backend.hpp) follows that same path. The source is single-line canonical JSON. The existing parser hashes all bytes before scanning includes. The compiler hash includes the runtime binding, coreai-core, NumPy, OS build, architecture, bridge revision and SDK version.

The immutable graph directory contains a serialized `model.aimodel`, metadata, integrity digests and DeepJIT's commit marker. Authoring produces bytecode and load requests device specialization. Apple's own on-disk specialization cache is separate. A cold DeepJIT entry does not imply a cold OS cache. The existing directory rename arbitrates concurrent publication. An advisory lock on the marker serializes SDK load for the same entry because concurrent first opens raced on macOS 27.0.1. Inference is outside the lock. A corrupt asset or manifest fails verification. Use a fresh cache root to rebuild without deleting shared data. Keep roots trusted. Checksums diagnose corruption, they do not authenticate a writable cache. No Python or pickle is read from the cache.

Recovery is off by default. Choose at most one method per Runtime. To allow targeted eviction instead of subprocess priming, pass `Runtime(device="ane", invalidate_ane_cache=True)`. Use `--invalidate-ane-cache` consistently in the benchmark and route CLIs for this mode. The choice participates in the calibration key. A static shape family retains working entries and reports failed ones separately.

With targeted eviction enabled, if the OS opens a verified asset but fails to resolve an ANE function with `Foundation._GenericObjCError`, DeepJIT holds the entry lock, invalidates just that source's preferred-ANE specialization through [AIModelCache](../../csrc/coreai_cache.swift), and opens the same graph with the same options once more. A successful repair emits a diagnostic and sets `kernel.recovered`. This is independent of the graph cache origin. The immutable DeepJIT entry and other device specializations stay intact. Other errors propagate. Launches are never retried, as a call may have mutated state.

For an embedding example see [apple/csrc/coreai.cpp](../../csrc/coreai.cpp). The Core AI backend requires a live Python host, the package on the import path and GIL support.

On macOS, compile every C++ translation unit in the extension with `-Iapple/include -Iinclude` in that order. [build.sh](build.sh) already does this. The [Darwin exception header](../../include/deep_jit/utils/exception.hpp) uses `backtrace` and `dladdr` for Mach-O images. Assertion and panic messages include the throw site. Stack frames show image offsets and available symbols, with `??:0` for unavailable source lines. The shared [upstream header](../../../include/deep_jit/utils/exception.hpp) and the CUDA and Ascend build paths retain their Linux DWFL support.

## Calibration and independent evaluation

For energy measurements put [macmon 0.12.3](https://github.com/vladkens/macmon/releases/tag/v0.12.3) on PATH. The power monitor is optional. Do not mix outputs from different machines or runs in one results directory.

```sh
R="$D/build/results"
python -m examples.coreai.lifecycle "$R"
python -m examples.coreai.layouts "$R" 32
python -m examples.coreai.benchmark calibrate --out "$R"
python -m examples.coreai.benchmark evaluate --out "$R"
python -m examples.coreai.report "$R"
python -m examples.coreai.route encoder 256 --goal energy --out "$R"
python -m examples.coreai.route decoder 32 --steps 16 --device auto --out "$R"
```

For a single command, `python -m examples.coreai.benchmark all --out "$R"` calibrates and evaluates each length. Add `--encoder 256 --decoder 32` for a smaller matrix. An empty length list skips that workload. Mode `validate` runs only the numerical checks. The default matrix covers encoder 256, 512, 1024, 2048 and 4096 and decoder 32, 64, 128, 256, 1024 and 2048. Each length takes the shared exclusive lock at `/tmp/ane-optimization-benchmark.lock`. Allow time for other jobs in the queue. Rerun a single interrupted group with the same length filters. The controller checks free space, records failures and imposes a 150 s worker timeout, adjustable with `--timeout`.

[Router](../../deep_jit/coreai/routing.py) is SDK-independent until compilation. Supply an ordered list of `gpu/name`, `ane/name`, `default/name` and/or `cpu/name` IDs with a safe baseline first. Use a context containing the toolchain, hardware, power source, candidate revision, model digest, length, phase and step count as in [benchmark.py](benchmark.py). The plan filename hashes this context and the candidate list. Keep the Router to reuse per-device Runtimes. `Router.compile(factory, goal=..., device=...)` returns a Choice, Runtime, Kernel and cache source. A factory maps a variant to a Graph and its options. Resolve once before creating state. Pass `required=` with the function names or a Choice-to-names callable and optionally `eligible=` with the independently verified candidate IDs. The router can try a qualified alternative before a request begins. A forced device never selects a different preference. The OS may still fall back internally.

Plans rank per-round means by latency, chip energy or their product, then take the median. A gain under 3% or overlapping ranges against the stable baseline retains that baseline. For decoder plans the model estimates prefill plus expected steps times isolated decode, then uses separately timed complete requests for the decision. The default calibration and evaluation seeds are 71 and 907. Override them with `--calibration-seed` and `--evaluation-seed`. Evaluation checks the actual calibration file for the same shape and rejects overlapping session seeds. It reloads plans and replays the selected and forced candidates. Identical choices share one measurement per phase. Plans contain the predictions and measured scores. No plan means an explicitly uncalibrated baseline. Missing power can trigger an explicit latency fallback. The default sample calibrates 1 and 16 steps. The separate `--ablate` mode calibrates 16 steps and replays all candidates that passed calibration. It includes a host copy for each cached decode result to match full recomputation. Other counts in 1–16 can execute with the baseline until a matching plan is supplied. There is no state migration.

### Measurements and limitations

Version 3 preserves candidate order for gains below 3% among optimized variants. Complete decoder requests use matched energy rounds for the energy objective. Both rules keep the initial baseline guard. For the decision rule and a focused rerun see [specialization recovery and energy routing](DESIGN.md#specialization-recovery-and-energy-routing). The report replays version 1 and both historical version 2 policies by suite. Runtime selection ignores these archived plans. Recalibrate before using the new policy. The graph cache format is unchanged.

Each worker checks FP16 outputs against a token-major NumPy FP32 oracle with the quantized weights, using relative L2 below 0.005. For causal inference, one triangular reference over prompt and all distinct future vectors gives every prefix result. The driver validates two interleaved sessions, reset, prompt replacement, bad requests and every generated token. It warms for at least 450 ms and 12 calls, times at least two seconds per window and rotates order over three rounds. Each call waits for completion. The full baseline recomputes a causal, padded length L+16, including future masked slots, and extracts the current output. Decode-only windows rewind logical length and mask all stale slots before reuse. Complete requests include fresh state, input binding, prefill and each decode.

The report audits each raw `macmon pipe -i 100` JSONL against wall-clock timestamps, discards 300 ms at the start and 100 ms at the end and requires ten valid samples. Chip watts times mean ms gives mJ per call. Medians of energy and EDP use paired values from the same round. System power includes background processes. No idle subtraction, dispatch counts, ANE utilization percentages or physical byte estimates are inferred. Machine load averages and power supply are recorded. Measurements describe one layer.

Open `index.html` offline. `summary.csv` and `summary.json` contain medians, ranges, rates and minimum sample counts. The per-group JSON contains windows, errors, route choices, environment and failures. Raw JSONL, `plans/`, `failures.json`, `environment.json`, `layouts.json` and `lifecycle.json` support independent review. With Playwright installed and a Chromium binary available, run `CHROMIUM=/path/to/chromium python apple/tests/coreai/check_report.py "$R/index.html"` to test the controls offline. See [design evidence](DESIGN.md) and [local results](RESULTS.zh.md).
