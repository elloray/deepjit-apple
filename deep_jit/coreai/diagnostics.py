"""Opt-in observations. Keep callbacks and extra function loads out of timed requests."""
from collections import Counter
from pathlib import Path


async def inspect_entry(kernel, inputs, entry="main"):
    """Profile one stateless invocation, with no inference about undocumented event fields."""
    from coreai import authoring as ai, runtime as rt
    from .layout import Layout
    import numpy as np
    fn = kernel._executable.function(entry)
    if fn.desc.state_names:
        raise ValueError("use a stateless entry for standalone profiling")
    asset = ai.AIModelAsset.load(Path(kernel.path) / "model.aimodel")
    summary = asset.summary(include_statistics=True)
    data = dict(preference=kernel.device, actual_placement=None,
                operations=summary.operation_distribution if summary else None,
                storage=summary.storage_types if summary else None,
                compute=summary.compute_types if summary else None)
    events = Counter()
    samples = []
    payloads = {}

    def record(event):
        events[str(event.event_id)] += 1
        if event.event_id not in payloads and len(payloads) < 32:
            # One bounded sample per event, only in explicitly requested diagnostics.
            encoded = event.encoded_data
            if encoded:
                payloads[str(event.event_id)] = encoded[:1024].decode(errors="replace")
        if len(samples) < 32:
            samples.append(dict(event=str(event.event_id), phase=event.phase, time=event.timestamp,
                                metadata=dict(event.metadata)))

    def begin(event):
        record(event)
        return event.timestamp

    profiler = rt.Profiler(on_log_event=record, on_log_event_begin=begin,
                           on_log_event_end=lambda event, _: record(event))
    traced = kernel._executable.model.load_function(entry, profiler=profiler)
    bound = {k: rt.NDArray(np.ascontiguousarray(v)) if isinstance(v, np.ndarray) else v
             for k, v in inputs.items()}
    result = await traced(bound)
    data.update(events=dict(events), samples=samples, payloads=payloads,
                layouts={k: vars(Layout.inspect(x)) for k, x in bound.items()})
    return result, data
