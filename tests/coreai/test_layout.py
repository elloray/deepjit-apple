from dataclasses import replace

import numpy as np
import pytest

from deep_jit.coreai import Graph
from deep_jit.coreai.layout import Layout


@pytest.mark.parametrize("length", [1, 7, 15, 16, 31, 32, 33, 63, 64, 65, 127, 128, 129])
def test_strides(length):
    x = np.empty((length, 8), np.float16).T
    l = Layout.inspect(x)
    assert l.strides == (1, 8)
    assert l.estimate_bytes() == 8 * ((length+31)//32) * 64
    assert l.estimate_bytes(axis=0) == length * 64
    assert Layout.inspect(x[:, ::-1]).strides == (1, -8)


def test_constraint_identity():
    g = Graph("id", None, {"rev": 1}, {}, {"main": {}}, {})
    assert g.snapshot()[0] != replace(g, constraints={"main": {"x": {}}}).snapshot()[0]


def test_detached_descriptor_export(monkeypatch):
    from types import SimpleNamespace
    import sys
    from deep_jit.coreai.layout import bind

    class Array:
        def __init__(self, value):
            self.value = value

        @classmethod
        def from_descriptor(cls, descriptor):
            return cls(np.zeros(descriptor.shape, descriptor.dtype))

        def numpy(self):
            return self.value.copy().view()  # writable, non-owning, detached

    monkeypatch.setitem(sys.modules, "coreai", SimpleNamespace(runtime=SimpleNamespace(NDArray=Array)))
    x = np.arange(66, dtype=np.float16)[::-2]
    descriptor = SimpleNamespace(shape=(33,), dtype="float16")
    b = bind(x, descriptor, mode="descriptor")
    assert b.method == "bytes-fallback" and b.packed
    np.testing.assert_array_equal(b.value.numpy(), x)
    with pytest.raises(TypeError):
        bind(x.astype(np.float32), descriptor)
    with pytest.raises(ValueError):
        bind(x[:-1], descriptor)
