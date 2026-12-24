"""Explicit layout choices for Core AI graph authors. No SDK import on inspection."""
from dataclasses import dataclass
import math
from typing import NamedTuple


@dataclass(frozen=True)
class Layout:
    shape: tuple
    dtype: str
    strides: tuple  # elements, just like Core AI
    element_bytes: int

    @classmethod
    def inspect(cls, x):
        import numpy as np
        if isinstance(x, np.ndarray):
            size = x.itemsize
            if any(s % size for s in x.strides):
                raise ValueError("stride is not an integral number of elements")
            return cls(x.shape, str(x.dtype), tuple(s // size for s in x.strides), size)
        # Only use this for ordinary, byte-addressable scalar types.
        dtype = np.dtype(x.dtype)
        if str(dtype) in {"int2", "uint2", "int4", "uint4", "float4_e2m1fn"}:
            raise ValueError("sub-byte packing needs a separate cost model")
        return cls(tuple(x.shape), str(dtype), tuple(x.strides), dtype.itemsize)

    def estimate_bytes(self, alignment=64, axis=-1):
        """Heuristic cost of a candidate with axis contiguous. Never a physical counter."""
        if alignment <= 0 or not self.shape or min(self.shape) <= 0:
            raise ValueError("cost requires a concrete, nonempty tensor")
        n = self.shape[axis]
        return math.prod(self.shape) // n * math.ceil(n * self.element_bytes / alignment) * alignment


class Binding(NamedTuple):
    value: object
    method: str
    packed: bool


def bind(value, descriptor=None, *, mode="bytes"):
    """Keep SDK arrays resident. Normalize NumPy views before handing them to the SDK."""
    import numpy as np
    from coreai import runtime as rt
    if mode not in ("bytes", "io_surface", "metal", "descriptor"):
        raise ValueError(f"unknown binding {mode}")
    if not isinstance(value, (rt.NDArray, np.ndarray)):
        raise TypeError("expected NDArray or NumPy input")
    if descriptor is not None:
        expected = descriptor.shape
        if len(expected) != len(value.shape) or any(
                n not in (None, -1) and n != m for n, m in zip(expected, value.shape)):
            raise ValueError(f"shape {value.shape} does not match {expected}")
        if str(value.dtype) != descriptor.dtype:
            raise TypeError(f"dtype {value.dtype} does not match {descriptor.dtype}")
    if isinstance(value, rt.NDArray):
        return Binding(value, "resident", False)
    packed = not value.flags.c_contiguous or not value.flags.aligned
    host = np.require(value, requirements=["C", "A"]) if packed else value
    if mode == "descriptor":
        if descriptor is None or any(n in (None, -1) for n in descriptor.shape):
            raise ValueError("descriptor binding needs a concrete input")
        target = rt.NDArray.from_descriptor(descriptor)
        view = target.numpy()
        # A writable DLPack export need not alias the SDK's storage. A second
        # export on macOS 27 can show all zeros even after a successful copy.
        if (view.flags.writeable and not view.flags.owndata and
                np.shares_memory(view, target.numpy())):
            np.copyto(view, host, casting="no")
            if np.array_equal(target.numpy(), host):
                return Binding(target, mode, packed)
        return Binding(rt.NDArray(host), "bytes-fallback", packed)
    return Binding(rt.NDArray(host, backing=rt.StorageKind(mode)), mode, packed)


def constrain(program, entry, tensors):
    """Apply named I/O constraints, whose canonical values belong in the graph key."""
    from coreai import authoring as ai
    constraints = {}
    for name, cfg in tensors.items():
        alignment, interleave = tuple(cfg["alignments"]), tuple(cfg["interleave"])
        if len(alignment) != len(interleave)+1:
            raise ValueError("Core AI requires rank+1 alignment factors and rank interleave factors")
        if not alignment or any(type(i) is not int or i <= 0 for i in alignment + interleave):
            raise ValueError("expected positive hardware layout factors")
        constraints[name] = ai.HardwareConstraints(ai.AllocationType(cfg["allocation"]),
                                                   alignment, interleave)
    program.set_hardware_constraints(entry, constraints)


def windows_nhwc(x, shape, window, *, reverse=False):
    """B,H,W,C <-> (B*Nh*Nw),h,w,C with at most rank five, without implicit padding."""
    import numpy as np
    from coreai import authoring as ai
    b, height, width, c = shape
    h, w = window
    if min(b, height, width, c, h, w) <= 0 or height % h or width % w:
        raise ValueError("window must tile the valid region exactly")
    rows, cols = b * (height // h), width // w
    order = np.uint32([0, 2, 1, 3, 4])
    if reverse:
        y = ai.transpose(ai.reshape(x, [rows, cols, h, w, c]), order)
        return ai.reshape(y, [b, height, width, c])
    y = ai.transpose(ai.reshape(x, [rows, h, cols, w, c]), order)
    return ai.reshape(y, [rows * cols, h, w, c])
