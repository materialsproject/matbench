"""Isolated correction of Aviary's grouped extrema, with explicit provenance.

The affected upstream implementation uses ``scatter`` (overwrite) in its
``amax``/``amin`` branches. Repeated indices therefore do not compute extrema.
This module uses PyTorch's native reduction and expands indices explicitly,
including a one-dimensional index along a nonzero ``dim``.

Only extrema change. Sum/mean/product calls made by Roost are delegated to the
unmodified upstream function. No optimizer, loss, clipping, candidate, or seed
changes are introduced. This repair neither hides NaNs nor guarantees that an
arbitrary trained model cannot overflow elsewhere. Gradient correctness is
tested on finite floating-point inputs; native NaN/Inf-gradient behavior is not
strengthened here. CUDA reductions may still be nondeterministic.

Use ``with patched_roost_scatter() as provenance:`` for the entire lifetime of
training AND prediction in a new isolated process. Record ``provenance`` in that
process's frozen protocol. Do not use this global-module adapter concurrently
with training intended to use a different implementation in the same process.
Importing this file does not patch any module or modify any source file.
"""
from __future__ import annotations

import hashlib
import importlib
import inspect
import operator
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import torch
from torch import Tensor

FIX_ID = "aviary_grouped_extrema_native_v1"
SUPPORTED_DTYPES = frozenset({
    torch.float16, torch.bfloat16, torch.float32, torch.float64,
    torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8,
})


def _integer(value, label: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be an integer, not bool")
    try:
        return operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{label} must be an integer") from exc


def scatter_extrema(
    src: Tensor,
    index: Tensor,
    dim: int = -1,
    dim_size: int | None = None,
    reduce: str = "amax",
) -> Tensor:
    """Reduce ``src`` by index with max/min; unmatched groups retain a sentinel.

    A vector index must have length ``src.shape[dim]`` and is applied along that
    axis. Other index shapes must broadcast to ``src.shape``. Indices must be
    nonnegative int64 values on the same device. ``dim_size`` defaults to the
    largest supplied index plus one (zero for an empty index).

    Floating-point unmatched groups contain -inf for max, +inf for min. Integer
    outputs use the corresponding dtype bound. ``include_self=False`` excludes
    the initialization from finite-input extrema and their gradients.
    """
    reductions = {"amax": "amax", "max": "amax", "amin": "amin", "min": "amin"}
    if reduce not in reductions:
        raise ValueError("scatter_extrema supports only amax/max/amin/min")
    if not isinstance(src, Tensor) or not isinstance(index, Tensor):
        raise TypeError("src and index must be torch tensors")
    if src.dtype not in SUPPORTED_DTYPES:
        raise TypeError(f"Unsupported source dtype: {src.dtype}")
    if index.dtype != torch.int64:
        raise TypeError("index must have dtype torch.int64")
    if src.device != index.device:
        raise ValueError("src and index must be on the same device")
    if src.ndim == 0:
        raise ValueError("src must have at least one dimension")
    dim = _integer(dim, "dim")
    if dim < -src.ndim or dim >= src.ndim:
        raise IndexError(f"dim {dim} is out of range for rank {src.ndim}")
    dim %= src.ndim
    if index.ndim == 1:
        if index.numel() != src.shape[dim]:
            raise ValueError("Vector index length must equal src.shape[dim]")
        shape = [1] * src.ndim
        shape[dim] = index.numel()
        expanded_index = index.reshape(shape).expand(src.shape)
    else:
        try:
            expanded_index = torch.broadcast_to(index, src.shape)
        except RuntimeError as exc:
            raise ValueError("index does not broadcast to src.shape") from exc

    if index.numel():
        smallest, largest = torch.aminmax(index)
        low, high = int(smallest), int(largest)
        if low < 0:
            raise ValueError("index values must be nonnegative")
        inferred_size = high + 1
    else:
        inferred_size = 0
    if dim_size is None:
        dim_size = inferred_size
    else:
        dim_size = _integer(dim_size, "dim_size")
        if dim_size < 0:
            raise ValueError("dim_size must be nonnegative")
        if dim_size < inferred_size:
            raise ValueError("index value is out of range for dim_size")

    maximum = reductions[reduce] == "amax"
    if src.is_floating_point():
        sentinel = float("-inf") if maximum else float("inf")
    else:
        limits = torch.iinfo(src.dtype)
        sentinel = limits.min if maximum else limits.max
    output_shape = list(src.shape)
    output_shape[dim] = dim_size
    output = torch.full(output_shape, sentinel, dtype=src.dtype, device=src.device)
    # Matching src/index shapes are necessary for PyTorch's scatter backward.
    return output.scatter_reduce(
        dim, expanded_index, src, reduce=reductions[reduce], include_self=False,
    )


def _file_identity(path) -> dict | None:
    if path is None:
        return None
    source = Path(path).resolve()
    return {"path": str(source), "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}


def _provenance(segments_module, original) -> dict:
    return {
        "fix_id": FIX_ID,
        "changed_reductions": ["amax", "max", "amin", "min"],
        "unchanged_reductions": "delegated to the original segments.scatter_reduce",
        "implementation": "torch.Tensor.scatter_reduce(include_self=False)",
        "upstream_inplace_compatibility": "clone extrema input without detach, preserving backward values before upstream gate -= group_max",
        "source": _file_identity(__file__),
        "segments_source": _file_identity(getattr(segments_module, "__file__", None)),
        "original_scatter_source": _file_identity(inspect.getsourcefile(original)),
        "torch_version": torch.__version__,
        "scope": "process-local aviary.segments.scatter_reduce; restored on context exit",
        "requires_new_protocol": True,
    }


@contextmanager
def patched_roost_scatter(segments_module=None) -> Iterator[dict]:
    """Temporarily inject the extrema repair; yield its source identity.

    Keep this scope active for both model fitting and forward prediction.
    ``segments_module`` is injectable for contract testing; production callers
    omit it, selecting the installed ``aviary.segments``. Nested installation is
    rejected so the recorded original source always describes the unpatched
    implementation. The previous callable is restored even after exceptions.
    """
    if segments_module is None:
        segments_module = importlib.import_module("aviary.segments")
    original = segments_module.scatter_reduce
    if not callable(original):
        raise TypeError("segments.scatter_reduce must be callable")
    if getattr(original, "__roost_numerics_fix__", None) is not None:
        raise RuntimeError("A Roost numerical repair is already active in this process")
    provenance = _provenance(segments_module, original)

    def adapter(src, index, dim=-1, dim_size=None, reduce="sum"):
        if reduce in {"amax", "max", "amin", "min"}:
            # Native extrema backward saves its input values. Upstream segments
            # immediately modifies gate in place after this call. Preserve the
            # saved values with a differentiable clone; never detach gradients.
            return scatter_extrema(src.clone(), index, dim=dim, dim_size=dim_size, reduce=reduce)
        return original(src, index, dim=dim, dim_size=dim_size, reduce=reduce)

    adapter.__roost_numerics_fix__ = FIX_ID
    segments_module.scatter_reduce = adapter
    try:
        yield provenance
    finally:
        unexpected_replacement = segments_module.scatter_reduce is not adapter
        segments_module.scatter_reduce = original
        if unexpected_replacement:
            raise RuntimeError("segments.scatter_reduce changed unexpectedly inside the repair scope")
