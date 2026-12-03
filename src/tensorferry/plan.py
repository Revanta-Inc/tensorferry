import math
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from tensorferry.formats import Index, Tensor

__all__ = [
    "CheckpointMismatchError",
    "Concat",
    "Fill",
    "Ignore",
    "Part",
    "Plan",
    "Request",
    "Spec",
    "Stack",
    "Target",
    "build_plan",
]


class CheckpointMismatchError(Exception):
    pass


@dataclass(frozen=True, slots=True)
class Target:
    shape: tuple[int, ...]
    dtype: np.dtype
    placement: Any = None

    @property
    def nbytes(self) -> int:
        return math.prod(self.shape) * self.dtype.itemsize


@dataclass(frozen=True, slots=True)
class Part:
    """Stored tensor `key` lands in `target[at]`; `at=()` is the whole array."""

    key: str
    at: tuple[int | slice, ...] = ()
    tensor: Tensor | None = field(default=None, compare=False)


@dataclass(frozen=True, slots=True, init=False)
class _Keys:
    keys: tuple[str, ...]
    axis: int

    def __init__(self, keys: Sequence[str], axis: int = 0) -> None:
        object.__setattr__(self, "keys", tuple(keys))
        object.__setattr__(self, "axis", axis)


@dataclass(frozen=True, slots=True, init=False)
class Stack(_Keys):
    """Tensors stacked along a new `axis`: ``keys[i]`` lands at index ``i``."""


@dataclass(frozen=True, slots=True, init=False)
class Concat(_Keys):
    """Tensors concatenated, in order, along an existing `axis`."""


# The stored tensors behind one array: a key, a composite, explicit parts, or
# None to leave the array alone.
type Spec = str | Part | Stack | Concat | Sequence[Part] | None
# Checkpoint keys that may go unused: a collection of keys, or a predicate.
type Ignore = Collection[str] | Callable[[str], bool]


@dataclass(frozen=True, slots=True)
class Request:
    index: int
    name: str
    target: Target
    spec: Spec
    required: bool = True


@dataclass(frozen=True, slots=True, eq=False)
class Fill:
    index: int
    name: str
    target: Target
    parts: tuple[Part, ...]

    @property
    def nbytes(self) -> int:
        return self.target.nbytes


@dataclass(frozen=True, eq=False)
class Plan:
    fills: tuple[Fill, ...]
    index: Index

    @property
    def nbytes(self) -> int:
        return sum(f.nbytes for f in self.fills)


def build_plan(
    requests: Sequence[Request],
    index: Index,
    *,
    strict: bool = True,
    scope: str = "",
    ignore: Ignore = (),
) -> Plan:
    """Strict loading requires all requested and stored keys to match before any tensor data moves."""
    fills: list[Fill] = []
    used: set[str] = set()
    missing: list[str] = []
    mismatched: list[str] = []
    for request in requests:
        target, name = request.target, request.name
        if request.spec is None:
            if strict and request.required:
                missing.append(f"{name} (no source)")
            continue
        parts, absent = _expand(request.spec, target, index, name, mismatched)
        if absent:
            if strict:
                missing.extend(absent)
            continue
        resolved = []
        covered = 0
        for part in parts:
            tensor = index[part.key]
            used.add(part.key)
            dest = target.shape if not part.at else _dest_shape(target.shape, part.at)
            if dest is None:
                mismatched.append(f"{name}: index {part.at} is outside {target.shape}")
                continue
            if not _reshapable(tensor.shape, dest):
                at = f"[{', '.join(map(_index_str, part.at))}]" if part.at else ""
                mismatched.append(f"{name}{at}: {part.key} {tensor.shape} != {dest}")
                continue
            covered += math.prod(dest)
            resolved.append(Part(part.key, part.at, tensor))
        # One part for the whole array -- nearly every array -- covers it by construction.
        whole = len(resolved) == 1 and not resolved[0].at
        if (
            not whole
            and len(resolved) == len(parts)
            and (problem := _cover_problem(target.shape, [p.at for p in resolved], covered))
        ):
            mismatched.append(f"{name}: {problem}")
        fills.append(Fill(request.index, name, target, tuple(resolved)))
    ignored = ignore if callable(ignore) else frozenset(ignore).__contains__
    # Only strict plans collect what is missing; so, too, what is unexpected.
    unexpected = sorted(k for k in index if k.startswith(scope) and k not in used and not ignored(k)) if strict else []
    if missing or unexpected or mismatched:
        raise CheckpointMismatchError(_describe(missing, unexpected, mismatched))
    return Plan(tuple(fills), index)


def _expand(spec: Spec, target: Target, index: Index, name: str, mismatched: list[str]) -> tuple[list[Part], list[str]]:
    match spec:
        case str():
            parts = [Part(spec)]
        case Part():
            parts = [spec]
        case Stack(keys=keys, axis=axis):
            axis = _axis(axis, len(target.shape), name, mismatched)
            if axis is None:
                return [], []
            if len(keys) != target.shape[axis]:
                mismatched.append(f"{name}: stacks {len(keys)} tensors on an axis of {target.shape[axis]}")
                return [], []
            parts = [Part(key, (slice(None),) * axis + (i,)) for i, key in enumerate(keys)]
        case Concat(keys=keys, axis=axis):
            absent = [k for k in keys if k not in index]
            axis = _axis(axis, len(target.shape), name, mismatched)
            if absent or axis is None:
                return [], absent
            parts, offset = [], 0
            for key in keys:
                shape = index[key].shape
                if len(shape) != len(target.shape):
                    mismatched.append(f"{name}: concatenates {key} {shape} into {target.shape}")
                    return [], []
                size = shape[axis]
                parts.append(Part(key, (slice(None),) * axis + (slice(offset, offset + size),)))
                offset += size
        case Sequence() if all(isinstance(p, Part) for p in spec):
            parts = list(spec)
        case _:
            raise TypeError(f"{name}: unsupported spec {spec!r}")
    return parts, [p.key for p in parts if p.key not in index]


def _axis(axis: int, ndim: int, name: str, mismatched: list[str]) -> int | None:
    if not -ndim <= axis < ndim:
        mismatched.append(f"{name}: axis {axis} is out of range for rank {ndim}")
        return None
    return axis % ndim


def _dest_shape(shape: tuple[int, ...], at: tuple[int | slice, ...]) -> tuple[int, ...] | None:
    """The shape of ``np.empty(shape)[at]``, computed without allocating."""
    try:
        return np.broadcast_to(np.empty((), np.uint8), shape)[(*at, Ellipsis)].shape
    except IndexError:
        return None


_MASK_LIMIT = 1 << 24  # elements; strided parts are checked with a mask up to this size


def _cover_problem(shape: tuple[int, ...], ats: list[tuple[int | slice, ...]], covered: int) -> str | None:
    """Why `ats` do not write every element of an array of `shape` exactly once, if they don't."""
    total = math.prod(shape)
    boxes = [_box(shape, at) for at in ats]
    if all(box is not None for box in boxes):
        # Empty parts write nothing; the rest are swept in order of their first axis.
        live = [box for box in boxes if box is not None and all(lo < hi for lo, hi in box)]
        live.sort(key=lambda box: box[0][0] if box else 0)
        for i, a in enumerate(live):
            for b in live[i + 1 :]:
                if a and b[0][0] >= a[0][1]:
                    break  # sorted: no later box reaches back into `a` on axis 0
                if all(lo1 < hi2 and lo2 < hi1 for (lo1, hi1), (lo2, hi2) in zip(a, b, strict=True)):
                    return "parts overlap"
    elif total <= _MASK_LIMIT:
        occupied = np.zeros(shape, np.bool_)
        for at in ats:
            region = occupied[(*at, Ellipsis)]  # basic indexing: a view, no repeats
            if region.any():
                return "parts overlap"
            region[...] = True
    else:
        return f"strided parts of a {total}-element array cannot be checked for overlap"
    if covered != total:
        return f"parts cover {covered} of {total} elements"
    return None


def _box(shape: tuple[int, ...], at: tuple[int | slice, ...]) -> tuple[tuple[int, int], ...] | None:
    at = (*at, *(slice(None),) * (len(shape) - len(at)))
    box = []
    for entry, size in zip(at, shape, strict=True):
        if isinstance(entry, slice):
            start, stop, step = entry.indices(size)
            if step != 1:
                return None
            box.append((start, max(start, stop)))
        else:
            index = int(entry) + (size if int(entry) < 0 else 0)
            box.append((index, index + 1))
    return tuple(box)


def _reshapable(source: tuple[int, ...], target: tuple[int, ...]) -> bool:
    """Whether shapes agree up to singleton axes."""

    def squeezed(shape: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(d for d in shape if d != 1)

    return squeezed(tuple(source)) == squeezed(tuple(target))


def _index_str(entry: int | slice) -> str:
    if isinstance(entry, slice):
        start = "" if entry.start is None else entry.start
        stop = "" if entry.stop is None else entry.stop
        return f"{start}:{stop}"
    return str(entry)


def _describe(missing: list[str], unexpected: list[str], mismatched: list[str]) -> str:
    def section(title: str, names: list[str], limit: int = 20) -> str:
        if not names:
            return ""
        shown = "\n  ".join(names[:limit])
        more = f"\n  ... and {len(names) - limit} more" if len(names) > limit else ""
        return f"\n{title} ({len(names)}):\n  {shown}{more}"

    body = (
        section("missing from checkpoint", missing)
        + section("unexpected in checkpoint", unexpected)
        + section("shape mismatch", mismatched)
    )
    return f"checkpoint does not match the model:{body}"
