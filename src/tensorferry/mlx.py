import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import ml_dtypes
import mlx.core as mx
import mlx.nn as nn
import numpy as np

from tensorferry.api import Pending, Source, _start_arrays, _start_load
from tensorferry.backend import Backend
from tensorferry.cache import CacheLike
from tensorferry.formats import Index
from tensorferry.loader import Loader
from tensorferry.plan import Ignore, Plan, Request, Spec, Target, build_plan
from tensorferry.store import StoreLike

__all__ = [
    "KeysFn",
    "MlxBackend",
    "load",
    "load_arrays",
    "mlx_dtype",
    "numpy_dtype",
]

# Maps a parameter's dotted name and current array to the stored tensors behind it.
type KeysFn = Callable[[str, mx.array], Spec]
type Model = nn.Module | Mapping[str, Any] | list[Any] | tuple[Any, ...]

_MLX_TO_NUMPY: dict[mx.Dtype, np.dtype] = {
    mx.bool_: np.dtype(np.bool_),
    mx.int8: np.dtype(np.int8),
    mx.int16: np.dtype(np.int16),
    mx.int32: np.dtype(np.int32),
    mx.int64: np.dtype(np.int64),
    mx.uint8: np.dtype(np.uint8),
    mx.uint16: np.dtype(np.uint16),
    mx.uint32: np.dtype(np.uint32),
    mx.uint64: np.dtype(np.uint64),
    mx.float16: np.dtype(np.float16),
    mx.float32: np.dtype(np.float32),
    mx.bfloat16: np.dtype(ml_dtypes.bfloat16),
    mx.complex64: np.dtype(np.complex64),
}
if hasattr(mx, "float64"):
    _MLX_TO_NUMPY[mx.float64] = np.dtype(np.float64)

_NUMPY_TO_MLX: dict[np.dtype, mx.Dtype] = {v: k for k, v in _MLX_TO_NUMPY.items()}
_FLOATING_MLX = frozenset(
    d for d in (mx.float16, mx.float32, mx.bfloat16, getattr(mx, "float64", None)) if d is not None
)
_BF16_NP = np.dtype(ml_dtypes.bfloat16)

# Serialize MLX graph construction / evaluation across StreamingLoader worker threads
# (and concurrent loads) so Metal default-stream command buffers never race, while
# I/O, decompression, and NumPy staging remain parallel.
_EVAL_LOCK = threading.Lock()


def numpy_dtype(dtype: mx.Dtype) -> np.dtype:
    if dtype not in _MLX_TO_NUMPY:
        raise TypeError(f"no numpy dtype for {dtype}")
    return _MLX_TO_NUMPY[dtype]


def mlx_dtype(dtype: np.dtype) -> mx.Dtype:
    key = np.dtype(dtype).newbyteorder("=")
    if key not in _NUMPY_TO_MLX:
        raise TypeError(f"no mlx dtype for {dtype}")
    return _NUMPY_TO_MLX[key]


def _prepare_host_buffer(buffer: np.ndarray, *, downcast_float64: bool) -> tuple[np.ndarray, tuple[int, ...], bool]:
    """Normalize byteorder, contiguity, and float64 downcasting on the caller/worker thread (lock-free)."""
    if not buffer.dtype.isnative:
        buffer = buffer.astype(buffer.dtype.newbyteorder("="))
    shape = buffer.shape
    if buffer.dtype == _BF16_NP:
        if shape == ():
            return np.ascontiguousarray(buffer.reshape(1)).view(np.uint16), shape, True
        # Preserve multi-dimensional shape so stacked tensors with >2^31 elements never
        # overflow MLX's 32-bit per-dimension shape limit.
        return np.ascontiguousarray(buffer).view(np.uint16), shape, True
    if buffer.dtype == np.float64 and downcast_float64:
        # Metal GPU does not support float64 ops (e.g. reshape); downcast to float32 explicitly.
        buffer = buffer.astype(np.float32, copy=False)
    else:
        # Validate dtype before entering MLX so unsupported types (e.g. complex128) raise TypeError.
        mlx_dtype(buffer.dtype)
    return np.ascontiguousarray(buffer), shape, False


def _from_prepared(raw: np.ndarray, shape: tuple[int, ...], is_bf16: bool) -> mx.array:
    """Create an MLX array from a prepared host buffer (must be called under ``_EVAL_LOCK``)."""
    if raw.dtype == np.float64 and hasattr(mx, "float64"):
        arr = mx.array(raw, dtype=mx.float64)
    else:
        arr = mx.array(raw)
    if is_bf16:
        arr = arr.view(mx.bfloat16)
    return arr.reshape(shape) if tuple(arr.shape) != shape else arr


class MlxBackend:
    """Streams assembled buffers directly into Apple Silicon MLX arrays.

    Can be used standalone via :func:`tensorferry.mlx.load` / :func:`load_arrays`,
    or passed as ``backend=MlxBackend()`` to :func:`tensorferry.jax.load` to load
    Equinox/JAX pytrees directly into ``mx.array`` leaves without a duplicate JAX
    host copy. ``target.placement`` is ignored because MLX uses unified memory.
    """

    def __init__(self, *, downcast_float64: bool | None = None) -> None:
        if downcast_float64 is None:
            downcast_float64 = mx.default_device() == mx.gpu
        self.downcast_float64 = downcast_float64

    def effective_dtype(self, dtype: np.dtype) -> mx.Dtype:
        dt = mlx_dtype(dtype)
        if self.downcast_float64 and dt == getattr(mx, "float64", None):
            return mx.float32
        return dt

    def accepts_mapped(self, target: Target) -> bool:
        """Mapped file views are copied straight into MLX without an extra host staging buffer."""
        return True

    def host_buffer(self, target: Target) -> np.ndarray:
        return np.empty(target.shape, target.dtype)

    def finish(self, target: Target, buffer: np.ndarray) -> mx.array:
        raw, shape, is_bf16 = _prepare_host_buffer(buffer, downcast_float64=self.downcast_float64)
        with _EVAL_LOCK:
            arr = _from_prepared(raw, shape, is_bf16)
            mx.eval(arr)
        return arr

    def finish_many(self, targets: Sequence[Target], buffers: Sequence[np.ndarray]) -> list[mx.array]:
        prepared = [_prepare_host_buffer(buf, downcast_float64=self.downcast_float64) for buf in buffers]
        with _EVAL_LOCK:
            out = [_from_prepared(raw, shape, is_bf16) for raw, shape, is_bf16 in prepared]
            if out:
                mx.eval(*out)
        return out


def _walk_arrays(tree: Any, prefix: str = "") -> Iterable[tuple[str, mx.array]]:
    if isinstance(tree, mx.array):
        yield prefix, tree
    elif isinstance(tree, Mapping):
        for k, v in tree.items():
            sub = f"{prefix}.{k}" if prefix else str(k)
            yield from _walk_arrays(v, sub)
    elif isinstance(tree, (list, tuple)):
        for i, v in enumerate(tree):
            sub = f"{prefix}.{i}" if prefix else str(i)
            yield from _walk_arrays(v, sub)


def _rebuild_tree(tree: Any, replacements: Mapping[str, Any], prefix: str = "") -> Any:
    if isinstance(tree, mx.array):
        return replacements.get(prefix, tree)
    if isinstance(tree, Mapping):
        items = {k: _rebuild_tree(v, replacements, f"{prefix}.{k}" if prefix else str(k)) for k, v in tree.items()}
        if isinstance(tree, dict):
            return items
        return items
    if isinstance(tree, list):
        return [_rebuild_tree(v, replacements, f"{prefix}.{i}" if prefix else str(i)) for i, v in enumerate(tree)]
    if isinstance(tree, tuple):
        return tuple(_rebuild_tree(v, replacements, f"{prefix}.{i}" if prefix else str(i)) for i, v in enumerate(tree))
    return tree


@dataclass(frozen=True, eq=False)
class _Layout:
    groups: tuple[tuple[str, ...], ...]  # dotted names sharing one mx.array identity
    templates: tuple[mx.array, ...]
    targets: tuple[Target, ...]

    def shape_of(self, filled: Iterable[int], backend: Backend) -> dict[str, tuple[tuple[int, ...], mx.Dtype]]:
        loaded = set(filled)
        eff = backend.effective_dtype if isinstance(backend, MlxBackend) else mlx_dtype
        out: dict[str, tuple[tuple[int, ...], mx.Dtype]] = {}
        for i, (names, template, target) in enumerate(zip(self.groups, self.templates, self.targets, strict=True)):
            dt = eff(target.dtype) if i in loaded else template.dtype
            for name in names:
                out[name] = (target.shape, dt)
        return out


def _layout(model: Model, dtype: mx.Dtype | None) -> _Layout:
    params = model.parameters() if isinstance(model, nn.Module) else model
    by_id: dict[int, list[str]] = {}
    arrays: dict[int, mx.array] = {}
    for name, leaf in _walk_arrays(params):
        by_id.setdefault(id(leaf), []).append(name)
        arrays[id(leaf)] = leaf
    groups, templates, targets = [], [], []
    for key, names in by_id.items():
        leaf = arrays[key]
        final = dtype if dtype is not None and leaf.dtype in _FLOATING_MLX else leaf.dtype
        groups.append(tuple(names))
        templates.append(leaf)
        targets.append(Target(tuple(leaf.shape), numpy_dtype(final), None))
    return _Layout(tuple(groups), tuple(templates), tuple(targets))


def _specs(lay: _Layout, keys: KeysFn | None, prefix: str) -> tuple[list[list[Spec]], str]:
    if keys is None:
        head = f"{prefix}." if prefix else ""

        def keys(name: str, array: mx.array) -> Spec:
            return head + name

        scope = head
    else:
        scope = prefix
    specs = [
        [keys(name, template) for name in names] for names, template in zip(lay.groups, lay.templates, strict=True)
    ]
    return specs, scope


def _plan(
    lay: _Layout,
    index: Index,
    specs: list[list[Spec]],
    scope: str,
    strict: bool,
    ignore: Ignore = (),
) -> Plan:
    requests, tied_copies = [], set()
    for i, (names, target, group) in enumerate(zip(lay.groups, lay.targets, specs, strict=True)):
        present = [j for j, s in enumerate(group) if isinstance(s, str) and s in index]
        named = [j for j, s in enumerate(group) if s is not None]
        chosen = present[0] if present else (named[0] if named else 0)
        tied_copies |= {group[j] for j in present[1:]}
        requests.append(Request(i, names[chosen], target, group[chosen], required=False))
    user = ignore if callable(ignore) else frozenset(ignore).__contains__

    def ignored(key: str) -> bool:
        return key in tied_copies or bool(user(key))

    return build_plan(requests, index, strict=strict, scope=scope, ignore=ignored)


def _assemble(model: Model, lay: _Layout, arrays: dict[int, Any]) -> Any:
    replacements: dict[str, Any] = {}
    for i, names in enumerate(lay.groups):
        if i in arrays:
            value = arrays[i]
            for name in names:
                replacements[name] = value
    if isinstance(model, nn.Module):
        if replacements:
            updated = _rebuild_tree(model.parameters(), replacements)
            model.update(updated, strict=False)
        return model
    return _rebuild_tree(model, replacements)


def load[T: Model](
    model: T,
    source: Source | Sequence[Source],
    *,
    store: StoreLike | None = None,
    keys: KeysFn | None = None,
    prefix: str = "",
    strict: bool = True,
    ignore: Ignore = (),
    dtype: mx.Dtype | None = None,
    loader: Loader | None = None,
    backend: Backend | None = None,
    cache: CacheLike = None,
) -> Pending[T]:
    """Load weights into an ``mlx.nn.Module`` (in place) or a nested dict/list/tuple tree.

    When loading into an ``mlx.nn.Module``, wait for ``pending.result()`` before using the module,
    as parameters are updated from the background loader thread.
    """
    active_backend = backend or MlxBackend()
    lay = _layout(model, dtype)
    specs, scope = _specs(lay, keys, prefix)
    loaded = [i for i, group in enumerate(specs) if not all(spec is None for spec in group)]
    return _start_load(
        source,
        store,
        cache,
        lambda index: _plan(lay, index, specs, scope, strict, ignore),
        lambda _, arrays: _assemble(model, lay, arrays),
        backend=active_backend,
        loader=loader,
        shape=lay.shape_of(loaded, active_backend) if strict else None,
        shape_of=None if strict else lambda planned: lay.shape_of((f.index for f in planned.fills), active_backend),
    )


def load_arrays(
    source: Source | Sequence[Source],
    *,
    store: StoreLike | None = None,
    names: Sequence[str] | None = None,
    loader: Loader | None = None,
    backend: Backend | None = None,
    cache: CacheLike = None,
) -> Pending[dict[str, mx.array]]:
    """Start loading every array in `source` (or just `names`), by key, directly into MLX arrays."""
    active_backend = backend or MlxBackend()
    eff = active_backend.effective_dtype if isinstance(active_backend, MlxBackend) else mlx_dtype
    return _start_arrays(
        source,
        store=store,
        names=names,
        backend=active_backend,
        placement=None,
        loader=loader,
        cache=cache,
        native=True,
        shape=lambda t: (t.shape, eff(t.dtype)),
    )
