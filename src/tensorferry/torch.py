import mmap
import threading
import weakref
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import ml_dtypes
import numpy as np
import torch

from tensorferry.api import Pending, Source, _start_arrays, _start_load
from tensorferry.backend import Backend
from tensorferry.cache import CacheLike
from tensorferry.formats import Index
from tensorferry.loader import Loader
from tensorferry.plan import Ignore, Plan, Request, Spec, Target, build_plan
from tensorferry.store import StoreLike

__all__ = [
    "KeysFn",
    "Placement",
    "TorchBackend",
    "load",
    "load_arrays",
    "load_state_dict",
    "numpy_dtype",
    "torch_dtype",
]

# None: each tensor keeps its device, meta tensors go to torch's default device.
# A callable decides per tensor, from its state_dict name and current tensor.
type Placement = torch.device | str | Callable[[str, torch.Tensor], torch.device | str | None] | None
# Maps a state_dict name and its current tensor to the stored tensors behind it.
type KeysFn = Callable[[str, torch.Tensor], Spec]
type Model = torch.nn.Module | Mapping[str, torch.Tensor]

_TORCH_TO_NUMPY: dict[torch.dtype, np.dtype] = {
    torch.float64: np.dtype(np.float64),
    torch.float32: np.dtype(np.float32),
    torch.float16: np.dtype(np.float16),
    torch.bfloat16: np.dtype(ml_dtypes.bfloat16),
    torch.float8_e4m3fn: np.dtype(ml_dtypes.float8_e4m3fn),
    torch.float8_e5m2: np.dtype(ml_dtypes.float8_e5m2),
    torch.complex64: np.dtype(np.complex64),
    torch.complex128: np.dtype(np.complex128),
    torch.int64: np.dtype(np.int64),
    torch.int32: np.dtype(np.int32),
    torch.int16: np.dtype(np.int16),
    torch.int8: np.dtype(np.int8),
    torch.uint64: np.dtype(np.uint64),
    torch.uint32: np.dtype(np.uint32),
    torch.uint16: np.dtype(np.uint16),
    torch.uint8: np.dtype(np.uint8),
    torch.bool: np.dtype(np.bool_),
}
_NUMPY_TO_TORCH = {v: k for k, v in _TORCH_TO_NUMPY.items()}


def numpy_dtype(dtype: torch.dtype) -> np.dtype:
    if dtype not in _TORCH_TO_NUMPY:
        raise TypeError(f"no numpy dtype for {dtype}")
    return _TORCH_TO_NUMPY[dtype]


def torch_dtype(dtype: np.dtype) -> torch.dtype:
    key = np.dtype(dtype).newbyteorder("=")
    if key not in _NUMPY_TO_TORCH:
        raise TypeError(f"no torch dtype for {dtype}")
    return _NUMPY_TO_TORCH[key]


# What torch.from_numpy takes directly. Everything else -- bf16 and every fp8
# (ml_dtypes, whose numpy kind varies: e5m2 reports "f") and the wider
# unsigned integers on older torch -- goes through a uint8 view instead.
_FROM_NUMPY = frozenset(
    np.dtype(t)
    for t in (
        np.float16, np.float32, np.float64, np.complex64, np.complex128,
        np.int8, np.int16, np.int32, np.int64, np.uint8, np.bool_,
    )
)  # fmt: skip


def _as_tensor(buffer: np.ndarray) -> torch.Tensor:
    if not buffer.dtype.isnative:
        buffer = buffer.astype(buffer.dtype.newbyteorder("="))
    if buffer.dtype in _FROM_NUMPY:
        return torch.from_numpy(buffer)
    raw = torch.from_numpy(buffer.reshape(-1).view(np.uint8))
    return raw.view(torch_dtype(buffer.dtype)).reshape(buffer.shape)


class TorchBackend:
    """CUDA transfers use pinned host buffers by default."""

    _ALIGN = 64
    _MAPPED_BATCH_BYTES = 32 << 20

    def __init__(self, *, pin_memory: bool | None = None) -> None:
        self.pin_memory = pin_memory
        # Arenas by the id of their host array, which every buffer of the batch
        # views. An entry goes when that array dies, so a batch abandoned by a
        # failed or cancelled load cannot keep its arena (or pinned pages) alive,
        # and an id is never reused while its entry exists.
        self._arenas: dict[int, tuple[weakref.ref[np.ndarray], torch.Tensor, list[int]]] = {}
        self._lock = threading.Lock()

    def accepts_mapped(self, target: Target) -> bool:
        """CPU tensors retain file views; CUDA copies file ranges without staging."""
        device = _device_of(target).type
        return device == "cpu" or (device == "cuda" and self.pin_memory is not True)

    def host_buffer(self, target: Target) -> np.ndarray:
        raw = self._raw(target.nbytes, _device_of(target))
        if raw is None:
            return np.empty(target.shape, target.dtype)
        return raw.numpy().view(target.dtype).reshape(target.shape)

    def finish(self, target: Target, buffer: np.ndarray) -> Any:
        return self._move(_as_tensor(buffer), _device_of(target))

    def host_buffers(self, targets: Sequence[Target]) -> list[np.ndarray]:
        device = _device_of(targets[0])
        if (
            device.type == "cpu"
            or any(_device_of(t) != device for t in targets)
            # A big-endian array must be converted, which a raw arena copy cannot do.
            or any(not t.dtype.isnative for t in targets)
        ):
            return [self.host_buffer(t) for t in targets]
        offsets, size = [], 0
        for t in targets:
            size = -(-size // self._ALIGN) * self._ALIGN
            offsets.append(size)
            size += t.nbytes
        raw = self._raw(size, device)
        arena = raw if raw is not None else torch.from_numpy(np.empty(size, np.uint8))
        flat = arena.numpy()
        buffers = [flat[o : o + t.nbytes].view(t.dtype).reshape(t.shape) for t, o in zip(targets, offsets, strict=True)]
        with self._lock:
            self._arenas[id(flat)] = (weakref.ref(flat), arena, offsets)
        weakref.finalize(flat, self._forget, id(flat))
        return buffers

    def finish_many(self, targets: Sequence[Target], buffers: Sequence[np.ndarray]) -> list[Any]:
        entry = self._take(buffers[0])
        if entry is None:
            mapped = self._finish_mapped_many(targets, buffers)
            if mapped is not None:
                return mapped
            return [self.finish(t, b) for t, b in zip(targets, buffers, strict=True)]
        arena, offsets = entry
        placed = self._move(arena, _device_of(targets[0]))
        return [
            placed[o : o + t.nbytes].view(torch_dtype(t.dtype)).reshape(t.shape)
            for t, o in zip(targets, offsets, strict=True)
        ]

    def _finish_mapped_many(self, targets: Sequence[Target], buffers: Sequence[np.ndarray]) -> list[Any] | None:
        """Copy adjacent mapped tensors with one transfer per bounded file range."""
        device = _device_of(targets[0])
        if device.type != "cuda" or any(_device_of(t) != device for t in targets):
            return None

        def mapping_of(buffer: np.ndarray) -> mmap.mmap | None:
            root: Any = buffer
            while isinstance(root, np.ndarray) and root.base is not None:
                root = root.base
            if isinstance(root, memoryview):
                root = root.obj
            return root if isinstance(root, mmap.mmap) else None

        mapping = mapping_of(buffers[0])
        if mapping is None or any(mapping_of(b) is not mapping for b in buffers[1:]):
            return None
        source = np.frombuffer(mapping, np.uint8)
        origin = source.ctypes.data
        spans = sorted((b.ctypes.data - origin, i, b.nbytes) for i, b in enumerate(buffers))
        out: list[Any] = [None] * len(targets)
        batch: list[tuple[int, int, int]] = []
        lo = hi = 0

        def finish() -> None:
            placed = self._move(torch.from_numpy(source[lo:hi]), device)
            for start, i, size in batch:
                out[i] = (
                    placed[start - lo : start - lo + size].view(torch_dtype(targets[i].dtype)).reshape(targets[i].shape)
                )

        for start, i, size in spans:
            if batch and (
                start < hi
                or start - hi > self._ALIGN
                or start + size - lo > self._MAPPED_BATCH_BYTES
                # Match the alignment of staged CUDA tensors: kernels can
                # choose different arithmetic for an unaligned weight pointer.
                or (start - lo) % self._ALIGN
                or (start - lo) % targets[i].dtype.itemsize
            ):
                finish()
                batch = []
            if not batch:
                lo = start
            hi = start + size
            batch.append((start, i, size))
        if batch:
            finish()
        return out

    def _take(self, buffer: np.ndarray) -> tuple[torch.Tensor, list[int]] | None:
        node: Any = buffer
        with self._lock:
            while isinstance(node, np.ndarray):
                entry = self._arenas.get(id(node))
                if entry is not None and entry[0]() is node:
                    del self._arenas[id(node)]
                    return entry[1], entry[2]
                node = node.base
        return None

    def _forget(self, key: int) -> None:
        with self._lock:
            self._arenas.pop(key, None)

    def _raw(self, nbytes: int, device: torch.device) -> torch.Tensor | None:
        """Pinned host bytes for a CUDA target, or None for ordinary memory."""
        pin = self.pin_memory if self.pin_memory is not None else device.type == "cuda"
        if pin and torch.cuda.is_available():
            return torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
        return None

    def _move(self, host: torch.Tensor, device: torch.device) -> torch.Tensor:
        if device.type == "cpu":
            return host
        if device.type == "cuda":
            pinned = host.is_pinned()
            out = host.to(device, non_blocking=pinned)
            if pinned:
                torch.cuda.current_stream(device).synchronize()
            return out
        return host.to(device)


def _device_of(target: Target) -> torch.device:
    return target.placement if target.placement is not None else torch.device("cpu")


@dataclass(frozen=True, eq=False)
class _Layout:
    groups: tuple[tuple[str, ...], ...]  # names sharing one tensor, in state_dict order
    templates: tuple[torch.Tensor, ...]  # each group's current tensor
    targets: tuple[Target, ...]

    def shape_of(self, filled: Iterable[int]) -> dict[str, torch.Tensor]:
        loaded = set(filled)
        out: dict[str, torch.Tensor] = {}
        for i, (names, template, target) in enumerate(zip(self.groups, self.templates, self.targets, strict=True)):
            dtype = torch_dtype(target.dtype) if i in loaded else template.dtype
            out |= dict.fromkeys(names, torch.empty(target.shape, dtype=dtype, device="meta"))
        return out


def _layout(model: Model, dtype: torch.dtype | None, device: Placement) -> _Layout:
    state = model.state_dict(keep_vars=True) if isinstance(model, torch.nn.Module) else model
    place = _placement(device)
    by_tensor: dict[int, list[str]] = {}
    tensors: dict[int, torch.Tensor] = {}
    for name, tensor in state.items():
        by_tensor.setdefault(id(tensor), []).append(name)
        tensors[id(tensor)] = tensor
    groups, templates, targets = [], [], []
    for key, names in by_tensor.items():
        tensor = tensors[key]
        final = dtype if dtype is not None and tensor.is_floating_point() else tensor.dtype
        groups.append(tuple(names))
        templates.append(tensor)
        targets.append(Target(tuple(tensor.shape), numpy_dtype(final), place(names[0], tensor)))
    return _Layout(tuple(groups), tuple(templates), tuple(targets))


def _specs(lay: _Layout, keys: KeysFn | None, prefix: str) -> tuple[list[list[Spec]], str]:
    if keys is None:
        head = f"{prefix}." if prefix else ""

        def keys(name: str, tensor: torch.Tensor) -> Spec:
            return head + name

        scope = head
    else:
        scope = prefix
    specs = [
        [keys(name, template) for name in names] for names, template in zip(lay.groups, lay.templates, strict=True)
    ]
    return specs, scope


def _skipped(group_specs: list[Spec]) -> bool:
    return all(spec is None for spec in group_specs)


def _plan(
    lay: _Layout,
    index: Index,
    specs: list[list[Spec]],
    scope: str,
    strict: bool,
    ignore: Ignore = (),
) -> Plan:
    requests, tied_copies = [], set()
    for i, (names, template, target, group) in enumerate(
        zip(lay.groups, lay.templates, lay.targets, specs, strict=True)
    ):
        # A tied tensor loads from whichever of its names the checkpoint holds.
        present = [j for j, s in enumerate(group) if isinstance(s, str) and s in index]
        named = [j for j, s in enumerate(group) if s is not None]
        chosen = present[0] if present else (named[0] if named else 0)
        tied_copies |= {group[j] for j in present[1:]}
        requests.append(Request(i, names[chosen], target, group[chosen], required=template.is_meta))
    user = ignore if callable(ignore) else frozenset(ignore).__contains__

    def ignored(key: str) -> bool:
        return key in tied_copies or bool(user(key))

    return build_plan(requests, index, strict=strict, scope=scope, ignore=ignored)


def _shapes(
    lay: _Layout, specs: list[list[Spec]], strict: bool
) -> tuple[dict[str, torch.Tensor] | None, Callable[[Plan], dict[str, torch.Tensor]] | None]:
    """`start`'s `shape` / `shape_of`: known at once when strict, else once the plan is."""
    if strict:
        return lay.shape_of(i for i, group in enumerate(specs) if not _skipped(group)), None
    return None, lambda planned: lay.shape_of(f.index for f in planned.fills)


def _state_dict(lay: _Layout, arrays: dict[int, Any]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for i, (names, template) in enumerate(zip(lay.groups, lay.templates, strict=True)):
        out |= dict.fromkeys(names, arrays.get(i, template))
    return out


def _assign(module: torch.nn.Module, lay: _Layout, arrays: dict[int, Any]) -> torch.nn.Module:
    for i, (names, template) in enumerate(zip(lay.groups, lay.templates, strict=True)):
        if i not in arrays:
            continue
        tensor = arrays[i]
        if isinstance(template, torch.nn.Parameter):
            tensor = torch.nn.Parameter(tensor, requires_grad=template.requires_grad)
        for name in names:
            owner_name, _, attr = name.rpartition(".")
            owner = module.get_submodule(owner_name)
            if attr in owner._parameters:
                owner._parameters[attr] = tensor
            else:
                owner._buffers[attr] = tensor
    return module


def load(
    module: torch.nn.Module,
    source: Source | Sequence[Source],
    *,
    store: StoreLike | None = None,
    keys: KeysFn | None = None,
    prefix: str = "",
    strict: bool = True,
    ignore: Ignore = (),
    dtype: torch.dtype | None = None,
    device: Placement = None,
    loader: Loader | None = None,
    backend: Backend | None = None,
    cache: CacheLike = None,
) -> Pending[torch.nn.Module]:
    """Replaces parameters and persistent buffers in place, preserving requires_grad. Wait for pending.result() before
    using the module.
    """
    return _start_model(
        module,
        source,
        (lambda lay, arrays: _assign(module, lay, arrays)),
        store=store,
        keys=keys,
        prefix=prefix,
        strict=strict,
        ignore=ignore,
        dtype=dtype,
        device=device,
        loader=loader,
        backend=backend,
        cache=cache,
    )


def load_state_dict(
    model: Model,
    source: Source | Sequence[Source],
    *,
    store: StoreLike | None = None,
    keys: KeysFn | None = None,
    prefix: str = "",
    strict: bool = True,
    ignore: Ignore = (),
    dtype: torch.dtype | None = None,
    device: Placement = None,
    loader: Loader | None = None,
    backend: Backend | None = None,
    cache: CacheLike = None,
) -> Pending[dict[str, torch.Tensor]]:
    return _start_model(
        model,
        source,
        _state_dict,
        store=store,
        keys=keys,
        prefix=prefix,
        strict=strict,
        ignore=ignore,
        dtype=dtype,
        device=device,
        loader=loader,
        backend=backend,
        cache=cache,
    )


def load_arrays(
    source: Source | Sequence[Source],
    *,
    store: StoreLike | None = None,
    names: Sequence[str] | None = None,
    device: torch.device | str = "cpu",
    loader: Loader | None = None,
    cache: CacheLike = None,
) -> Pending[dict[str, torch.Tensor]]:
    return _start_arrays(
        source,
        store=store,
        names=names,
        backend=TorchBackend(),
        placement=torch.device(device),
        loader=loader,
        cache=cache,
        native=True,
        shape=lambda t: torch.empty(t.shape, dtype=torch_dtype(t.dtype), device="meta"),
    )


def _start_model[T](
    model: Model,
    source: Source | Sequence[Source],
    assemble: Callable[["_Layout", dict[int, Any]], T],
    *,
    store: StoreLike | None,
    keys: KeysFn | None,
    prefix: str,
    strict: bool,
    ignore: Ignore,
    dtype: torch.dtype | None,
    device: Placement,
    loader: Loader | None,
    backend: Backend | None,
    cache: CacheLike,
) -> Pending[T]:
    lay = _layout(model, dtype, device)
    specs, scope = _specs(lay, keys, prefix)
    shape, shape_of = _shapes(lay, specs, strict)
    return _start_load(
        source,
        store,
        cache,
        lambda index: _plan(lay, index, specs, scope, strict, ignore),
        lambda _, arrays: assemble(lay, arrays),
        backend=backend or TorchBackend(),
        loader=loader,
        shape=shape,
        shape_of=shape_of,
    )


def _placement(device: Placement) -> Callable[[str, torch.Tensor], torch.device]:
    """`device` as a per-tensor function, with the default device fixed now."""
    if device is None:
        default = _default_device()
        return lambda name, tensor: default if tensor.is_meta else tensor.device
    if callable(device) and not isinstance(device, (str, torch.device)):
        chosen = device
        return lambda name, tensor: torch.device(chosen(name, tensor) or "cpu")
    fixed = torch.device(device)
    return lambda name, tensor: fixed


def _default_device() -> torch.device:
    """torch's default device for new tensors, or the CPU when that is ``meta``."""
    device = torch.get_default_device()
    return torch.device("cpu") if device.type == "meta" else device
