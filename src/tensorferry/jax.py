from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Sharding, SingleDeviceSharding
from jax.tree_util import DictKey, FlattenedIndexKey, GetAttrKey, SequenceKey

from tensorferry.api import Pending, Source, _start_arrays, _start_load
from tensorferry.backend import Backend
from tensorferry.cache import CacheLike
from tensorferry.loader import Loader
from tensorferry.plan import Ignore, Request, Spec, Target, build_plan
from tensorferry.store import StoreLike

__all__ = [
    "JaxBackend",
    "KeysFn",
    "Placement",
    "Uncommitted",
    "is_slot",
    "load",
    "load_arrays",
    "state_dict_key",
]

type KeyPath = tuple[Any, ...]
# None: a leaf's own committed sharding if it has one, else JAX's default
# device, uncommitted -- exactly where jnp.asarray would put it. A Device or
# Sharding commits every slot there. "host": numpy. A callable decides per
# leaf, returning a Device, a Sharding, or None for numpy.
type Placement = jax.Device | Sharding | Literal["host"] | Callable[[KeyPath, Any], jax.Device | Sharding | None] | None
# Maps a slot's key path and final shape to the stored tensors behind it.
type KeysFn = Callable[[KeyPath, jax.ShapeDtypeStruct], Spec]


@dataclass(frozen=True, slots=True)
class Uncommitted:
    device: jax.Device


def _sharding_of(target: Target) -> Sharding | None:
    """The sharding a slot's `jax.ShapeDtypeStruct` states: None unless committed."""
    placement = _normalize_placement(target.placement)
    return None if isinstance(placement, Uncommitted) else placement


def _normalize_placement(placement: Any) -> Sharding | Uncommitted | None:
    if isinstance(placement, Uncommitted):
        return placement
    return _as_sharding(placement)


class JaxBackend:
    """A target without a placement stays in host memory as a NumPy array."""

    def __init__(self, *, enable_x64: bool | None = None) -> None:
        if enable_x64 is None:
            enable_x64 = bool(getattr(jax.config, "jax_enable_x64", False))  # thread-local aware
        self.enable_x64 = enable_x64

    def accepts_mapped(self, target: Target) -> bool:
        """Host (numpy) arrays may view a memory-mapped file; device arrays may not."""
        return _normalize_placement(target.placement) is None

    def host_buffer(self, target: Target) -> np.ndarray:
        return np.empty(target.shape, target.dtype)

    def finish(self, target: Target, buffer: np.ndarray) -> Any:
        return self.finish_many([target], [buffer])[0]

    def finish_many(self, targets: Sequence[Target], buffers: Sequence[np.ndarray]) -> list[Any]:
        out: list[Any] = list(buffers)
        placements = [_normalize_placement(t.placement) for t in targets]
        committed = [i for i, p in enumerate(placements) if isinstance(p, Sharding)]
        uncommitted: dict[jax.Device, list[int]] = {}
        for i, p in enumerate(placements):
            if isinstance(p, Uncommitted):
                uncommitted.setdefault(p.device, []).append(i)
        with jax.enable_x64(self.enable_x64):
            if committed:
                arrays = jax.device_put([buffers[i] for i in committed], [placements[i] for i in committed])
                jax.block_until_ready(arrays)
                for i, array in zip(committed, arrays, strict=True):
                    out[i] = array
            for device, indices in uncommitted.items():
                # No device named, so the result is uncommitted; the default
                # device is this thread's, so set it to the caller's.
                with jax.default_device(device):
                    arrays = jax.device_put([buffers[i] for i in indices])
                jax.block_until_ready(arrays)
                for i, array in zip(indices, arrays, strict=True):
                    out[i] = array
        return out


def state_dict_key(path: KeyPath) -> str:
    parts: list[str] = []
    for entry in path:
        match entry:
            case GetAttrKey(name=name):
                parts.append(name)
            case SequenceKey(idx=idx) | FlattenedIndexKey(key=idx):
                parts.append(str(idx))
            case DictKey(key=key):
                parts.append(str(key))
            case _:
                raise TypeError(f"unsupported key path entry {entry!r}")
    return ".".join(parts)


def is_slot(leaf: Any) -> bool:
    """The default test for a leaf to fill: any shape-only leaf, or a floating array."""
    if isinstance(leaf, jax.ShapeDtypeStruct):
        return True
    return isinstance(leaf, (jax.Array, np.ndarray)) and jnp.issubdtype(leaf.dtype, jnp.inexact)


@dataclass(frozen=True, eq=False)
class _Layout:
    """A tree's slots and the arrays they become; known without reading anything."""

    treedef: Any
    leaves: tuple[Any, ...]
    paths: tuple[KeyPath, ...]
    targets: dict[int, Target]  # by leaf index, for the slots only

    def shape_of(self, filled: Iterable[int]) -> Any:
        leaves = list(self.leaves)
        for i in filled:
            t = self.targets[i]
            leaves[i] = _struct(t)
        return jax.tree_util.tree_unflatten(self.treedef, leaves)

    def specs(self, keys: KeysFn) -> dict[int, Spec]:
        """Each slot's spec, by leaf index; None marks a slot to leave alone."""
        return {i: keys(self.paths[i], _struct(t)) for i, t in self.targets.items()}

    def requests(self, specs: dict[int, Spec]) -> list[Request]:
        """One request per slot; a shape-only slot must be loaded, an array may keep its value."""
        return [
            Request(
                i,
                jax.tree_util.keystr(self.paths[i]),
                t,
                specs[i],
                required=isinstance(self.leaves[i], jax.ShapeDtypeStruct),
            )
            for i, t in self.targets.items()
        ]

    def assemble(self, arrays: dict[int, Any]) -> Any:
        leaves = list(self.leaves)
        for i, array in arrays.items():
            leaves[i] = array
        return jax.tree_util.tree_unflatten(self.treedef, leaves)


def _layout(
    tree: Any,
    *,
    dtype: Any = None,
    device: Placement = None,
    is_slot: Callable[[Any], bool] = is_slot,
) -> _Layout:
    place = _placement(device)
    flat, treedef = jax.tree_util.tree_flatten_with_path(tree)
    targets: dict[int, Target] = {}
    for i, (path, leaf) in enumerate(flat):
        if not is_slot(leaf):
            continue
        leaf_dtype = np.dtype(leaf.dtype)
        if dtype is not None and jnp.issubdtype(leaf_dtype, jnp.inexact):
            leaf_dtype = np.dtype(dtype)
        targets[i] = Target(tuple(leaf.shape), leaf_dtype, place(path, leaf))
    return _Layout(treedef, tuple(leaf for _, leaf in flat), tuple(p for p, _ in flat), targets)


def load(
    tree: Any,
    source: Source | Sequence[Source],
    *,
    store: StoreLike | None = None,
    keys: KeysFn | None = None,
    prefix: str = "",
    strict: bool = True,
    ignore: Ignore = (),
    dtype: Any = None,
    device: Placement = None,
    is_slot: Callable[[Any], bool] = is_slot,
    loader: Loader | None = None,
    backend: Backend | None = None,
    cache: CacheLike = None,
) -> Pending[Any]:
    """Returns immediately. Compile against pending.shape while the weights load, then use pending.result() to get the
    filled pytree.
    """
    lay = _layout(tree, dtype=dtype, device=device, is_slot=is_slot)
    specs, scope = _specs(lay, keys, prefix)
    loaded = [i for i, spec in specs.items() if spec is not None]
    return _start_load(
        source,
        store,
        cache,
        lambda index: build_plan(lay.requests(specs), index, strict=strict, scope=scope, ignore=ignore),
        lambda _, arrays: lay.assemble(arrays),
        backend=backend or JaxBackend(),
        loader=loader,
        shape=lay.shape_of(loaded) if strict else None,
        shape_of=None if strict else lambda planned: lay.shape_of(f.index for f in planned.fills),
    )


def load_arrays(
    source: Source | Sequence[Source],
    *,
    store: StoreLike | None = None,
    names: Sequence[str] | None = None,
    device: jax.Device | Sharding | Literal["host"] | None = "host",
    loader: Loader | None = None,
    cache: CacheLike = None,
) -> Pending[dict[str, Any]]:
    """Start loading every array in `source` (or just `names`), by key, in file order."""
    return _start_arrays(
        source,
        store=store,
        names=names,
        backend=JaxBackend(),
        placement=_placement(device)((), None),
        loader=loader,
        cache=cache,
        native=True,
        shape=_struct,
    )


def _specs(lay: _Layout, keys: KeysFn | None, prefix: str) -> tuple[dict[int, Spec], str]:
    if keys is None:
        head = f"{prefix}." if prefix else ""

        def keys(path: KeyPath, target: jax.ShapeDtypeStruct) -> Spec:
            return head + state_dict_key(path)

        return lay.specs(keys), head
    return lay.specs(keys), prefix


def _struct(target: Target) -> jax.ShapeDtypeStruct:
    """`target` as the shape-only array JAX compiles against."""
    return jax.ShapeDtypeStruct(target.shape, target.dtype, sharding=_sharding_of(target))


def _placement(device: Placement) -> Callable[[KeyPath, Any], Sharding | Uncommitted | None]:
    """`device` as a per-leaf function, with the default device fixed now."""
    if isinstance(device, str):
        if device != "host":
            raise ValueError(f"device must be a Device, a Sharding, 'host' or a function, not {device!r}")
        return lambda path, leaf: None
    if callable(device) and not isinstance(device, (jax.Device, Sharding)):
        chosen = device
        return lambda path, leaf: _as_sharding(chosen(path, leaf))
    if device is not None:
        sharding = _as_sharding(device)
        return lambda path, leaf: sharding
    default = Uncommitted(_default_device())

    def own_or_default(path: KeyPath, leaf: Any) -> Sharding | Uncommitted:
        if isinstance(leaf, jax.Array):
            if leaf.committed:
                return leaf.sharding
            (where,) = leaf.devices()
            return Uncommitted(where)
        return getattr(leaf, "sharding", None) or default  # a stated sharding commits

    return own_or_default


def _as_sharding(device: Any) -> Sharding | None:
    if device is None or isinstance(device, Sharding):
        return device
    if isinstance(device, jax.Device):
        return SingleDeviceSharding(device)
    raise TypeError(
        f"cannot place a JAX array on {device!r}: expected a jax.Device, a Sharding, "
        "Uncommitted, or None for host memory"
    )


def _default_device() -> jax.Device:
    configured = getattr(jax.config, "jax_default_device", None)  # thread-local aware
    if isinstance(configured, jax.Device):
        return configured
    if isinstance(configured, str):
        return jax.local_devices(backend=configured)[0]
    return jax.local_devices()[0]
