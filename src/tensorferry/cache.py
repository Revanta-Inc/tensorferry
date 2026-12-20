import atexit
import bisect
import contextlib
import copy
import dataclasses
import functools
import hashlib
import json
import mmap
import os
import shutil
import threading
import time
import uuid
import warnings
import weakref
from collections.abc import Buffer, Callable, Iterable
from pathlib import Path
from typing import Any, TypeGuard

import numpy as np

from tensorferry._pool import TICK, DaemonPool, check_cancel
from tensorferry.formats import _SAFETENSORS_DTYPES, Tensor
from tensorferry.plan import Fill, Part, Plan
from tensorferry.store import Blob, LocalStore, ObjectStore, Store, StoreLike, as_store

__all__ = ["Cache", "CacheLike", "CachedStore", "default_cache_dir", "parse_bytes", "resolve_cache"]

# What a load's ``cache=`` accepts.
type CacheLike = Cache | str | os.PathLike[str] | bool | None

# How long written ranges wait before they are flushed and published, in seconds.
_SYNC_INTERVAL = 0.25
# How long a process keeps the right to fill a file once it has no read in flight.
_FILL_LINGER = 0.5
_STATE = "state.json"

# Bump the layout version when the on-disk format changes so processes can still open older entries.
_LAYOUT = "v1"
_ARRAYS = "arrays"  # names entries in state.json
_ARRAYS_PREFIX = "arrays-"  # names the folders of kept arrays
# What an entry's folder holds; a source segment spelled like these is renamed.
_ENTRY_FILES = frozenset({"data", "data.safetensors", _STATE, "lock", "fill.lock"})
# Bump when what goes into a cached array changes, e.g. how casts round.
_FORMAT = "tensorferry-arrays/1"
# Where arrays start in a cached file: 64 bytes, as XLA wants to alias host memory.
_ALIGN = 64
_CODES = {dtype: code for code, dtype in _SAFETENSORS_DTYPES.items()}
_UNITS = {"": 1, "K": 1 << 10, "M": 1 << 20, "G": 1 << 30, "T": 1 << 40}


def default_cache_dir() -> Path:
    """Where a cache goes unless told: `$XDG_CACHE_HOME/tensorferry`, else `~/.cache/tensorferry`."""
    base = os.environ.get("XDG_CACHE_HOME", "")
    root = Path(base) if base and Path(base).is_absolute() else Path.home() / ".cache"
    return root / "tensorferry"


def _data(folder: Path) -> Path:
    """A cached file's data: kept arrays are a safetensors file, and named so."""
    return folder / ("data.safetensors" if folder.name.startswith(_ARRAYS_PREFIX) else "data")


def _place(url: str, name: str = "") -> Path:
    """A source's folder, relative to the layout folder: its URL, one folder per segment."""
    scheme, sep, rest = url.partition("://")
    segments = [scheme, *rest.split("/")] if sep else url.split("/")
    segments += name.split("/")
    return Path(*(_segment(s) for s in segments if s not in ("", ".")))


def _segment(part: str) -> str:
    if part == ".." or len(part.encode()) > 200 or part in _ENTRY_FILES or part.startswith(_ARRAYS_PREFIX):
        return f"{part[:64].replace('.', '_')}-{hashlib.sha256(part.encode()).hexdigest()[:16]}"
    return part


def parse_bytes(text: str | int | None) -> int | None:
    """``"50G"`` -> 53687091200: a byte count, with an optional binary unit (K, M, G, T)."""
    if text is None or isinstance(text, int):
        return text
    value = text.strip().upper().removesuffix("B").removesuffix("I")
    unit = value[-1:] if value[-1:] in _UNITS else ""
    return int(float(value.removesuffix(unit)) * _UNITS[unit])


class Cache:
    """Processes can share a cache directory. Remote byte ranges and converted arrays share one LRU byte budget."""

    def __init__(
        self,
        root: str | os.PathLike[str] | None = None,
        *,
        max_bytes: int | str | None = None,
        arrays: bool = True,
        sources: bool = True,
        revalidate: bool = False,
        patience: float = 30.0,
    ) -> None:
        if os.name != "posix" or not hasattr(os, "preadv"):
            raise OSError("tensorferry's cache needs a POSIX system (file locks, positioned reads)")
        self.root = Path(default_cache_dir() if root is None else root).expanduser().resolve()
        (self.root / _LAYOUT).mkdir(parents=True, exist_ok=True)
        self.max_bytes = parse_bytes(max_bytes)
        self.arrays = arrays
        self.sources = sources
        self.revalidate = revalidate
        self.patience = patience
        self._stores: dict[Any, tuple[Any, CachedStore]] = {}
        self._lock = threading.Lock()

    def __repr__(self) -> str:
        return f"Cache({str(self.root)!r})"

    def store(self, store: Store) -> "CachedStore":
        """`store` behind this cache: one :class:`CachedStore` per store, kept for reuse."""
        with self._lock:
            if id(store) not in self._stores:  # holding `store` keeps its id unique
                self._stores[id(store)] = (store, CachedStore(store, self))
            return self._stores[id(store)][1]

    def wrap(self, blob: Blob) -> Blob:
        """`blob`, read through this cache if sources are kept and its store is remote."""
        store = blob.store
        url = getattr(store, "url", None)
        if not self.sources or not url or url.startswith("file:") or isinstance(store, CachedStore):
            return blob
        return Blob(self.store(store), blob.name)

    def rewrite(self, plan: Plan, *, cancel: threading.Event | None = None) -> "tuple[Plan, _Sink | None]":
        """`plan`, reading the arrays this cache holds from it; and a sink for the rest."""
        if not self.arrays:
            return plan, None
        return _derive(self, plan, cancel)

    def adopt(self, url: str | os.PathLike[str] | Blob, path: str | os.PathLike[str], *, link: bool = True) -> Path:
        """The caller guarantees that the bytes match the remote file. With link=True, replace the source file
        atomically if it needs updating. In-place writes also change the cached copy.
        """
        from tensorferry.store import resolve

        blob = url if isinstance(url, Blob) else resolve(url)
        return self.store(blob.store)._adopt(blob.name, Path(path), link=link)

    def flush(self) -> None:
        for entry in list(_LIVE):
            if entry.cache.root == self.root:
                entry.flush()

    def clear(self) -> None:
        """Evicts cached files except those in use. Other processes can share the directory."""
        self.flush()
        with self._lock:
            stores = [cached for _, cached in self._stores.values()]
        for cached in stores:
            cached._forget()
        for folder in self._folders():
            _evict(folder)

    def _folders(self) -> list[Path]:
        """Every entry's folder: wherever a state file is, in this layout."""
        return [p.parent for p in (self.root / _LAYOUT).rglob(_STATE)]

    def _make_room(self, need: int, keep: Path) -> None:
        if self.max_bytes is None:
            return
        found = []
        for folder in self._folders():
            if folder == keep:
                continue
            try:
                used = _data(folder).stat().st_blocks * 512  # sparse: what is actually there
                last = (folder / _STATE).stat().st_mtime
            except FileNotFoundError:
                continue
            found.append((last, used, folder))
        total = sum(used for _, used, _ in found)
        for _, used, folder in sorted(found):
            if total + need <= self.max_bytes:
                break
            if _evict(folder):
                total -= used


def resolve_cache(cache: CacheLike) -> Cache | None:
    """Use the default disk cache unless TENSORFERRY_CACHE or an explicit choice overrides it."""
    if cache is None:
        setting = os.environ.get("TENSORFERRY_CACHE")
        root = "1" if setting is None else setting.strip()
        if not root or root.lower() in ("0", "false", "no", "off"):
            return None
        try:
            if root.lower() in ("1", "true", "yes", "on"):
                root = str(default_cache_dir())
            return _cache_at(_absolute(root), os.environ.get("TENSORFERRY_CACHE_MAX_BYTES"))
        except (OSError, RuntimeError):
            if setting is not None:
                raise
            # Ordinary reads still work without disk-cache support or a writable default directory.
            return None
    if cache is False:
        return None
    if cache is True:
        return _cache_at(_absolute(default_cache_dir()))
    if isinstance(cache, Cache):
        return cache
    if isinstance(cache, (str, os.PathLike)):
        return _cache_at(_absolute(cache))
    raise TypeError(f"cache= takes a Cache, a directory, a bool or None, not {cache!r}")


def _absolute(path: str | os.PathLike[str]) -> str:
    return str(Path(path).expanduser().resolve())


@functools.cache
def _cache_at(root: str, limit: str | None = None) -> Cache:
    return Cache(root, max_bytes=limit)


class CachedStore:
    def __init__(
        self,
        store: StoreLike | str | os.PathLike[str],
        cache: Cache | str | os.PathLike[str],
        *,
        namespace: str | None = None,
    ) -> None:
        if isinstance(store, (str, os.PathLike)):
            text = os.fspath(store)
            remote = "://" in text and not text.startswith("file://")
            store = ObjectStore(text) if remote else LocalStore(text.removeprefix("file://"))
        self.store = as_store(store)
        self.cache = cache if isinstance(cache, Cache) else Cache(cache)
        namespace = namespace or getattr(self.store, "url", None)
        if not namespace:
            raise TypeError(f"{self.store!r} has no url to key the cache on; pass namespace=")
        self.namespace: str = namespace
        self._entries: dict[str, _Entry | None] = {}
        self._opening: dict[str, threading.Lock] = {}
        self._lock = threading.Lock()
        self._warned = False
        self._write = True  # False in the read-only view

    def __repr__(self) -> str:
        return f"CachedStore({self.store!r}, {self.cache!r}{'' if self._write else ', read-only'})"

    @property
    def url(self) -> str:
        return self.namespace

    @functools.cached_property
    def readonly(self) -> "CachedStore":
        """This store, reading what is cached but adding nothing to it."""
        view = copy.copy(self)
        view._write = False
        return view

    # --- the Store protocol ---------------------------------------------------

    def size(self, name: str) -> int:
        return self.stat(name)[0]

    def stat(self, name: str) -> tuple[int, str | None]:
        entry = self._entry(name)
        return _stat(self.store, name) if entry is None else (entry.size, entry.version)

    def offers(self, name: str, method: str) -> bool:
        entry = self._entry(name)
        if entry is None:
            return Blob(self.store, name).can(method)
        if method in ("map", "fetch_into"):
            return entry.complete
        return method == "fetch_tail"

    def fetch(self, name: str, start: int, stop: int) -> Buffer:
        entry = self._entry(name)
        if entry is None:
            return self.store.fetch(name, start, stop)
        stop = min(stop, entry.size)
        if stop <= start:
            return b""
        if entry.covers(start, stop):
            return entry.read(start, stop)
        return entry.fill(start, stop, lambda a, b: self.store.fetch(name, a, b), write=self._write)

    def fetch_into(self, name: str, start: int, out: memoryview) -> None:
        entry = self._entry(name)
        if entry is not None and entry.covers(start, start + out.nbytes):
            entry.read_into(start, out)
        elif entry is None and Blob(self.store, name).can("fetch_into"):
            getattr(self.store, "fetch_into")(name, start, out)  # noqa: B009
        else:
            data = np.frombuffer(self.fetch(name, start, start + out.nbytes), np.uint8)
            if data.size != out.nbytes:
                raise EOFError(f"{name}: wanted {out.nbytes} bytes at {start}, got {data.size}")
            np.frombuffer(out.cast("B"), np.uint8)[...] = data

    def fetch_tail(self, name: str, length: int) -> tuple[Buffer, int]:
        entry = self._entry(name)
        if entry is None:
            return Blob(self.store, name).tail(length)
        return self.fetch(name, max(0, entry.size - length), entry.size), entry.size

    def _remote_bytes(self, name: str, start: int, stop: int) -> int:
        inner = getattr(self.store, "_remote_bytes", None)
        if inner is None:
            return 0
        # Use the ranges we already know about, with no I/O to make an estimate.
        with self._lock:
            entry = self._entries.get(name)
        if entry is not None:
            with entry.lock:
                if not entry.replaced:
                    return sum(inner(name, a, b) for a, b in entry.readable.gaps(start, min(stop, entry.size)))
        return inner(name, start, stop)

    def map(self, name: str) -> mmap.mmap:
        entry = self._entry(name)
        if entry is None:
            return getattr(self.store, "map")(name)  # noqa: B009
        if not entry.complete:
            raise ValueError(f"{name} is not cached in full (did it change while loading?)")
        return mmap.mmap(entry.fd, 0, access=mmap.ACCESS_COPY)

    def flush(self) -> None:
        with self._lock:
            entries = [e for e in self._entries.values() if e is not None]
        for entry in entries:
            entry.flush()

    # --- entries --------------------------------------------------------------

    def _entry(self, name: str) -> "_Entry | None":
        """The file's local copy, opened (and with `revalidate`, checked) on first access."""
        local_path = getattr(self.store, "_local_path", None)
        if local_path is not None and local_path(name) is not None:
            return None
        with self._lock:
            if self._known(name):
                return self._entries[name]
            opening = self._opening.setdefault(name, threading.Lock())
        with opening:  # one check per file at a time, not one per reading thread
            with self._lock:
                if self._known(name):
                    return self._entries[name]
            entry = self._open(name)
            with self._lock:
                self._entries[name] = entry
            return entry

    def _known(self, name: str) -> bool:
        """Whether `name` was opened already, and its copy still stands (not evicted or replaced elsewhere)."""
        if name not in self._entries:
            return False
        entry = self._entries[name]
        return entry is None or not entry.replaced

    def _forget(self, name: str | None = None) -> None:
        with self._lock:
            if name is None:
                self._entries.clear()
            else:
                self._entries.pop(name, None)

    def _adopt(self, name: str, path: Path, *, link: bool) -> Path:
        size, version = _stat(self.store, name)
        if version is None and self.cache.revalidate:
            raise ValueError(f"{self.store!r} reports no version for {name}, so a revalidating Cache cannot keep it")
        if path.stat().st_size != size:
            raise ValueError(f"{path} is {path.stat().st_size} bytes, but {self.namespace}/{name} is {size}")
        folder = self.cache.root / _LAYOUT / _place(self.namespace, name)
        _Entry.adopt(self.cache, self.namespace, name, folder, size, version, path, link=link)
        self._forget(name)  # opened afresh next time
        return folder

    def _open(self, name: str) -> "_Entry | None":
        cache = self.cache
        folder = cache.root / _LAYOUT / _place(self.namespace, name)
        if not cache.revalidate:
            trusted = _Entry.existing(cache, self.namespace, name, folder)
            if trusted is not None:
                return trusted
        try:
            size, version = _stat(self.store, name)
        except Exception:
            # A URL may allow range reads but deny the metadata request needed to cache them.
            return None
        if version is None and cache.revalidate:
            if not self._warned:
                self._warned = True
                warnings.warn(
                    f"tensorferry: {self.store!r} reports no file versions, so its files are "
                    "not cached by a revalidating Cache",
                    RuntimeWarning,
                    stacklevel=4,
                )
            return None
        if size == 0 or (cache.max_bytes is not None and size > cache.max_bytes):
            return None
        try:
            return _Entry.create(cache, self.namespace, name, folder, size, version)
        except OSError as exc:
            warnings.warn(f"tensorferry: not caching {name}: {exc}", RuntimeWarning, stacklevel=4)
            return None


class _Pinned:
    """A cached file read through its entry's descriptor, so evicting it mid-load is harmless."""

    def __init__(self, entry: "_Entry") -> None:
        self.entry = entry

    def __repr__(self) -> str:
        return f"cached arrays {self.entry.folder.name}"

    def size(self, name: str) -> int:
        return self.entry.size

    def fetch(self, name: str, start: int, stop: int) -> Buffer:
        return self.entry.read(start, min(stop, self.entry.size))

    def fetch_into(self, name: str, start: int, out: memoryview) -> None:
        self.entry.read_into(start, out)

    def map(self, name: str) -> mmap.mmap:
        return mmap.mmap(self.entry.fd, 0, access=mmap.ACCESS_COPY)


# --- the array layer -----------------------------------------------------------


class _Sink:
    """Writes each array a plan's cached file is missing, as the loader finishes it."""

    def __init__(self, entry: "_Entry", starts: dict[int, int], claimed: bool) -> None:
        self.entry = entry
        self.starts = starts  # id(fill) -> where its bytes go
        self.claimed = claimed

    def __call__(self, fill: Fill, buffer: np.ndarray) -> None:
        start = self.starts.get(id(fill))
        if start is not None:
            self.entry.write(start, buffer.reshape(-1).view(np.uint8))

    def close(self) -> None:
        if self.claimed:
            self.claimed = False
            self.entry._release()


def _derive(cache: Cache, plan: Plan, cancel: threading.Event | None) -> tuple[Plan, _Sink | None]:
    candidates = [fill for fill in plan.fills if _derivable(fill)]
    if not candidates:
        return plan, None
    blobs: dict[tuple[int, str], Blob] = {}
    for fill in candidates:
        for part in fill.parts:
            blob = _blob(part)
            blobs.setdefault((id(blob.store), blob.name), blob)
    with DaemonPool(min(8, len(blobs))) as pool:
        found = pool.map(functools.partial(_identify, cache), list(blobs.values()), cancel=cancel)
    ids = dict(zip(blobs, found, strict=True))
    fills = [f for f in candidates if all(ids[_blob_key(p)] is not None for p in f.parts)]
    names = [f.name for f in fills]
    if not fills or len(set(names)) < len(names) or any(_reserved(n) for n in names):
        return plan, None
    described = [_describe(fill, ids) for fill in fills]
    key = hashlib.sha256(json.dumps([_FORMAT, described]).encode()).hexdigest()
    head, spans, size = _layout(fills, key)
    # Beside the sources: in the deepest folder that holds all of them.
    files = [_place(url, name).parent for url, name, _ in (i for i in ids.values() if i is not None)]
    folder = cache.root / _LAYOUT / os.path.commonpath(files) / f"{_ARRAYS_PREFIX}{key[:16]}"
    if cache.max_bytes is not None and size > cache.max_bytes:
        return plan, None
    try:
        entry = _Entry.create(cache, _ARRAYS, key, folder, size, key)
    except OSError as exc:
        warnings.warn(f"tensorferry: not caching arrays: {exc}", RuntimeWarning, stacklevel=3)
        return plan, None
    if not entry.covers(0, len(head)):
        entry.write(0, head)
    # Another process making these arrays: wait for them, rather than read their sources too.
    claimed = entry._await(0, size, cancel=cancel)
    span_of = {id(fill): span for fill, span in zip(fills, spans, strict=True)}
    pinned = Blob(_Pinned(entry), _data(folder).name)
    out: list[Fill] = []
    starts: dict[int, int] = {}
    for fill in plan.fills:
        span = span_of.get(id(fill))
        if span is None:
            out.append(fill)
        elif entry.covers(*span):
            target = fill.target
            tensor = Tensor(fill.name, target.shape, target.dtype, pinned, *span)
            out.append(dataclasses.replace(fill, parts=(Part(fill.name, (), tensor),)))
        else:
            parts = tuple(dataclasses.replace(p, tensor=_past_cache(p.tensor)) for p in fill.parts)
            missing = dataclasses.replace(fill, parts=parts)
            starts[id(missing)] = span[0]
            out.append(missing)
    rewritten = Plan(tuple(out), plan.index)
    if not starts:
        if claimed:
            entry._release()
        return rewritten, None
    return rewritten, _Sink(entry, starts, claimed)


def _derivable(fill: Fill) -> bool:
    if not fill.parts or fill.target.dtype not in _CODES:
        return False
    changed = False
    for part in fill.parts:
        t = part.tensor
        if t is None or t.blob is None:  # in memory already
            return False
        changed |= t.dtype != fill.target.dtype or t.codec != "raw" or t.fortran
    return changed


def _blob(part: Part) -> Blob:
    assert part.tensor is not None
    assert part.tensor.blob is not None
    return part.tensor.blob


def _blob_key(part: Part) -> tuple[int, str]:
    blob = _blob(part)
    return id(blob.store), blob.name


def _identify(cache: Cache, blob: Blob) -> list[Any] | None:
    url = getattr(blob.store, "url", None)
    if not url:
        return None
    try:
        version = _stat(blob.store, blob.name)[1]
    except Exception:  # the store cannot be reached: the arrays are just not cached
        return None
    if version is None and cache.revalidate:
        return None
    return [url, blob.name, version]


def _describe(fill: Fill, ids: dict[tuple[int, str], list[Any] | None]) -> list[Any]:
    target = fill.target
    parts = []
    for part in fill.parts:
        t = part.tensor
        assert t is not None
        parts.append(
            [
                ids[_blob_key(part)],
                t.key,
                list(t.shape),
                _dtype_id(t.dtype),
                t.start,
                t.stop,
                t.codec,
                t.skip,
                t.fortran,
                t.crc32,
                repr(part.at),
            ]
        )
    return [fill.name, list(target.shape), _dtype_id(target.dtype), parts]


def _dtype_id(dtype: np.dtype) -> str:
    # ml_dtypes' types share `str`s ("<V2" is bfloat16 and more), so the name too.
    return f"{dtype.name}{dtype.str}"


def _reserved(name: str) -> bool:
    return name == "__metadata__" or name.startswith("__pad.")


def _layout(fills: list[Fill], key: str) -> tuple[bytes, list[tuple[int, int]], int]:
    """A safetensors file holding `fills`, each 64-byte aligned: its header, spans and size."""
    header: dict[str, Any] = {"__metadata__": {"format": _FORMAT, "key": key}}
    offsets, at = [], 0
    for fill in fills:
        if pad := -at % _ALIGN:
            header[f"__pad.{len(header)}"] = {
                "dtype": "U8",
                "shape": [pad],
                "data_offsets": [at, at + pad],
            }
            at += pad
        header[fill.name] = {
            "dtype": _CODES[fill.target.dtype],
            "shape": list(fill.target.shape),
            "data_offsets": [at, at + fill.nbytes],
        }
        offsets.append(at)
        at += fill.nbytes
    text = json.dumps(header).encode()
    text += b" " * (-(8 + len(text)) % _ALIGN)
    head = len(text).to_bytes(8, "little") + text
    base = len(head)
    spans = [(base + o, base + o + f.nbytes) for o, f in zip(offsets, fills, strict=True)]
    return head, spans, base + at


def _past_cache(tensor: Tensor | None) -> Tensor | None:
    """`tensor`, read without adding its bytes to the source layer."""
    if tensor is None or tensor.blob is None or not isinstance(tensor.blob.store, CachedStore):
        return tensor
    return dataclasses.replace(tensor, blob=Blob(tensor.blob.store.readonly, tensor.blob.name))


class _Entry:
    """One file's local copy: its data, which of its ranges are there, and who is filling it."""

    def __init__(
        self,
        cache: Cache,
        namespace: str,
        name: str,
        folder: Path,
        size: int,
        version: str | None,
        fd: int,
        generation: str,
        ranges: Iterable[Iterable[int]],
    ) -> None:
        self.cache = cache
        self.namespace = namespace
        self.name = name
        self.folder = folder
        self.size = size
        self.version = version
        self.fd = fd
        self.generation = generation
        self.readable = _Ranges(ranges)
        self.lock = threading.Lock()
        self.fill_fd = os.open(folder / "fill.lock", os.O_RDWR | os.O_CREAT, 0o644)
        # Closed once nothing uses the entry, since a read or a mapping may outlive its
        # replacement -- but left open at exit, for the final flush to use.
        weakref.finalize(self, _close, fd, self.fill_fd).atexit = False
        self.filling = 0
        self.fill_held = False
        self.last_fill = 0.0
        self.dirty = False
        self.syncing = False
        self.flushing = threading.Lock()
        self.broken = False  # nothing more is written to this copy
        self.replaced = False  # ...because another process evicted or replaced it
        self.impatient = False
        self.progress = time.monotonic()
        self.refreshed = 0.0
        _LIVE.add(self)

    @classmethod
    def _reopen(
        cls, cache: Cache, namespace: str, name: str, folder: Path, version: tuple[int, str | None] | None = None
    ) -> "_Entry | None":
        """The copy of this very file on disk -- of this `(size, version)`, if given -- or None."""
        state = _read_state(folder)
        if (
            not _owned_by(state, namespace, name)
            or "generation" not in state
            or version not in (None, (state["size"], state["version"]))
        ):
            return None
        fd = _open_data(folder, state)
        if fd is None:
            return None
        return cls(
            cache, namespace, name, folder, state["size"], state["version"], fd, state["generation"], state["ranges"]
        )

    @classmethod
    def existing(cls, cache: Cache, namespace: str, name: str, folder: Path) -> "_Entry | None":
        """The copy of this very file on disk, whatever its version, or None."""
        try:
            with _FileLock(folder):
                return cls._reopen(cache, namespace, name, folder)
        except OSError:
            return None

    @classmethod
    def create(cls, cache: Cache, namespace: str, name: str, folder: Path, size: int, version: str | None) -> "_Entry":
        """The copy of this version: the one on disk, or else a new, empty one."""
        folder.mkdir(parents=True, exist_ok=True)
        with _FileLock(folder):
            if entry := cls._reopen(cache, namespace, name, folder, (size, version)):
                entry.touch()
                return entry
            # Absent, stale or damaged: start afresh. A process still using the
            # old copy keeps its own descriptor, and notices when it next publishes.
            _reset(cache, folder, size)
            fd = os.open(_data(folder), os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o644)
            generation = uuid.uuid4().hex
            try:
                os.ftruncate(fd, size)  # sparse: disk is used as ranges arrive
                _write_state(folder, _state(namespace, name, size, version, generation, []))
            except BaseException:
                os.close(fd)
                raise
        return cls(cache, namespace, name, folder, size, version, fd, generation, [])

    @staticmethod
    def adopt(
        cache: Cache, namespace: str, name: str, folder: Path, size: int, version: str | None, path: Path, *, link: bool
    ) -> None:
        """Make `path` the complete copy in `folder`: hard-linked where it can be, else copied."""
        folder.mkdir(parents=True, exist_ok=True)
        with _FileLock(folder):
            _reset(cache, folder, size)
            data = _data(folder)
            try:
                if link:
                    os.link(path, data)
            except OSError:  # across file systems, say
                link = False
            if not link:
                shutil.copyfile(path, data)
                with data.open("rb+") as handle:
                    os.fsync(handle.fileno())  # a range counts only once it is on disk
            _write_state(folder, _state(namespace, name, size, version, uuid.uuid4().hex, [[0, size]] if size else []))

    @property
    def complete(self) -> bool:
        return self.covers(0, self.size)

    def covers(self, start: int, stop: int) -> bool:
        with self.lock:
            return self.readable.covers(start, stop)

    def read(self, start: int, stop: int) -> np.ndarray:
        out = np.empty(stop - start, np.uint8)
        self.read_into(start, memoryview(out))
        return out

    def read_into(self, start: int, out: memoryview) -> None:
        out = out.cast("B")
        done = 0
        while done < len(out):
            n = os.preadv(self.fd, [out[done:]], start + done)
            if n == 0:
                raise EOFError(f"{_data(self.folder)}: ends before {start + done}")
            done += n

    def touch(self) -> None:
        """Mark the copy used now, for eviction's sake."""
        with contextlib.suppress(OSError):
            os.utime(self.folder / _STATE)

    # --- filling --------------------------------------------------------------

    def fill(self, start: int, stop: int, fetch: Callable[[int, int], Buffer], *, write: bool = True) -> Buffer:
        claimed = self._await(start, stop) if write else False
        try:
            with self.lock:
                gaps = self.readable.gaps(start, stop)
            if gaps == [(start, stop)]:  # nothing here yet: no need to splice
                data = _exact(fetch(start, stop), start, stop, self.name)
                if write:
                    self.write(start, data)
                return data
            out = np.empty(stop - start, np.uint8)
            at = start
            for gap_start, gap_stop in gaps:
                if at < gap_start:
                    self.read_into(at, memoryview(out[at - start : gap_start - start]))
                data = _exact(fetch(gap_start, gap_stop), gap_start, gap_stop, self.name)
                out[gap_start - start : gap_stop - start] = np.frombuffer(data, np.uint8)
                if write:
                    self.write(gap_start, data)
                at = gap_stop
            if at < stop:
                self.read_into(at, memoryview(out[at - start :]))
            return out
        finally:
            if claimed:
                self._release()

    def _await(self, start: int, stop: int, *, cancel: threading.Event | None = None) -> bool:
        """Claim the download, or wait while another process has it; whether this one claimed it."""
        since = time.monotonic()
        while not self.impatient:
            check_cancel(cancel)
            if self._claim():
                return True
            self._refresh()
            if self.covers(start, stop):
                return False
            if time.monotonic() - max(since, self.progress) > self.cache.patience:
                self.impatient = True
                break
            time.sleep(TICK)
        return False

    def _claim(self) -> bool:
        with self.lock:
            taken = not self.fill_held
            if taken:
                if not _flock(self.fill_fd, wait=False):
                    return False
                self.fill_held = True
            self.filling += 1
        if taken:  # whoever had it may have published since we last looked
            self._refresh(force=True)
        return True

    def _release(self) -> None:
        with self.lock:
            self.filling -= 1
            self.last_fill = time.monotonic()
            idle = self.filling == 0
        if idle:  # kept a moment, so a load's next read does not have to compete for it
            timer = threading.Timer(_FILL_LINGER, self._release_if_idle)
            timer.daemon = True
            timer.start()

    def _release_if_idle(self) -> None:
        with self.lock:
            idle = time.monotonic() - self.last_fill >= _FILL_LINGER * 0.9
            if not (self.fill_held and self.filling == 0 and idle):
                return
        # Published first: a process waiting for these ranges must not fetch them itself.
        self.flush()
        with self.lock:
            if self.fill_held and self.filling == 0:
                _unflock(self.fill_fd)
                self.fill_held = False

    def _refresh(self, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self.refreshed < TICK:
            return
        self.refreshed = now
        state = _read_state(self.folder)
        if not self._ours(state):
            self.impatient = True  # replaced: no one is filling this copy
            self.stop(None, replaced=True)
            return
        with self.lock:
            before = self.readable.total
            self.readable.update(_Ranges(state["ranges"]))
            if self.readable.total > before:
                self.progress = now

    def write(self, start: int, data: Buffer) -> None:
        if self.broken:
            return
        view = memoryview(data).cast("B")
        try:
            done = 0
            while done < len(view):
                done += os.pwrite(self.fd, view[done:], start + done)
        except OSError as exc:
            self.stop(f"writing it failed ({exc})")
            return
        with self.lock:
            self.readable.add(start, start + len(view))
            self.dirty = True
            start_syncer = not self.syncing
            self.syncing = True
        if start_syncer:
            threading.Thread(target=self._sync_loop, name="tensorferry-cache", daemon=True).start()

    def _sync_loop(self) -> None:
        while True:
            time.sleep(_SYNC_INTERVAL)
            self.flush()
            with self.lock:
                if not self.dirty or self.broken:
                    self.syncing = False
                    return

    def flush(self) -> None:
        with self.flushing:
            with self.lock:
                if not self.dirty or self.broken:
                    return
                written = _Ranges()
                written.update(self.readable)  # taken before the flush, so all of it is flushed
                self.dirty = False
            try:
                getattr(os, "fdatasync", os.fsync)(self.fd)
                with _FileLock(self.folder):
                    state = _read_state(self.folder)
                    if not self._ours(state):
                        self.stop(None, replaced=True)
                        return
                    merged = _Ranges(state["ranges"])
                    merged.update(written)
                    state["ranges"] = merged.spans()
                    _write_state(self.folder, state)
            except OSError as exc:
                self.stop(f"recording it failed ({exc})")
                return
            with self.lock:
                self.readable.update(merged)

    def _ours(self, state: dict[str, Any] | None) -> TypeGuard[dict[str, Any]]:
        return (
            _owned_by(state, self.namespace, self.name)
            and state.get("generation") == self.generation
            and (state.get("size"), state.get("version")) == (self.size, self.version)
        )

    def stop(self, reason: str | None, *, replaced: bool = False) -> None:
        """Stop writing this copy: what it holds stays readable, the rest comes from the store."""
        with self.lock:
            self.replaced |= replaced
            if self.broken:
                return
            self.broken = True
        if reason is not None:
            warnings.warn(f"tensorferry: not caching {self.name}: {reason}", RuntimeWarning, stacklevel=3)


class _Ranges:
    """Disjoint, sorted, half-open byte ranges."""

    __slots__ = ("starts", "stops")

    def __init__(self, spans: Iterable[Iterable[int]] = ()) -> None:
        self.starts: list[int] = []
        self.stops: list[int] = []
        for start, stop in spans:
            self.add(start, stop)

    def add(self, start: int, stop: int) -> None:
        if stop <= start:
            return
        # Every range that overlaps or touches [start, stop) merges into it.
        lo = bisect.bisect_left(self.stops, start)
        hi = bisect.bisect_right(self.starts, stop)
        if lo < hi:
            start = min(start, self.starts[lo])
            stop = max(stop, self.stops[hi - 1])
        self.starts[lo:hi] = [start]
        self.stops[lo:hi] = [stop]

    def update(self, other: "_Ranges") -> None:
        for start, stop in zip(other.starts, other.stops, strict=True):
            self.add(start, stop)

    def gaps(self, start: int, stop: int) -> list[tuple[int, int]]:
        out, at = [], start
        i = bisect.bisect_right(self.stops, start)  # the first range ending after `start`
        while at < stop and i < len(self.starts) and self.starts[i] < stop:
            if self.starts[i] > at:
                out.append((at, self.starts[i]))
            at = max(at, self.stops[i])
            i += 1
        if at < stop:
            out.append((at, stop))
        return out

    def covers(self, start: int, stop: int) -> bool:
        if stop <= start:
            return True
        i = bisect.bisect_right(self.starts, start) - 1
        return i >= 0 and self.stops[i] >= stop

    @property
    def total(self) -> int:
        return sum(stop - start for start, stop in zip(self.starts, self.stops, strict=True))

    def spans(self) -> list[list[int]]:
        return [[start, stop] for start, stop in zip(self.starts, self.stops, strict=True)]


class _FileLock:
    """An exclusive lock on a copy's folder, between processes and threads alike."""

    def __init__(self, folder: Path, *, wait: bool = True) -> None:
        self.path = folder / "lock"
        self.wait = wait
        self.fd = -1

    def __enter__(self) -> "_FileLock":
        self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            if not _flock(self.fd, wait=self.wait):
                raise BlockingIOError(f"{self.path} is locked")
        except BaseException:
            os.close(self.fd)
            raise
        return self

    def __exit__(self, *_: object) -> None:
        os.close(self.fd)  # closing releases the lock


def _exact(data: Buffer, start: int, stop: int, name: str) -> Buffer:
    n = memoryview(data).nbytes
    if n != stop - start:
        raise EOFError(f"{name}: wanted bytes [{start}, {stop}), got {n}: did the file change?")
    return data


def _stat(store: Store, name: str) -> tuple[int, str | None]:
    method = getattr(store, "stat", None)
    if method is not None:
        size, version = method(name)
        return int(size), version
    return int(store.size(name)), None


def _owned_by(state: dict[str, Any] | None, namespace: str, name: str) -> TypeGuard[dict[str, Any]]:
    return state is not None and (state.get("namespace"), state.get("name")) == (namespace, name)


def _read_state(folder: Path) -> dict[str, Any] | None:
    try:
        return json.loads((folder / _STATE).read_text())
    except (OSError, ValueError):
        return None


def _write_state(folder: Path, state: dict[str, Any]) -> None:
    temporary = folder / f"{_STATE}.{os.getpid()}.{threading.get_ident()}"
    temporary.write_text(json.dumps(state))
    temporary.replace(folder / _STATE)


def _state(
    namespace: str, name: str, size: int, version: str | None, generation: str, ranges: list[list[int]]
) -> dict[str, Any]:
    return {
        "namespace": namespace,
        "name": name,
        "size": size,
        "version": version,
        "generation": generation,
        "ranges": ranges,
    }


def _reset(cache: Cache, folder: Path, size: int) -> None:
    """Delete `folder`'s copy, and make room for one of `size` bytes. Call it holding the lock."""
    for path in (folder / _STATE, _data(folder)):
        path.unlink(missing_ok=True)
    cache._make_room(size, keep=folder)


def _open_data(folder: Path, state: dict[str, Any]) -> int | None:
    """The data file `state` describes; None if it is missing or not that size."""
    complete = _Ranges(state["ranges"]).covers(0, state["size"])
    try:
        fd = os.open(_data(folder), os.O_RDONLY if complete else os.O_RDWR)
    except FileNotFoundError:
        return None
    except PermissionError:  # a read-only file, say an adopted one: fine while nothing is missing
        fd = os.open(_data(folder), os.O_RDONLY)
    if os.fstat(fd).st_size != state.get("size"):
        os.close(fd)
        return None
    return fd


def _evict(folder: Path) -> bool:
    """Delete one cached copy, unless another process holds its lock right now."""
    try:
        with _FileLock(folder, wait=False):
            for path in (folder / _STATE, _data(folder)):
                path.unlink(missing_ok=True)
    except OSError:  # locked by another process (BlockingIOError), or gone
        return False
    return True


def _flock(fd: int, *, wait: bool = True) -> bool:
    """Lock `fd` exclusively; False if another holds it and `wait` is off."""
    import fcntl  # POSIX only, as Cache checks

    try:
        fcntl.flock(fd, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
    except BlockingIOError:
        return False
    return True


def _unflock(fd: int) -> None:
    import fcntl

    fcntl.flock(fd, fcntl.LOCK_UN)


def _close(*fds: int) -> None:
    for fd in fds:
        with contextlib.suppress(OSError):
            os.close(fd)


# Every open copy, so that what was written is flushed and recorded at exit.
_LIVE: "weakref.WeakSet[_Entry]" = weakref.WeakSet()


@atexit.register
def _flush_all() -> None:
    for entry in list(_LIVE):
        with contextlib.suppress(Exception):  # nothing to report to at exit
            entry.flush()
