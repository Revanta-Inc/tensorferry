import contextlib
import ctypes
import queue
import sys
import threading
import zlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import numpy as np

from tensorferry._pool import TICK, DaemonPool, check_cancel
from tensorferry.backend import Backend
from tensorferry.formats import FormatError
from tensorferry.plan import Fill, Plan
from tensorferry.progress import _download
from tensorferry.store import Blob

__all__ = ["Loader", "Sink", "StreamingLoader"]


def _load_malloc_trim() -> Callable[[int], int] | None:
    if sys.platform != "linux":
        return None
    with contextlib.suppress(OSError, AttributeError):
        fn = ctypes.CDLL("libc.so.6").malloc_trim
        fn.argtypes = (ctypes.c_size_t,)
        fn.restype = ctypes.c_int
        return fn
    return None


_MALLOC_TRIM = _load_malloc_trim()


# Takes each fill's finished host buffer, before the backend does.
type Sink = Callable[[Fill, np.ndarray], None]


class Loader(Protocol):
    """Yield each fill once with its finished backend array, in any order."""

    def __call__(
        self, plan: Plan, backend: Backend, *, cancel: threading.Event | None = None
    ) -> Iterator[tuple[Fill, Any]]: ...


@dataclass(frozen=True, slots=True)
class StreamingLoader:
    """Coalesce file-ordered tensors into concurrent reads and overlap device transfers."""

    workers: int = 16
    chunk_bytes: int = 32 << 20
    staging_bytes: int = 512 << 20
    gap_bytes: int = 1 << 20
    map_local: bool = True

    def __call__(
        self,
        plan: Plan,
        backend: Backend,
        *,
        cancel: threading.Event | None = None,
        sink: Sink | None = None,
    ) -> Iterator[tuple[Fill, Any]]:
        return _Run(self, plan, backend, cancel, sink).results()


class _FillState:
    __slots__ = ("batch", "buffer", "fill", "pending")

    def __init__(self, fill: Fill) -> None:
        self.fill = fill
        self.pending = len(fill.parts)
        self.buffer: np.ndarray | None = None
        self.batch: _Batch | None = None


class _Batch:
    __slots__ = ("fills", "pending")

    def __init__(self, fills: list[_FillState]) -> None:
        self.fills = fills
        self.pending = len(fills)


class _PartState:
    __slots__ = ("at", "direct", "landing", "needs_temporary", "owner", "pending", "tensor")

    def __init__(self, owner: _FillState, index: int) -> None:
        part = owner.fill.parts[index]
        target = owner.fill.target
        assert part.tensor is not None, "plans hold resolved parts"
        self.owner = owner
        self.tensor = part.tensor
        self.at = (*part.at, Ellipsis)
        self.pending = part.tensor.nbytes
        # Bytes can land straight in the array's buffer when they need no
        # conversion and their destination is one contiguous run of it.
        self.direct = (
            part.tensor.array is None
            and not part.tensor.fortran
            and part.tensor.dtype == target.dtype
            and _contiguous(target.shape, part.at)
        )
        # Otherwise they land in a temporary and are converted from there.
        self.needs_temporary = not self.direct and part.tensor.array is None
        self.landing: np.ndarray | None = None  # flat uint8: a view of the buffer, or a temporary


@dataclass(slots=True)
class _Task:
    kind: Literal["read", "decode", "copy", "map"]
    parts: list[_PartState]
    blob: Blob | None = None
    start: int = 0
    stop: int = 0
    # (part, offset in its landing, offset in the file, length)
    pieces: list[tuple[_PartState, int, int, int]] = field(default_factory=list)


class _Run:
    def __init__(
        self,
        cfg: StreamingLoader,
        plan: Plan,
        backend: Backend,
        cancel: threading.Event | None,
        sink: Sink | None = None,
    ) -> None:
        self.cfg = cfg
        self.backend = backend
        self.sink = sink
        self.cancel = cancel or threading.Event()
        self.fills = [_FillState(fill) for fill in plan.fills]
        self.parts = [_PartState(fs, i) for fs in self.fills for i in range(len(fs.fill.parts))]
        self.cond = threading.Condition()
        self.allocated = 0
        self.inflight = 0
        self.error: BaseException | None = None
        self.stopped = False
        self.done: queue.SimpleQueue[tuple[Fill, Any] | None] = queue.SimpleQueue()
        self._shared: set[tuple[int, str, int]] = set()

    def results(self) -> Iterator[tuple[Fill, Any]]:
        tasks = self._tasks()
        if (download := _download.get()) is not None:
            download.estimate(self._estimate_download_bytes(tasks))
        remaining = len(self.fills)
        pool = DaemonPool(self.cfg.workers)
        completed = False
        try:
            for fs in self.fills:
                if not fs.fill.parts:  # nothing to read: a zero-size array
                    self.allocated += fs.fill.nbytes
                    fs.buffer = self._host_buffer(fs.fill)
                    self._place_all([fs])
            for task in tasks:
                self._check_cancel()
                self._admit(task)
                pool.submit(self._execute, task)
                while (item := self._poll(block=False)) is not None:
                    remaining -= 1
                    yield item
            while remaining:
                item = self._poll(block=True)
                assert item is not None
                remaining -= 1
                yield item
            completed = True
        finally:
            self.stopped = True
            # Queued reads never start. After a failure or cancellation, reads
            # already running are left to finish on their own: waiting for one
            # stuck on a stalled connection would hang the caller.
            pool.shutdown(wait=completed, cancel_futures=True)
            # After a failure or an early close, drop every staging buffer now,
            # rather than whenever the last reference to this run goes away.
            for fs in self.fills:
                fs.buffer = None
            for ps in self.parts:
                ps.landing = None
            if _MALLOC_TRIM is not None:
                _MALLOC_TRIM(0)

    # --- scheduling -----------------------------------------------------------

    def _estimate_download_bytes(self, tasks: list[_Task]) -> int:
        nbytes = 0
        for task in tasks:
            if task.kind == "read":
                assert task.blob is not None
                nbytes += task.blob._remote_bytes(task.start, task.stop)
            elif task.kind == "decode":
                tensor = task.parts[0].tensor
                assert tensor.blob is not None
                nbytes += tensor.blob._remote_bytes(tensor.start, tensor.stop)
        return nbytes

    def _tasks(self) -> list[_Task]:
        """Every read, in file order; in-memory copies and deflated members first."""
        copies: list[_Task] = []
        decodes: list[_Task] = []
        maps: dict[tuple[int, str], _Task] = {}
        by_file: dict[tuple[int, str], list[_PartState]] = {}
        # A stored tensor read by several parts must not be mapped: its views
        # would share one writable mapping, so writing one array would change
        # the others. Tied arrays are one request, hence one part.
        readers: dict[tuple[int, str, int], int] = {}
        for ps in self.parts:
            if ps.tensor.blob is not None:
                key = (id(ps.tensor.blob.store), ps.tensor.blob.name, ps.tensor.start)
                readers[key] = readers.get(key, 0) + 1
        self._shared = {key for key, count in readers.items() if count > 1}
        for ps in self.parts:
            t = ps.tensor
            if self._mappable(ps):
                assert t.blob is not None
                key = (id(t.blob.store), t.blob.name)
                maps.setdefault(key, _Task("map", [], t.blob)).parts.append(ps)
            elif t.array is not None or t.nbytes == 0:
                copies.append(_Task("copy", [ps]))
            elif t.codec == "deflate":
                decodes.append(_Task("decode", [ps]))
            else:
                assert t.blob is not None
                by_file.setdefault((id(t.blob.store), t.blob.name), []).append(ps)
        chunk, gap = self.cfg.chunk_bytes, self.cfg.gap_bytes
        reads: list[_Task] = []
        for group in by_file.values():
            group.sort(key=lambda ps: ps.tensor.start)
            current: _Task | None = None
            for ps in group:
                t, offset = ps.tensor, 0
                while offset < t.nbytes:
                    start = t.start + offset
                    # A piece joins the open read only if it lies inside what that
                    # read fetches: a tensor loaded twice starts over at its own
                    # offset, before the read its first copy left open.
                    if (
                        current is not None
                        and current.start <= start < current.start + chunk
                        and start - current.stop <= gap
                    ):
                        n = min(t.nbytes - offset, current.start + chunk - start)
                    else:
                        current = _Task("read", [], t.blob, start, start)
                        reads.append(current)
                        n = min(t.nbytes - offset, chunk)
                    current.pieces.append((ps, offset, start, n))
                    if not current.parts or current.parts[-1] is not ps:
                        current.parts.append(ps)
                    current.stop = max(current.stop, start + n)
                    offset += n
        self._batch(copies + decodes, reads)
        return [*maps.values(), *copies, *decodes, *reads]

    def _mappable(self, ps: _PartState) -> bool:
        """Whether `ps` can be a view of the memory-mapped file instead of a copy."""
        t, fill = ps.tensor, ps.owner.fill
        accepts = getattr(self.backend, "accepts_mapped", None)
        return (
            self.cfg.map_local
            and accepts is not None
            and len(fill.parts) == 1
            and ps.direct
            and t.codec == "raw"
            and t.crc32 is None
            and 0 < t.nbytes == fill.nbytes
            and t.start % t.dtype.alignment == 0
            and t.blob is not None
            and (id(t.blob.store), t.blob.name, t.start) not in self._shared
            and t.blob.can("map")
            and bool(accepts(fill.target))
        )

    def _batch(self, others: list[_Task], reads: list[_Task]) -> None:
        home: dict[_FillState, _Task | None] = {}
        for task in others:
            for ps in task.parts:
                home[ps.owner] = None
        for task in reads:
            for ps in task.parts:
                home[ps.owner] = task if home.get(ps.owner, task) is task else None
        for task in reads:
            groups: dict[Any, list[_FillState]] = {}
            for fs in dict.fromkeys(ps.owner for ps in task.parts):
                if home[fs] is task:
                    try:
                        groups.setdefault(fs.fill.target.placement, []).append(fs)
                    except TypeError:  # an unhashable placement finishes on its own
                        continue
            for members in groups.values():
                if len(members) > 1:
                    batch = _Batch(members)
                    for fs in members:
                        fs.batch = batch

    def _admit(self, task: _Task) -> None:
        """Wait for staging room, then allocate what `task` writes into."""
        if task.kind == "map":  # views of the file: nothing to allocate
            with self.cond:
                if self.error is not None:
                    raise self.error
                self.inflight += 1
            return
        fills = dict.fromkeys(ps.owner for ps in task.parts if ps.owner.buffer is None)
        # Nothing this adds up can change while it waits: only this thread allocates.
        need = sum(fs.fill.nbytes for fs in fills) + sum(
            ps.tensor.nbytes for ps in task.parts if ps.landing is None and ps.needs_temporary
        )
        with self.cond:
            while True:
                if self.error is not None:
                    raise self.error
                if need == 0 or self.inflight == 0 or self.allocated + need <= self.cfg.staging_bytes:
                    break
                self.cond.wait(TICK)
                self._check_cancel()
            self.allocated += need
            self.inflight += 1
        try:
            for batch in dict.fromkeys(fs.batch for fs in fills if fs.batch is not None):
                buffers = self._host_buffers([fs.fill for fs in batch.fills])
                for fs, buffer in zip(batch.fills, buffers, strict=True):
                    fs.buffer = buffer
            for fs in fills:
                if fs.batch is None:
                    fs.buffer = self._host_buffer(fs.fill)
            for ps in task.parts:
                if ps.landing is not None:
                    continue
                if ps.direct:
                    assert ps.owner.buffer is not None
                    view = ps.owner.buffer[ps.at]
                    assert view.flags.c_contiguous  # what `direct` promises: reshaping copies nothing
                    ps.landing = view.reshape(-1).view(np.uint8)
                elif ps.needs_temporary:
                    ps.landing = np.empty(ps.tensor.nbytes, np.uint8)
        except BaseException:
            with self.cond:
                self.inflight -= 1
                self.cond.notify_all()
            raise

    def _host_buffers(self, fills: list[Fill]) -> list[np.ndarray]:
        method = getattr(self.backend, "host_buffers", None)
        if method is None:
            return [self._host_buffer(fill) for fill in fills]
        buffers = list(method([fill.target for fill in fills]))
        if len(buffers) != len(fills):
            raise TypeError(f"host_buffers returned {len(buffers)} buffers for {len(fills)} arrays")
        return [self._check(fill, buffer) for fill, buffer in zip(fills, buffers, strict=True)]

    def _host_buffer(self, fill: Fill) -> np.ndarray:
        return self._check(fill, self.backend.host_buffer(fill.target))

    def _check(self, fill: Fill, buffer: Any) -> np.ndarray:
        if (
            not isinstance(buffer, np.ndarray)
            or buffer.shape != fill.target.shape
            or buffer.dtype != fill.target.dtype
            or not buffer.flags.c_contiguous
            or not buffer.flags.writeable
        ):
            raise TypeError(
                f"{fill.name}: the backend's host buffer is not a writable C-contiguous "
                f"{fill.target.shape} {fill.target.dtype} array"
            )
        return buffer

    def _check_cancel(self) -> None:
        check_cancel(self.cancel)

    def _poll(self, *, block: bool) -> tuple[Fill, Any] | None:
        while True:
            try:
                item = self.done.get(timeout=TICK) if block else self.done.get_nowait()
                break
            except queue.Empty:
                if not block:
                    return None
                self._check_cancel()
        if item is None:
            assert self.error is not None
            raise self.error
        return item

    # --- work, on the pool's threads ------------------------------------------

    def _execute(self, task: _Task) -> None:
        try:
            if self.stopped or self.error is not None or self.cancel.is_set():
                return
            if task.kind == "map":
                self._map(task)
                return
            if task.kind == "read":
                finished = self._read(task)
            elif task.kind == "decode":
                finished = task.parts if self._inflate(task.parts[0]) else []
            else:
                finished = task.parts
            for ps in finished:
                self._finish_part(ps)
        except BaseException as exc:
            with self.cond:
                if self.error is None:
                    self.error = exc
                    self.done.put(None)
        finally:
            with self.cond:
                self.inflight -= 1
                self.cond.notify_all()

    def _map(self, task: _Task) -> None:
        """Hand each array over as a view of the memory-mapped file."""
        assert task.blob is not None
        store: Any = task.blob.store  # `map` is an optional Store method
        mapping = store.map(task.blob.name)
        fills = [ps.owner.fill for ps in task.parts]
        views = []
        for ps in task.parts:
            t, target = ps.tensor, ps.owner.fill.target
            if t.stop > len(mapping):  # never touch pages past the end: that is SIGBUS
                raise EOFError(f"{task.blob}: {t.key} ends at {t.stop}, the file at {len(mapping)}")
            count = t.nbytes // t.dtype.itemsize
            views.append(np.frombuffer(mapping, t.dtype, count=count, offset=t.start).reshape(target.shape))
        self._complete(fills, views)  # views of the file: no staging to release

    def _read(self, task: _Task) -> list[_PartState]:
        # A run that has stopped (failed or cancelled) may already have dropped
        # these buffers; a read still in flight then just ends quietly.
        assert task.blob is not None
        # One request for the whole range, unless the store reads straight into buffers.
        data = None if task.blob.can("fetch_into") else task.blob.fetch_exact(task.start, task.stop)
        for ps, offset, start, n in task.pieces:
            landing = ps.landing
            if landing is None or self.stopped:
                return []
            if data is None:
                task.blob.read_into(start, landing[offset : offset + n])
            else:
                landing[offset : offset + n] = data[start - task.start : start - task.start + n]
        finished = []
        with self.cond:
            for ps, _, _, n in task.pieces:
                ps.pending -= n
                if ps.pending == 0:
                    finished.append(ps)
        return finished

    def _inflate(self, ps: _PartState) -> bool:
        t, out = ps.tensor, ps.landing
        assert t.blob is not None
        assert out is not None
        decoder = zlib.decompressobj(-15)
        skip, filled, overflow, crc = t.skip, 0, False, 0

        def take(chunk: bytes) -> None:
            nonlocal skip, filled, overflow, crc
            crc = zlib.crc32(chunk, crc)  # the zip CRC covers the .npy header too
            view = memoryview(chunk)
            if skip:
                dropped = min(skip, len(view))
                view, skip = view[dropped:], skip - dropped
            n = min(len(view), out.size - filled)
            overflow |= n < len(view)
            out[filled : filled + n] = np.frombuffer(view[:n], np.uint8)
            filled += n

        step = self.cfg.chunk_bytes
        try:
            for start in range(t.start, t.stop, step):
                # A long member is many reads: stop between them once the run is over.
                self._check_cancel()
                if self.stopped:
                    return False
                take(decoder.decompress(t.blob.fetch_exact(start, min(start + step, t.stop))))
            take(decoder.flush())
        except zlib.error as exc:
            raise FormatError(f"{t.blob}: {t.key}.npy is not a valid deflate stream") from exc
        if filled != out.size or skip or overflow or not decoder.eof:
            raise FormatError(f"{t.blob}: {t.key}.npy decodes to the wrong length")
        if t.crc32 is not None and crc != t.crc32:
            raise FormatError(f"{t.blob}: {t.key}.npy fails its CRC-32 check")
        return True

    def _finish_part(self, ps: _PartState) -> None:
        """Copy (and convert) a part whose bytes are all in; finish its array if complete."""
        t, fs = ps.tensor, ps.owner
        buffer = fs.buffer
        if buffer is None or self.stopped:
            return
        if t.codec == "raw" and t.crc32 is not None:
            assert ps.landing is not None
            if zlib.crc32(ps.landing, t.crc_seed) != t.crc32:
                raise FormatError(f"{t.blob}: {t.key}.npy fails its CRC-32 check")
        if not ps.direct:
            if t.array is not None:
                source = np.asarray(t.array)
            else:
                assert ps.landing is not None
                flat = np.frombuffer(ps.landing, t.dtype)
                source = flat.reshape(t.shape[::-1]).T if t.fortran else flat.reshape(t.shape)
            dest = buffer[ps.at]
            dest[...] = source.reshape(dest.shape)
        freed = t.nbytes if ps.needs_temporary else 0
        ps.landing = None
        with self.cond:
            self.allocated -= freed
            fs.pending -= 1
            complete = fs.pending == 0
            batch = fs.batch
            if complete and batch is not None:
                batch.pending -= 1
                complete = batch.pending == 0
            self.cond.notify_all()
        if complete:
            self._place_all([fs] if batch is None else batch.fills)

    def _place_all(self, states: list[_FillState]) -> None:
        buffers = []
        for fs in states:
            assert fs.buffer is not None
            buffers.append(fs.buffer)
            fs.buffer = None
        try:
            self._complete([fs.fill for fs in states], buffers)
        finally:
            del buffers
            with self.cond:
                self.allocated -= sum(fs.fill.nbytes for fs in states)
                self.cond.notify_all()

    def _complete(self, fills: list[Fill], buffers: list[np.ndarray]) -> None:
        if self.sink is not None:
            for fill, buffer in zip(fills, buffers, strict=True):
                self.sink(fill, buffer)
        targets = [fill.target for fill in fills]
        method = getattr(self.backend, "finish_many", None)
        if len(fills) > 1 and method is not None:
            results = list(method(targets, buffers))
            if len(results) != len(targets):
                raise TypeError(f"finish_many returned {len(results)} arrays for {len(targets)}")
        else:
            results = [self.backend.finish(t, b) for t, b in zip(targets, buffers, strict=True)]
        for fill, result in zip(fills, results, strict=True):
            self.done.put((fill, result))


def _contiguous(shape: tuple[int, ...], at: tuple[int | slice, ...]) -> bool:
    """Whether `np.empty(shape)[at]` is one contiguous run of the C-ordered array."""
    if not at:
        return True
    at = (*at, *(slice(None),) * (len(shape) - len(at)))
    axis = 0
    while axis < len(at) and isinstance(at[axis], (int, np.integer)):
        axis += 1
    if axis < len(at):
        entry = at[axis]
        if not isinstance(entry, slice) or entry.indices(shape[axis])[2] != 1:
            return False
        axis += 1
    for entry, size in zip(at[axis:], shape[axis:], strict=True):
        if size == 1:
            continue
        if not isinstance(entry, slice) or entry.indices(size) != (0, size, 1):
            return False
    return True
