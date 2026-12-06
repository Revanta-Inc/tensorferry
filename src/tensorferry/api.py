import contextlib
import inspect
import os
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future
from typing import Any, cast

from tensorferry._pool import check_cancel
from tensorferry.backend import Backend, NumpyBackend
from tensorferry.cache import Cache, CacheLike, resolve_cache
from tensorferry.formats import Index, read_index
from tensorferry.loader import Loader, StreamingLoader
from tensorferry.plan import Plan, Request, Target, build_plan
from tensorferry.progress import _progress
from tensorferry.store import Blob, StoreLike, resolve

__all__ = [
    "Pending",
    "Source",
    "StoreLike",
    "index",
    "load_arrays",
]

# A path or URL, a file in a store, or arrays already in memory.
type Source = str | os.PathLike[str] | Blob | Mapping[str, Any]


def _clear_mlx_cache() -> None:
    mx = sys.modules.get("mlx.core")
    if mx is None:
        return
    clear = getattr(mx, "clear_cache", None)
    if callable(clear):
        with contextlib.suppress(Exception):
            clear()


class Pending[T]:
    """The shape is available before the arrays. Use result() to wait for the load and propagate failures.

    May also be used as a context manager (``with load(...) as pending:``): ``__enter__``
    returns ``self`` so callers keep shape-overlap precompilation, and ``__exit__`` calls
    :meth:`close` to cancel an in-flight load and drop the held result reference.
    """

    def __init__(self, work: Callable[["Pending[T]"], T], shape: Any = None) -> None:
        self._result: Future[T] = Future()
        self._shape: Future[Any] = Future()
        if shape is not None:
            self._shape.set_result(shape)
        self._cancelled = threading.Event()
        self._closed = False
        self._lock = threading.Lock()
        self._upstream: Pending[Any] | None = None
        self._done_bytes = 0
        self._total_bytes: int | None = None
        # A daemon, so an abandoned load never holds up interpreter exit.
        self._thread = threading.Thread(target=self._main, args=(work,), name="tensorferry", daemon=True)
        self._thread.start()

    def _main(self, work: Callable[["Pending[T]"], T]) -> None:
        try:
            value = work(self)
        except BaseException as exc:
            with self._lock:
                if self._closed:
                    return
                if not self._shape.done():
                    self._shape.set_exception(exc)
                self._result.set_exception(exc)
        else:
            with self._lock:
                if self._closed:
                    del value
                    _clear_mlx_cache()
                    return
                self._result.set_result(value)

    @property
    def shape(self) -> Any:
        """The result as shape-only placeholders (blocks at most until the index is read)."""
        return self._shape.result()

    def result(self, timeout: float | None = None) -> T:
        if self._closed:
            raise RuntimeError("Pending is closed")
        value = self._result.result(timeout)
        if self._closed:
            raise RuntimeError("Pending is closed")
        return value

    def exception(self, timeout: float | None = None) -> BaseException | None:
        return self._result.exception(timeout)

    def done(self) -> bool:
        return self._result.done()

    def cancel(self) -> None:
        """Stop loading; `result` then raises `concurrent.futures.CancelledError`."""
        self._cancelled.set()
        if self._upstream is not None:
            self._upstream.cancel()

    def close(self) -> None:
        """Cancel if still loading and release the held result reference."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._cancelled.set()
            old = self._result
            closed: Future[T] = Future()
            if old.done() and not old.cancelled() and (exc := old.exception()) is not None:
                closed.set_exception(exc)
            else:
                if not old.done():
                    old.set_exception(RuntimeError("Pending is closed"))
                closed.set_result(cast(T, None))
            self._result = closed
            if not self._shape.done():
                self._shape.set_exception(RuntimeError("Pending is closed"))
            upstream = self._upstream
        if upstream is not None:
            upstream.close()
        del old
        _clear_mlx_cache()

    def __enter__(self) -> "Pending[T]":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def then[U](self, fn: Callable[[T], U], shape: Any = None) -> "Pending[U]":
        """Cancelling the derived result also cancels the original load."""

        def work(derived: Pending[U]) -> U:
            value = self.result()
            check_cancel(derived._cancelled)
            return fn(value)

        derived = Pending(work, shape)
        derived._upstream = self
        return derived

    def add_done_callback(self, fn: Callable[["Pending[T]"], None]) -> None:
        self._result.add_done_callback(lambda _: fn(self))

    @property
    def progress(self) -> tuple[int, int | None]:
        """Returns completed and total bytes. The total is unknown until the load plan is ready."""
        return self._done_bytes, self._total_bytes


def _start[T](
    make_plan: Callable[[threading.Event], Plan],
    assemble: Callable[[Plan, dict[int, Any]], T],
    *,
    backend: Backend,
    loader: Loader | None = None,
    shape: Any = None,
    shape_of: Callable[[Plan], Any] | None = None,
    cache: Cache | None = None,
) -> Pending[T]:
    run = loader or StreamingLoader()
    if shape is None and shape_of is None:

        def shape_of(planned: Plan) -> dict[int, Target]:
            return {f.index: f.target for f in planned.fills}

    def work(pending: Pending[T]) -> T:
        planned = make_plan(pending._cancelled)
        if shape_of is not None:
            pending._shape.set_result(shape_of(planned))
        pending._total_bytes = planned.nbytes
        check_cancel(pending._cancelled)
        sink = None
        if cache is not None:
            planned, sink = cache.rewrite(planned, cancel=pending._cancelled)
        extra = {"sink": sink} if sink is not None and _takes_sink(run) else {}
        arrays: dict[int, Any] = {}
        try:
            results = run(planned, backend, cancel=pending._cancelled, **extra)
            try:
                for fill, array in results:
                    check_cancel(pending._cancelled)
                    if fill.index in arrays:
                        raise RuntimeError(f"the loader yielded {fill.name} twice")
                    arrays[fill.index] = array
                    pending._done_bytes += fill.nbytes
            finally:
                close = getattr(results, "close", None)
                if close is not None:
                    close()
        finally:
            if sink is not None:
                sink.close()
        check_cancel(pending._cancelled)
        if len(arrays) != len(planned.fills):
            raise RuntimeError(f"the loader yielded {len(arrays)} of {len(planned.fills)} arrays")
        return assemble(planned, arrays)

    progress = _progress.get()
    if progress is None:
        return Pending(work, shape)

    download = progress._start()

    def tracked_work(pending: Pending[T]) -> T:
        try:
            return download.run(work, pending)
        finally:
            download.finish()

    try:
        return Pending(tracked_work, shape)
    except BaseException:
        download.finish()
        raise


def _takes_sink(loader: Loader) -> bool:
    try:
        return "sink" in inspect.signature(loader).parameters
    except (TypeError, ValueError):
        return False


def load_arrays(
    source: Source | Sequence[Source],
    *,
    store: StoreLike | None = None,
    names: Sequence[str] | None = None,
    backend: Backend | None = None,
    placement: Any = None,
    loader: Loader | None = None,
    cache: CacheLike = None,
) -> Pending[dict[str, Any]]:
    """Start loading every array in `source` (or just `names`), by key, in file order."""
    return _start_arrays(
        source,
        store=store,
        names=names,
        backend=backend or NumpyBackend(),
        placement=placement,
        loader=loader,
        cache=cache,
    )


def _start_load[T](
    source: Source | Sequence[Source],
    store: StoreLike | None,
    cache: CacheLike,
    make_plan: Callable[[Index], Plan],
    assemble: Callable[[Plan, dict[int, Any]], T],
    **start_kw: Any,
) -> Pending[T]:
    """Every front end's load: the cache and sources settled now, in the caller's thread, the index read and the plan
    made on the load's own.
    """
    use = resolve_cache(cache)
    found = _sources(source, store, use)
    return _start(lambda cancel: make_plan(read_index(found, cancel=cancel)), assemble, cache=use, **start_kw)


def _start_arrays(
    source: Source | Sequence[Source],
    *,
    store: StoreLike | None,
    names: Sequence[str] | None,
    backend: Backend,
    placement: Any,
    loader: Loader | None,
    cache: CacheLike,
    native: bool = False,
    shape: Callable[[Target], Any] = lambda target: target,
) -> Pending[dict[str, Any]]:
    return _start_load(
        source,
        store,
        cache,
        lambda index: _plan_arrays(index, names, placement, native=native),
        lambda planned, arrays: {f.name: arrays[f.index] for f in planned.fills},
        backend=backend,
        loader=loader,
        shape_of=lambda planned: {f.name: shape(f.target) for f in planned.fills},
    )


def _plan_arrays(
    index: Index,
    names: Sequence[str] | None = None,
    placement: Any = None,
    *,
    native: bool = False,
) -> Plan:
    wanted = list(index) if names is None else list(names)
    if absent := [n for n in wanted if n not in index]:
        raise KeyError(f"not in the checkpoint: {absent}")
    requests = []
    for i, n in enumerate(wanted):
        dtype = index[n].dtype.newbyteorder("=") if native else index[n].dtype
        requests.append(Request(i, n, Target(index[n].shape, dtype, placement), n))
    return build_plan(requests, index, strict=False)


def index(source: Source | Sequence[Source], *, store: StoreLike | None = None, cache: CacheLike = None) -> Index:
    """Every tensor in `source` -- key, shape, dtype, location -- from the headers alone."""
    return read_index(_sources(source, store, resolve_cache(cache)))


def _sources(
    source: Source | Sequence[Source], store: StoreLike | None = None, cache: Cache | None = None
) -> list[Blob | Mapping[str, Any]]:
    single = isinstance(source, (str, os.PathLike, Blob, Mapping))
    items: list[Any] = [source] if single else list(source)
    if not items:
        raise ValueError("no checkpoint sources given")
    out: list[Blob | Mapping[str, Any]] = []
    for item in items:
        if isinstance(item, (Blob, Mapping)):
            out.append(item)
        elif isinstance(item, (str, os.PathLike)):
            out.append(resolve(item, store))
        else:
            raise TypeError(f"not a checkpoint source: {item!r}")
    if cache is not None:
        out = [cache.wrap(item) if isinstance(item, Blob) else item for item in out]
    return out
