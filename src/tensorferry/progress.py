"""Progress shared by the TensorFerry loads started in a Python context."""

from collections.abc import Buffer, Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock

__all__ = ["DownloadProgress", "track_downloads"]


class DownloadProgress:
    """A thread-safe snapshot of remote payload bytes received by a group of loads."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._received = 0
        self._remaining: dict[_Download, int | None] = {}

    def snapshot(self) -> tuple[int, int | None]:
        """Return ``(received_bytes, estimated_total_bytes)``.

        The total is None while any active load has yet to estimate its reads.
        The estimate can change as loads start or finish. With no active loads,
        the total equals bytes received so far. Reads already in flight may
        still finish after cancellation.
        """
        with self._lock:
            total = self._received
            for n in self._remaining.values():
                if n is None:
                    return self._received, None
                total += n
            return self._received, total

    def _start(self) -> "_Download":
        load = _Download(self)
        with self._lock:
            self._remaining[load] = None
        return load


class _Download:
    def __init__(self, progress: DownloadProgress) -> None:
        self.progress = progress

    def run[T, **P](self, fn: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
        token = _download.set(self)
        try:
            return fn(*args, **kwargs)
        finally:
            _download.reset(token)

    def estimate(self, remaining: int) -> None:
        with self.progress._lock:
            self.progress._remaining[self] = remaining

    def received(self, nbytes: int) -> None:
        with self.progress._lock:
            self.progress._received += nbytes
            loads = self.progress._remaining
            if (remaining := loads.get(self)) is not None:
                loads[self] = max(0, remaining - nbytes)

    def finish(self) -> None:
        with self.progress._lock:
            self.progress._remaining.pop(self, None)


_progress: ContextVar[DownloadProgress | None] = ContextVar("tensorferry_progress", default=None)
_download: ContextVar[_Download | None] = ContextVar("tensorferry_download", default=None)


@contextmanager
def track_downloads() -> Generator[DownloadProgress]:
    """Track remote payloads for loads started inside this scope.

    The built-in remote stores count successful reads, including headers and
    indexes. The default loader estimates its remaining fetches after discovery.
    """
    progress = DownloadProgress()
    token = _progress.set(progress)
    try:
        yield progress
    finally:
        _progress.reset(token)


def _record_read(data: Buffer) -> None:
    if (download := _download.get()) is not None:
        download.received(memoryview(data).nbytes)
