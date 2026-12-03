import queue
import threading
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import FIRST_EXCEPTION, CancelledError, Future, wait
from typing import Any

from tensorferry.progress import _download

__all__ = ["TICK", "DaemonPool", "check_cancel"]

# How often a blocked wait looks for cancellation, in seconds.
TICK = 0.05

_STOP = object()


def check_cancel(cancel: threading.Event | None) -> None:
    """Raise `CancelledError` if `cancel` is set."""
    if cancel is not None and cancel.is_set():
        raise CancelledError()


def wait_all[T](futures: Sequence[Future[T]], cancel: threading.Event | None = None) -> list[T]:
    """Every future's result, in their order, raising the first failure the moment it happens."""
    pending: set[Future[T]] = set(futures)
    while pending:
        done, pending = wait(pending, timeout=TICK, return_when=FIRST_EXCEPTION)
        for future in done:
            error = future.exception()  # a cancelled future raises CancelledError here
            if error is not None:
                raise error
        check_cancel(cancel)
    return [future.result() for future in futures]


class DaemonPool:
    def __init__(self, workers: int) -> None:
        self._workers = max(1, workers)
        self._queue: queue.SimpleQueue[Any] = queue.SimpleQueue()
        self._threads: list[threading.Thread] = []
        self._idle = 0
        self._lock = threading.Lock()
        self._closed = False

    def submit[T](self, fn: Callable[..., T], *args: Any) -> Future[T]:
        future: Future[T] = Future()
        if (download := _download.get()) is not None:
            fn, args = download.run, (fn, *args)
        with self._lock:
            if self._closed:
                raise RuntimeError("the pool is shut down")
            self._queue.put((future, fn, args))
            # `_idle` counts waiting workers minus unclaimed work: spawn only when
            # no worker is free to take this item.
            if self._idle <= 0 and len(self._threads) < self._workers:
                thread = threading.Thread(target=self._work, name=f"tensorferry-{len(self._threads)}", daemon=True)
                self._threads.append(thread)
                thread.start()
            else:
                self._idle -= 1
        return future

    def map[T](self, fn: Callable[[Any], T], items: Iterable[Any], *, cancel: threading.Event | None = None) -> list[T]:
        """`[fn(item) for item in items]`, concurrently."""
        futures = [self.submit(fn, item) for item in items]
        try:
            return wait_all(futures, cancel)
        except BaseException:
            for future in futures:
                future.cancel()
            raise

    def shutdown(self, *, wait: bool = True, cancel_futures: bool = False) -> None:
        """Stop the workers once the queue is done; cancel what is still queued if asked."""
        with self._lock:
            self._closed = True
            if cancel_futures:
                while True:
                    try:
                        item = self._queue.get_nowait()
                    except queue.Empty:
                        break
                    if item is not _STOP:
                        item[0].cancel()
            for _ in self._threads:
                self._queue.put(_STOP)
            threads = list(self._threads)
        if wait:
            for thread in threads:
                if thread is not threading.current_thread():
                    thread.join()

    def __enter__(self) -> "DaemonPool":
        return self

    def __exit__(self, kind: type[BaseException] | None, *_: Any) -> None:
        # After an error or a cancellation, do not wait: a worker may be stuck
        # in a read that will never return.
        failed = kind is not None
        self.shutdown(wait=not failed, cancel_futures=failed)

    def _work(self) -> None:
        while True:
            item = self._queue.get()
            if item is _STOP:
                return
            future, fn, args = item
            if future.set_running_or_notify_cancel():
                try:
                    future.set_result(fn(*args))
                except BaseException as exc:
                    future.set_exception(exc)
            with self._lock:
                self._idle += 1
