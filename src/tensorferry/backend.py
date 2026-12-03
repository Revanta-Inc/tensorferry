from typing import Any, Protocol

import numpy as np

from tensorferry.plan import Target

__all__ = ["Backend", "NumpyBackend"]


class Backend(Protocol):
    """Batched backends must return one buffer and one finished array per target, in request order."""

    def host_buffer(self, target: Target) -> np.ndarray:
        """A writable, C-contiguous array of `target`'s shape and dtype to assemble into."""
        ...

    def finish(self, target: Target, buffer: np.ndarray) -> Any: ...


class NumpyBackend:
    def accepts_mapped(self, target: Target) -> bool:
        return True

    def host_buffer(self, target: Target) -> np.ndarray:
        return np.empty(target.shape, target.dtype)

    def finish(self, target: Target, buffer: np.ndarray) -> Any:
        return buffer
