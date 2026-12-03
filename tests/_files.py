import json
import threading
from collections.abc import Buffer, Mapping
from pathlib import Path

import ml_dtypes
import numpy as np

from tensorferry import MemoryStore

_CODES = {
    np.dtype(np.bool_): "BOOL",
    np.dtype(np.uint8): "U8",
    np.dtype(np.int8): "I8",
    np.dtype(np.int16): "I16",
    np.dtype(np.int32): "I32",
    np.dtype(np.int64): "I64",
    np.dtype(np.float16): "F16",
    np.dtype(np.float32): "F32",
    np.dtype(np.float64): "F64",
    np.dtype(ml_dtypes.bfloat16): "BF16",
    np.dtype(ml_dtypes.float8_e4m3fn): "F8_E4M3",
    np.dtype(ml_dtypes.float8_e5m2): "F8_E5M2",
}


def safetensors_bytes(arrays: Mapping[str, np.ndarray], metadata: dict | None = None) -> bytes:
    header: dict = {"__metadata__": metadata} if metadata else {}
    offset, blobs = 0, []
    for key, array in arrays.items():
        data = np.ascontiguousarray(array).tobytes()
        header[key] = {
            "dtype": _CODES[array.dtype],
            "shape": list(array.shape),
            "data_offsets": [offset, offset + len(data)],
        }
        blobs.append(data)
        offset += len(data)
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    return len(text).to_bytes(8, "little") + text + b"".join(blobs)


def write_safetensors(path: Path, arrays: Mapping[str, np.ndarray], **kw: dict) -> Path:
    path.write_bytes(safetensors_bytes(arrays, **kw))
    return path


class RecordingStore(MemoryStore):
    def __init__(self, files: Mapping[str, bytes], *, gate: threading.Event | None = None) -> None:
        super().__init__(files)
        self.reads: list[tuple[str, int, int]] = []
        self.gate = gate
        self._lock = threading.Lock()

    def fetch(self, name: str, start: int, stop: int) -> Buffer:
        with self._lock:
            self.reads.append((name, start, stop))
        if self.gate is not None and start > 0:
            self.gate.wait(timeout=30)
        return super().fetch(name, start, stop)
