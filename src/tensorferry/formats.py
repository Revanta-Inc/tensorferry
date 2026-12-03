import ast
import functools
import itertools
import json
import math
import struct
import threading
import zlib
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import ml_dtypes
import numpy as np

from tensorferry._pool import DaemonPool, check_cancel
from tensorferry.store import Blob

__all__ = ["FormatError", "Index", "Tensor", "read_index"]


class FormatError(ValueError):
    pass


@dataclass(frozen=True, slots=True, eq=False)
class Tensor:
    """One stored array: its key, shape and dtype, and how to get its bytes."""

    key: str
    shape: tuple[int, ...]
    dtype: np.dtype
    blob: Blob | None = None
    start: int = 0
    stop: int = 0
    codec: Literal["raw", "deflate"] = "raw"
    skip: int = 0
    fortran: bool = False
    array: np.ndarray | None = field(default=None, repr=False)
    crc32: int | None = None
    crc_seed: int = 0

    @property
    def nbytes(self) -> int:
        return math.prod(self.shape) * self.dtype.itemsize

    @property
    def where(self) -> str:
        return "<memory>" if self.blob is None else str(self.blob)


class Index(Mapping[str, Tensor]):
    def __init__(self, tensors: dict[str, Tensor], metadata: dict[str, dict[str, Any]]) -> None:
        self._tensors = tensors
        self.metadata = metadata

    def __getitem__(self, key: str) -> Tensor:
        return self._tensors[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._tensors)

    def __len__(self) -> int:
        return len(self._tensors)

    @property
    def nbytes(self) -> int:
        return sum(t.nbytes for t in self._tensors.values())


def read_index(sources: Sequence[Blob | Mapping[str, Any]], *, cancel: threading.Event | None = None) -> Index:
    """Reads headers only. Duplicate tensor keys across files raise FormatError."""
    with DaemonPool(min(8, len(sources))) as pool:
        found = pool.map(functools.partial(_index_one, cancel=cancel), sources, cancel=cancel)
    tensors: dict[str, Tensor] = {}
    metadata: dict[str, dict[str, Any]] = {}
    for part, meta in found:
        for key, tensor in part.items():
            if key in tensors:
                raise FormatError(f"{key!r} is in both {tensors[key].where} and {tensor.where}")
            tensors[key] = tensor
        metadata |= meta
    return Index(tensors, metadata)


type _Found = tuple[dict[str, Tensor], dict[str, dict[str, Any]]]


def _index_one(source: Blob | Mapping[str, Any], cancel: threading.Event | None) -> _Found:
    if isinstance(source, Mapping):
        arrays = {key: np.asarray(value) for key, value in source.items()}
        return {k: Tensor(k, a.shape, a.dtype, array=a) for k, a in arrays.items()}, {}
    name = source.name.lower()
    if name.endswith(".safetensors.index.json"):
        return _sharded(source, cancel)
    if name.endswith(".safetensors"):
        tensors, metadata = _safetensors(source)
        return tensors, {source.name: metadata}
    if name.endswith(".npz"):
        return _npz(source, cancel), {source.name: {}}
    raise FormatError(f"{source}: unknown format (expected .safetensors, .safetensors.index.json or .npz)")


# --- safetensors -------------------------------------------------------------

_SAFETENSORS_DTYPES = {
    "BOOL": np.dtype(np.bool_),
    "U8": np.dtype("<u1"),
    "I8": np.dtype("<i1"),
    "U16": np.dtype("<u2"),
    "I16": np.dtype("<i2"),
    "U32": np.dtype("<u4"),
    "I32": np.dtype("<i4"),
    "U64": np.dtype("<u8"),
    "I64": np.dtype("<i8"),
    "F16": np.dtype("<f2"),
    "F32": np.dtype("<f4"),
    "F64": np.dtype("<f8"),
    "BF16": np.dtype(ml_dtypes.bfloat16),
    "F8_E4M3": np.dtype(ml_dtypes.float8_e4m3fn),
    "F8_E5M2": np.dtype(ml_dtypes.float8_e5m2),
}
# One request usually covers the whole header: 4482 tensors' worth is ~0.5 MB.
_SAFETENSORS_PREFETCH = 1 << 20
_SAFETENSORS_MAX_HEADER = 100 << 20


def _safetensors(blob: Blob) -> tuple[dict[str, Tensor], dict[str, Any]]:
    head = blob.fetch(0, _SAFETENSORS_PREFETCH)
    if head.size < 8:
        raise FormatError(f"{blob}: too short to be a safetensors file")
    n = int.from_bytes(head[:8].tobytes(), "little")
    if n > _SAFETENSORS_MAX_HEADER:
        raise FormatError(f"{blob}: implausible header length {n}")
    if head.size < 8 + n:
        head = np.concatenate([head, blob.fetch(head.size, 8 + n)])
        if head.size < 8 + n:
            raise FormatError(f"{blob}: the header runs past the end of the file")
    try:
        header = json.loads(head[8 : 8 + n].tobytes())
    except ValueError as exc:
        raise FormatError(f"{blob}: the header is not JSON") from exc
    metadata = header.pop("__metadata__", None) or {}
    base = 8 + n
    tensors: dict[str, Tensor] = {}
    for key, info in header.items():
        try:
            code, shape, (begin, end) = info["dtype"], info["shape"], info["data_offsets"]
            shape = tuple(int(d) for d in shape)
        except (KeyError, TypeError, ValueError) as exc:
            raise FormatError(f"{blob}: malformed header entry for {key!r}") from exc
        if code not in _SAFETENSORS_DTYPES:
            raise FormatError(f"{blob}: {key!r} has unsupported dtype {code}")
        dtype = _SAFETENSORS_DTYPES[code]
        if begin < 0 or end - begin != math.prod(shape) * dtype.itemsize:
            raise FormatError(f"{blob}: {key!r} spans {end - begin} bytes, not {shape} {dtype}")
        tensors[key] = Tensor(key, shape, dtype, blob, base + begin, base + end)
    # Tensors must not share bytes: arrays mapped from overlapping ranges would
    # alias each other. (safetensors itself requires them to be packed.)
    spans = sorted((t.start, t.stop, k) for k, t in tensors.items() if t.stop > t.start)
    for (_, stop, a), (start, _, b) in itertools.pairwise(spans):
        if start < stop:
            raise FormatError(f"{blob}: the data of {a!r} and {b!r} overlap")
    return tensors, metadata


def _sharded(blob: Blob, cancel: threading.Event | None) -> _Found:
    text = blob.fetch(0, _SAFETENSORS_MAX_HEADER)
    try:
        weight_map: dict[str, str] = json.loads(text.tobytes())["weight_map"]
    except (ValueError, KeyError, TypeError) as exc:
        raise FormatError(f"{blob}: not a safetensors index (no weight_map)") from exc
    shards = sorted(set(weight_map.values()))
    files = [blob.sibling(s) for s in shards]
    with DaemonPool(min(16, len(shards))) as pool:
        found = pool.map(_safetensors, files, cancel=cancel)
    tensors: dict[str, Tensor] = {}
    metadata: dict[str, dict[str, Any]] = {}
    for shard, file, (part, meta) in zip(shards, files, found, strict=True):
        metadata[file.name] = meta
        for key, tensor in part.items():
            if weight_map.get(key) != shard:
                raise FormatError(f"{blob}: {key!r} is in {shard}, the index says {weight_map.get(key)}")
            tensors[key] = tensor
    if missing := sorted(weight_map.keys() - tensors.keys()):
        raise FormatError(f"{blob}: {len(missing)} indexed tensors are in no shard, e.g. {missing[0]!r}")
    return tensors, metadata


# --- npz ---------------------------------------------------------------------

_EOCD, _EOCD64, _LOCATOR64 = b"PK\x05\x06", b"PK\x06\x06", b"PK\x06\x07"
_CENTRAL, _LOCAL = b"PK\x01\x02", b"PK\x03\x04"
# The end records plus, usually, the whole central directory -- and all of any
# file this small, which is then indexed from that one request.
_NPZ_TAIL = 1 << 20
_NPY_WINDOW = 1 << 13  # local header plus .npy header, read per member
_NPY_MAX_HEADER = 1 << 20


@dataclass(frozen=True, slots=True)
class _Member:
    key: str
    method: int
    csize: int
    usize: int
    offset: int
    crc: int


def _npz(blob: Blob, cancel: threading.Event | None) -> dict[str, Tensor]:
    tail, size = blob.tail(_NPZ_TAIL)
    base = size - tail.size
    raw = tail.tobytes()
    whole = raw if base == 0 else None
    at = raw.rfind(_EOCD, max(0, len(raw) - 22 - 0xFFFF))
    if at < 0 or len(raw) - at < 22:
        raise FormatError(f"{blob}: not a zip archive (no end of central directory)")
    count, cd_size, cd_offset = struct.unpack_from("<4s4H2LH", raw, at)[4:7]
    if count == 0xFFFF or 0xFFFFFFFF in (cd_size, cd_offset):
        if at < 20 or raw[at - 20 : at - 16] != _LOCATOR64:
            raise FormatError(f"{blob}: zip64 archive without a zip64 locator")
        offset64 = struct.unpack_from("<4sLQL", raw, at - 20)[2]
        record = _span(blob, raw, base, offset64, 56)
        if record[:4] != _EOCD64:
            raise FormatError(f"{blob}: bad zip64 end of central directory")
        count, cd_size, cd_offset = struct.unpack_from("<4sQ2H2L4Q", record)[7:10]
    directory = _span(blob, raw, base, cd_offset, cd_size)
    members = list(_central_directory(blob, directory, count))
    if whole is not None:
        found = [_member(blob, m, whole, cancel) for m in members]
    else:
        with DaemonPool(min(16, len(members))) as pool:
            found = pool.map(lambda m: _member(blob, m, None, cancel), members, cancel=cancel)
    return {t.key: t for t in found}


def _span(blob: Blob, raw: bytes, base: int, offset: int, length: int) -> bytes:
    if offset >= base and offset + length <= base + len(raw):
        return raw[offset - base : offset - base + length]
    return blob.fetch_exact(offset, offset + length).tobytes()


def _central_directory(blob: Blob, data: bytes, count: int) -> Iterator[_Member]:
    pos = 0
    for _ in range(count):
        if data[pos : pos + 4] != _CENTRAL:
            raise FormatError(f"{blob}: corrupt zip central directory")
        fields = struct.unpack_from("<4s6H3L5H2L", data, pos)
        flags, method, crc, csize, usize = fields[3], fields[4], fields[7], fields[8], fields[9]
        nlen, xlen, clen, offset = fields[10], fields[11], fields[12], fields[16]
        name_bytes = data[pos + 46 : pos + 46 + nlen]
        extra = data[pos + 46 + nlen : pos + 46 + nlen + xlen]
        pos += 46 + nlen + xlen + clen
        name = name_bytes.decode("utf-8" if flags & 0x800 else "cp437")
        if not name.endswith(".npy"):
            continue
        if flags & 0x1:
            raise FormatError(f"{blob}: {name} is encrypted")
        if method not in (0, 8):
            raise FormatError(f"{blob}: {name} uses zip compression method {method}")
        usize, csize, offset = _zip64_sizes(blob, extra, usize, csize, offset)
        yield _Member(name.removesuffix(".npy"), method, csize, usize, offset, crc)


def _zip64_sizes(blob: Blob, extra: bytes, usize: int, csize: int, offset: int) -> tuple[int, int, int]:
    """Apply a zip64 extra field: it holds, in order, whichever values overflowed."""
    pos = 0
    while pos + 4 <= len(extra):
        tag, n = struct.unpack_from("<2H", extra, pos)
        body, pos = extra[pos + 4 : pos + 4 + n], pos + 4 + n
        if tag != 0x0001:
            continue
        values = iter(struct.unpack_from(f"<{len(body) // 8}Q", body))
        try:
            if usize == 0xFFFFFFFF:
                usize = next(values)
            if csize == 0xFFFFFFFF:
                csize = next(values)
            if offset == 0xFFFFFFFF:
                offset = next(values)
        except StopIteration:
            raise FormatError(f"{blob}: truncated zip64 extra field") from None
    return usize, csize, offset


def _member(blob: Blob, m: _Member, whole: bytes | None, cancel: threading.Event | None) -> Tensor:
    length = _NPY_WINDOW
    while True:
        check_cancel(cancel)
        if whole is not None:
            window = whole[m.offset : m.offset + length]
        else:
            window = blob.fetch(m.offset, m.offset + length).tobytes()
        found = _member_tensor(blob, m, window)
        if isinstance(found, Tensor):
            return found
        if len(window) < length or length > 4 * _NPY_MAX_HEADER:
            raise FormatError(f"{blob}: {m.key}.npy is truncated")
        length = max(found, 2 * length)


def _member_tensor(blob: Blob, m: _Member, window: bytes) -> Tensor | int:
    if len(window) < 30:
        return 30
    if window[:4] != _LOCAL:
        raise FormatError(f"{blob}: bad local header for {m.key}.npy")
    nlen, xlen = struct.unpack_from("<2H", window, 26)
    head = 30 + nlen + xlen
    data_start = m.offset + head
    where = f"{blob}: {m.key}.npy"
    if m.method == 0:
        npy = _parse_npy(window[head:], where)
        if isinstance(npy, int):
            return head + npy
        skip, shape, fortran, dtype = npy
        start = data_start + skip
        stop = start + math.prod(shape) * dtype.itemsize
        seed = zlib.crc32(window[head : head + skip])
        tensor = Tensor(m.key, shape, dtype, blob, start, stop, fortran=fortran, crc32=m.crc, crc_seed=seed)
    else:
        try:
            decoded = zlib.decompressobj(-15).decompress(window[head:], _NPY_MAX_HEADER + 16)
        except zlib.error as exc:
            raise FormatError(f"{where}: not a valid deflate stream") from exc
        npy = _parse_npy(decoded, where)
        if isinstance(npy, int):
            return 2 * len(window)
        skip, shape, fortran, dtype = npy
        tensor = Tensor(
            m.key,
            shape,
            dtype,
            blob,
            data_start,
            data_start + m.csize,
            "deflate",
            skip,
            fortran,
            crc32=m.crc,
        )
    if m.usize != skip + tensor.nbytes:
        raise FormatError(f"{where}: holds {m.usize} bytes, header says {skip + tensor.nbytes}")
    return tensor


def _parse_npy(buf: bytes, where: str) -> tuple[int, tuple[int, ...], bool, np.dtype] | int:
    """``(header length, shape, fortran order, dtype)``, or how many bytes it needs."""
    if len(buf) < 12:
        return 12
    if buf[:6] != b"\x93NUMPY":
        raise FormatError(f"{where}: not a .npy array")
    major = buf[6]
    if major == 1:
        (length,), start = struct.unpack_from("<H", buf, 8), 10
    elif major in (2, 3):
        (length,), start = struct.unpack_from("<L", buf, 8), 12
    else:
        raise FormatError(f"{where}: unsupported .npy version {major}")
    if length > _NPY_MAX_HEADER:
        raise FormatError(f"{where}: implausible .npy header length {length}")
    if len(buf) < start + length:
        return start + length
    try:
        text = buf[start : start + length].decode("utf-8" if major == 3 else "latin1")
        header = ast.literal_eval(text)
        dtype = np.lib.format.descr_to_dtype(header["descr"])
        shape = tuple(int(d) for d in header["shape"])
        fortran = bool(header["fortran_order"]) and len(shape) > 1
    except (ValueError, SyntaxError, KeyError, TypeError) as exc:
        raise FormatError(f"{where}: malformed .npy header") from exc
    if dtype.hasobject:
        raise FormatError(f"{where}: object arrays need pickle, which this reader never runs")
    return start + length, shape, fortran, dtype
