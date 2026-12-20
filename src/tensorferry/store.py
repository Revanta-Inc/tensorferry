import contextlib
import mmap
import os
import posixpath
import re
from collections.abc import Buffer, Callable, Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, Protocol, runtime_checkable
from urllib.parse import quote, unquote

import numpy as np
import obstore.store

from tensorferry._version import __version__
from tensorferry.progress import _download, _record_read

__all__ = [
    "Blob",
    "CallbackStore",
    "FsspecStore",
    "LocalStore",
    "MemoryStore",
    "ObjectStore",
    "Store",
    "StoreLike",
    "as_store",
    "default_user_agent",
    "exists",
    "hub_token",
    "hub_url",
    "is_url",
    "join",
    "resolve",
    "set_user_agent",
    "user_agent",
]


_DEFAULT_USER_AGENT: str = f"tensorferry/{__version__}"
_user_agent_override: str | None = None


def default_user_agent() -> str:
    """Default HTTP User-Agent string identifying this tensorferry release."""
    return _DEFAULT_USER_AGENT


def _current_user_agent() -> str:
    if _user_agent_override is not None:
        return _user_agent_override
    if env := os.environ.get("TENSORFERRY_USER_AGENT", "").strip():
        return env
    return _DEFAULT_USER_AGENT


def user_agent() -> str:
    """Effective HTTP User-Agent: process override, then ``TENSORFERRY_USER_AGENT``, then default."""
    return _current_user_agent()


def set_user_agent(value: str | None) -> None:
    """Set or reset the process-wide HTTP User-Agent for URL-backed stores.

    Pass ``None`` to clear the override and fall back to ``TENSORFERRY_USER_AGENT``
    or :func:`default_user_agent`.
    """
    global _user_agent_override
    if value is None:
        _user_agent_override = None
        return
    if not isinstance(value, str) or not (cleaned := value.strip()):
        raise ValueError("user_agent must be a non-empty string or None")
    _user_agent_override = cleaned


def _has_header(headers: Mapping[str, Any], name: str) -> bool:
    lower = name.lower()
    return any(k.lower() == lower for k in headers)


@runtime_checkable
class Store(Protocol):
    """Reads use half-open byte ranges. A short read is valid only at end of file."""

    def fetch(self, name: str, start: int, stop: int) -> Buffer: ...

    def size(self, name: str) -> int: ...


@dataclass(frozen=True, slots=True)
class Blob:
    store: Store
    name: str

    def __str__(self) -> str:
        return self.name

    def size(self) -> int:
        return int(self.store.size(self.name))

    def fetch(self, start: int, stop: int) -> np.ndarray:
        if stop <= start:
            return np.empty(0, np.uint8)
        return np.frombuffer(self.store.fetch(self.name, start, stop), np.uint8)

    def fetch_exact(self, start: int, stop: int) -> np.ndarray:
        data = self.fetch(start, stop)
        if data.size != max(0, stop - start):
            raise EOFError(f"{self}: wanted bytes [{start}, {stop}), the file ends at {start + data.size}")
        return data

    def can(self, method: str) -> bool:
        if not hasattr(self.store, method):
            return False
        offers = getattr(self.store, "offers", None)
        return offers is None or bool(offers(self.name, method))

    def read_into(self, start: int, out: np.ndarray) -> None:
        if self.can("fetch_into"):
            getattr(self.store, "fetch_into")(self.name, start, memoryview(out))  # noqa: B009
        else:
            out[...] = self.fetch_exact(start, start + out.size)

    def tail(self, length: int) -> tuple[np.ndarray, int]:
        """The file's last `length` bytes (all of it, if shorter) and its size."""
        if self.can("fetch_tail"):
            data, size = getattr(self.store, "fetch_tail")(self.name, length)  # noqa: B009
            return np.frombuffer(data, np.uint8), int(size)
        size = self.size()
        return self.fetch(max(0, size - length), size), size

    def sibling(self, name: str) -> "Blob":
        return Blob(self.store, posixpath.normpath(posixpath.join(posixpath.dirname(self.name), name)))

    def _remote_bytes(self, start: int, stop: int) -> int:
        fn = getattr(self.store, "_remote_bytes", None)
        return fn(self.name, start, stop) if fn is not None else 0


def _stat_file(path: Path) -> tuple[int, str]:
    st = path.stat()
    return st.st_size, f"{st.st_mtime_ns}-{st.st_ino}"


def _read_file(path: Path, start: int, out: memoryview) -> int:
    out = out.cast("B")
    if not hasattr(os, "preadv"):  # Windows: no positioned reads
        with path.open("rb", buffering=0) as handle:
            handle.seek(start)
            return handle.readinto(out) or 0
    fd, done = os.open(path, os.O_RDONLY), 0
    try:
        while done < len(out):
            n = os.preadv(fd, [out[done:]], start + done)
            if n == 0:
                break
            done += n
    finally:
        os.close(fd)
    return done


def _fetch_file(path: Path, start: int, stop: int) -> np.ndarray:
    out = np.empty(max(0, stop - start), np.uint8)
    return out[: _read_file(path, start, memoryview(out))]


def _fetch_file_into(path: Path, start: int, out: memoryview) -> None:
    done = _read_file(path, start, out)
    if done != out.nbytes:
        raise EOFError(f"{path}: wanted {out.nbytes} bytes at {start}, got {done}")


def _map_file(path: Path) -> mmap.mmap:
    with path.open("rb") as handle:
        return mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_COPY)


class LocalStore:
    """Reads use independent file offsets. Replacing a file takes effect on the next open."""

    def __init__(self, root: str | os.PathLike[str] = ".") -> None:
        self.root = Path(root).expanduser().resolve()

    def __repr__(self) -> str:
        return f"LocalStore({str(self.root)!r})"

    @property
    def url(self) -> str:
        return self.root.as_uri()

    def stat(self, name: str) -> tuple[int, str]:
        return _stat_file(self.path(name))

    def path(self, name: str) -> Path:
        path = (self.root / name).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f"{name!r} is outside {self.root}")
        return path

    def size(self, name: str) -> int:
        return self.path(name).stat().st_size

    def fetch(self, name: str, start: int, stop: int) -> Buffer:
        return _fetch_file(self.path(name), start, stop)

    def fetch_into(self, name: str, start: int, out: memoryview) -> None:
        _fetch_file_into(self.path(name), start, out)

    def map(self, name: str) -> mmap.mmap:
        return _map_file(self.path(name))


class MemoryStore:
    def __init__(self, files: Mapping[str, Buffer] | None = None) -> None:
        self.files: dict[str, Buffer] = dict(files or {})

    def _view(self, name: str) -> memoryview:
        if name not in self.files:
            raise FileNotFoundError(name)
        return memoryview(self.files[name]).cast("B")

    def fetch(self, name: str, start: int, stop: int) -> Buffer:
        return self._view(name)[start:stop]

    def size(self, name: str) -> int:
        return self._view(name).nbytes


@dataclass(frozen=True, slots=True)
class CallbackStore:
    fetch_fn: Callable[[str, int, int], Buffer]
    size_fn: Callable[[str], int] | None = None

    def fetch(self, name: str, start: int, stop: int) -> Buffer:
        return self.fetch_fn(name, start, stop)

    def size(self, name: str) -> int:
        if self.size_fn is None:
            raise TypeError(f"{name}: this store has no size function, which npz files need")
        return self.size_fn(name)


# Chunk size for obstore streaming reads when download progress is tracked (obstore's default is 10 MiB).
_PROGRESS_CHUNK_BYTES = 512 << 10


class ObjectStore:
    """For ``hf://`` URLs, serves files from the local Hugging Face cache when present and uses the configured token."""

    def __init__(
        self,
        store: Any,
        *,
        token: str | None = None,
        user_agent: str | None = None,
        **config: Any,
    ) -> None:
        # A store built from a URL is named by it, which is what a cache keys on.
        self.url: str | None = None
        self._hub: _HubRef | None = None
        if isinstance(store, str):
            self.url = store.rstrip("/")
            options = dict(config.pop("client_options", None) or {})
            if user_agent is not None:
                if not isinstance(user_agent, str) or not (cleaned := user_agent.strip()):
                    raise ValueError("user_agent must be a non-empty string")
                if "user_agent" in options:
                    raise TypeError("pass either user_agent or client_options['user_agent'], not both")
                options["user_agent"] = cleaned
            elif "user_agent" not in options and not _has_header(options.get("default_headers") or {}, "user-agent"):
                options["user_agent"] = _current_user_agent()
            if store.startswith("hf://"):
                self._hub = _parse_hub_url(store)
                if token := token or hub_token():
                    headers = dict(options.get("default_headers") or {})
                    if not _has_header(headers, "authorization"):
                        headers["authorization"] = f"Bearer {token}"
                    options["default_headers"] = headers
                store = hub_url(store)
            elif token is not None:
                raise TypeError("token applies to hf:// URLs")
            if options:
                config["client_options"] = options
            store = obstore.store.from_url(store, **config)
        elif config or token is not None or user_agent is not None:
            raise TypeError("configuration only applies when `store` is a URL")
        self.store = store
        self._is_remote = not isinstance(store, (obstore.store.LocalStore, obstore.store.MemoryStore))

    def __repr__(self) -> str:
        # By its URL: the underlying store's options may hold a token.
        return f"ObjectStore({self.url!r})" if self.url else f"ObjectStore({self.store!r})"

    def _local_path(self, name: str) -> Path | None:
        return None if self._hub is None else _hub_cache_path(self._hub, name)

    def offers(self, name: str, method: str) -> bool:
        if method in ("map", "fetch_into"):
            return self._local_path(name) is not None
        return method == "fetch_tail"

    def fetch(self, name: str, start: int, stop: int) -> Buffer:
        if stop <= start:
            return b""
        if (local := self._local_path(name)) is not None:
            return _fetch_file(local, start, stop)
        if self._is_remote and _download.get() is not None:
            result = obstore.get(self.store, name, options={"range": (start, stop)})
            stream = result.stream(min_chunk_size=_PROGRESS_CHUNK_BYTES)
            first = next(stream, None)
            if first is None:
                return b""
            _record_read(first)
            span = getattr(result, "range", None)
            expected = stop - start if span is None else span[1] - span[0]
            if len(first) >= expected:
                return first
            out = np.empty(expected, np.uint8)
            at = len(first)
            out[:at] = np.frombuffer(first, np.uint8)
            for chunk in stream:
                _record_read(chunk)
                n = len(chunk)
                if at + n > out.size:
                    grown = np.empty(at + n, np.uint8)
                    grown[:at] = out[:at]
                    out = grown
                out[at : at + n] = np.frombuffer(chunk, np.uint8)
                at += n
            return out[:at]
        data = obstore.get_range(self.store, name, start=start, end=stop)
        if self._is_remote:
            _record_read(data)
        return data

    def fetch_into(self, name: str, start: int, out: memoryview) -> None:
        if (local := self._local_path(name)) is not None:
            _fetch_file_into(local, start, out)
            return
        data = np.frombuffer(self.fetch(name, start, start + out.nbytes), np.uint8)
        if data.size != out.nbytes:
            raise EOFError(f"{name}: wanted {out.nbytes} bytes at {start}, got {data.size}")
        np.frombuffer(out.cast("B"), np.uint8)[...] = data

    def map(self, name: str) -> mmap.mmap:
        if (local := self._local_path(name)) is not None:
            return _map_file(local)
        raise ValueError(f"{name} is not available locally")

    def fetch_tail(self, name: str, length: int) -> tuple[Buffer, int]:
        if (local := self._local_path(name)) is not None:
            size = local.stat().st_size
            return _fetch_file(local, max(0, size - length), size), size
        result = obstore.get(self.store, name, options={"range": {"suffix": length}})
        data = result.bytes()
        if self._is_remote:
            _record_read(data)
        return data, int(result.meta["size"])

    def size(self, name: str) -> int:
        return self.stat(name)[0]

    def stat(self, name: str) -> tuple[int, str | None]:
        if (local := self._local_path(name)) is not None:
            return _stat_file(local)
        meta = obstore.head(self.store, name)
        version = meta.get("version") or meta.get("e_tag")
        return int(meta["size"]), None if version is None else str(version)

    def _remote_bytes(self, name: str, start: int, stop: int) -> int:
        if not self._is_remote or self._local_path(name) is not None:
            return 0
        return max(0, stop - start)


class FsspecStore:
    def __init__(self, fs: Any, root: str = "") -> None:
        self.fs = fs
        self.root = root.rstrip("/")
        protocol = fs.protocol
        self._scheme = protocol if isinstance(protocol, str) else protocol[0]
        self._is_remote = self._scheme not in ("file", "local", "memory")

    def _path(self, name: str) -> str:
        return f"{self.root}/{name}" if self.root else name

    def fetch(self, name: str, start: int, stop: int) -> Buffer:
        data = self.fs.cat_file(self._path(name), start=start, end=stop)
        if self._is_remote:
            _record_read(data)
        return data

    def size(self, name: str) -> int:
        return int(self.fs.size(self._path(name)))

    @property
    def url(self) -> str:
        return f"{self._scheme}://{self.root}"

    def _remote_bytes(self, name: str, start: int, stop: int) -> int:
        return max(0, stop - start) if self._is_remote else 0

    def stat(self, name: str) -> tuple[int, str | None]:
        info = self.fs.info(self._path(name))
        for key in _FSSPEC_VERSIONS:
            if info.get(key):
                return int(info["size"]), str(info[key])
        return int(info["size"]), None


# Where fsspec filesystems report a version, most specific first.
_FSSPEC_VERSIONS = ("generation", "version_id", "VersionId", "etag", "ETag", "md5Hash", "mtime")


# huggingface_hub's URL prefixes for repositories that are not models.
_HUB_KINDS = ("datasets/", "spaces/")
_COMMIT_HASH_RE = re.compile(r"^[0-9a-f]{40}$")


@dataclass(frozen=True, slots=True)
class _HubRef:
    kind: str
    namespace: str
    repo: str
    revision: str
    prefix: tuple[str, ...]


def _parse_hub_url(url: str) -> _HubRef:
    path = url.removeprefix("hf://").strip("/")
    kind = next((prefix for prefix in _HUB_KINDS if path.startswith(prefix)), "")
    parts = path.removeprefix(kind).split("/")
    if len(parts) < 2 or not parts[0] or not parts[1].partition("@")[0]:
        raise ValueError(
            f"{url!r}: an hf:// URL names a repository as <namespace>/<repo>, "
            "e.g. hf://facebook/esm2_t6_8M_UR50D/model.safetensors"
        )
    repo, _, revision = parts[1].partition("@")
    return _HubRef(kind, parts[0], repo, unquote(revision or "main"), tuple(parts[2:]))


def _hub_home() -> Path:
    if home := os.environ.get("HF_HOME", "").strip():
        return Path(home).expanduser()
    cache_home = os.environ.get("XDG_CACHE_HOME", "").strip()
    return (Path(cache_home).expanduser() if cache_home else Path.home() / ".cache") / "huggingface"


def _hub_cache_dir() -> Path:
    for var in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        if value := os.environ.get(var, "").strip():
            return Path(value).expanduser()
    return _hub_home() / "hub"


def _safe_relpath(raw: str) -> str | None:
    if not raw or raw.startswith("/") or "\x00" in raw or "\\" in raw:
        return None
    normalized = posixpath.normpath(raw)
    if normalized in ("", ".", "..") or normalized.startswith(("../", "/")):
        return None
    return normalized


def _hub_cache_path(ref: _HubRef, name: str) -> Path | None:
    if not name or name.startswith("/"):
        return None
    if not (_safe_relpath(ref.namespace) and _safe_relpath(ref.repo)):
        return None
    if not (rel := _safe_relpath(posixpath.join(*ref.prefix, name))):
        return None
    kind_dir = ref.kind.rstrip("/") or "models"
    storage = _hub_cache_dir() / f"{kind_dir}--{ref.namespace}--{ref.repo}"
    revision = ref.revision
    if not _COMMIT_HASH_RE.match(revision):
        if not (ref_rel := _safe_relpath(revision)):
            return None
        ref_path = storage / "refs" / ref_rel
        with contextlib.suppress(OSError, UnicodeDecodeError):
            if ref_path.is_file():
                revision = ref_path.read_text(encoding="utf-8").strip()
    if not (commit := _safe_relpath(revision)):
        return None
    pointer = storage / "snapshots" / commit / rel
    with contextlib.suppress(OSError):
        if pointer.is_file():
            return pointer
    return None


def hub_url(url: str) -> str:
    ref = _parse_hub_url(url)
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    revision = quote(ref.revision, safe="")
    return "/".join([endpoint, f"{ref.kind}{ref.namespace}/{ref.repo}", "resolve", revision, *ref.prefix])


def hub_token() -> str | None:
    if token := os.environ.get("HF_TOKEN", "").strip():
        return token
    home = _hub_home()
    token_path = os.environ.get("HF_TOKEN_PATH", "").strip()
    try:
        return (Path(token_path).expanduser() if token_path else home / "token").read_text().strip() or None
    except OSError:
        return None


# A store, or a bare ``fetch(name, start, stop)`` function to wrap as one.
type StoreLike = Store | Callable[[str, int, int], Buffer]


def as_store(store: StoreLike) -> Store:
    """`store` itself, or a bare ``fetch(name, start, stop)`` function wrapped as one."""
    if isinstance(store, Store):
        return store
    if callable(store):
        return CallbackStore(store)
    raise TypeError(f"expected a Store or a fetch(name, start, stop) function, got {store!r}")


def is_url(location: str | os.PathLike[str]) -> bool:
    text = os.fspath(location)
    return "://" in text and not text.startswith("file://")


def join(base: str | os.PathLike[str], *names: str) -> str | Path:
    text = os.fspath(base)
    if "://" in text:
        return "/".join([text.rstrip("/"), *names])
    return Path(base, *names)


def exists(source: str | os.PathLike[str], *, store: StoreLike | None = None) -> bool:
    """Check a local path or stored object without reading its contents."""
    blob = resolve(source, store)
    try:
        blob.size()
    except FileNotFoundError:
        return False
    return True


def resolve(source: str | os.PathLike[str], store: StoreLike | None = None) -> Blob:
    text = os.fspath(source)
    if store is not None:
        return Blob(as_store(store), text)
    if is_url(text):
        parent, _, name = text.rpartition("/")
        if not name or parent.endswith(":/"):
            raise ValueError(f"{text!r} does not name a file")
        return Blob(_object_store(parent, user_agent()), name)
    path = Path(text.removeprefix("file://")).expanduser().absolute()
    return Blob(_local_store(str(path.parent)), path.name)


@cache
def _object_store(parent: str, ua: str) -> ObjectStore:
    return ObjectStore(parent, user_agent=ua)


@cache
def _local_store(parent: str) -> LocalStore:
    return LocalStore(parent)
