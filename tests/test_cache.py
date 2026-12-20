import errno
import io
import json
import mmap
import os
import subprocess
import sys
import textwrap
import time
import warnings
from collections.abc import Buffer, Mapping
from pathlib import Path
from typing import Any

import ml_dtypes
import numpy as np
import obstore
import pytest
from obstore.store import MemoryStore as ObstoreMemoryStore

import tensorferry as tf
from tensorferry.cache import _place, _Ranges, _segment, default_cache_dir, parse_bytes, resolve_cache
from tests._files import RecordingStore, safetensors_bytes, seed_hf_cache

# The tensors exceed the header prefetch so their reads are observable.
WEIGHTS = {
    "a": np.arange(1 << 19, dtype=np.float32) / 64,
    "b": -np.arange(1 << 19, dtype=np.float32) / 64,
}
BF16 = {k: v.astype(ml_dtypes.bfloat16) for k, v in WEIGHTS.items()}
SRC = str(Path(tf.__file__).resolve().parents[1])


class Remote(RecordingStore):
    url = "mem://remote"

    def __init__(self, files: Mapping[str, bytes]) -> None:
        super().__init__(files)
        self.versions = dict.fromkeys(files, 1)
        self.stats = 0

    def stat(self, name: str) -> tuple[int, str]:
        self.stats += 1
        return self.size(name), str(self.versions[name])

    def replace(self, name: str, data: bytes) -> None:
        self.files[name] = data
        self.versions[name] += 1


class Unreachable:
    def fetch(self, name: str, start: int, stop: int) -> Buffer:
        raise ConnectionError("offline")

    def size(self, name: str) -> int:
        raise ConnectionError("offline")


def _remote(**files: dict[str, np.ndarray]) -> Remote:
    return Remote({f"{k}.safetensors": safetensors_bytes(v) for k, v in files.items()})


def _npz(arrays: Mapping[str, np.ndarray]) -> bytes:
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)  # ty: ignore[invalid-argument-type]
    return buffer.getvalue()


def _check(got: Mapping[str, Any], want: Mapping[str, np.ndarray] = WEIGHTS) -> None:
    assert list(got) == list(want)
    for key, value in want.items():
        array = np.asarray(got[key])
        assert (array.dtype, array.shape) == (value.dtype, value.shape)
        assert array.tobytes() == value.tobytes()


def _entries(root: Path, kind: str = "sources") -> list[Path]:
    layout = root / "v1"
    folders = [p.parent for p in layout.rglob("state.json")] if layout.is_dir() else []
    return sorted(f for f in folders if f.name.startswith("arrays-") == (kind == "arrays"))


def _states(root: Path, kind: str = "sources") -> list[dict[str, Any]]:
    return [json.loads((f / "state.json").read_text()) for f in _entries(root, kind)]


def _kept(root: Path) -> list[Path]:
    return [f / "data.safetensors" for f in _entries(root, "arrays")]


def _held(root: Path, kind: str = "sources") -> list[str]:
    return sorted(s["name"] for s in _states(root, kind) if s["ranges"] == [[0, s["size"]]])


def _mapped(array: np.ndarray) -> bool:
    base: object = array
    while isinstance(base, np.ndarray) and base.base is not None:
        base = base.base
    return isinstance(getattr(base, "obj", base), mmap.mmap)


def test_device_arrays_are_read_straight_from_the_copy(tmp_path):
    jax = pytest.importorskip("jax")
    import tensorferry.jax as tfj

    remote = _remote(m=WEIGHTS)
    tree = {k: jax.ShapeDtypeStruct(v.shape, v.dtype) for k, v in WEIGHTS.items()}
    store = tf.CachedStore(remote, tmp_path)
    _check(tfj.load(tree, "m.safetensors", store=store).result())
    store.flush()
    remote.reads.clear()
    _check(tfj.load(tree, "m.safetensors", store=tf.CachedStore(remote, tmp_path)).result())
    assert remote.reads == []


def test_a_copy_is_valid_in_a_mount_that_numbers_its_files_differently(tmp_path, monkeypatch):
    remote = _remote(m=WEIGHTS)
    store = tf.CachedStore(remote, tmp_path)
    tf.load_arrays("m.safetensors", store=store).result()
    store.flush()
    [before] = _states(tmp_path)
    real = os.fstat

    def other_mount(fd: int) -> os.stat_result:
        st = real(fd)
        return os.stat_result(
            (
                st.st_mode,
                st.st_ino + 10**6,
                st.st_dev,
                *(getattr(st, f"st_{f}") for f in ("nlink", "uid", "gid", "size", "atime", "mtime", "ctime")),
            )
        )

    monkeypatch.setattr(os, "fstat", other_mount)
    remote.reads.clear()
    _check(tf.load_arrays("m.safetensors", store=tf.CachedStore(remote, tmp_path)).result())
    assert remote.reads == []
    assert _states(tmp_path) == [before]


def test_a_copy_without_a_generation_is_made_afresh(tmp_path):
    remote = _remote(m=WEIGHTS)
    store = tf.CachedStore(remote, tmp_path)
    tf.load_arrays("m.safetensors", store=store).result()
    store.flush()
    [folder] = _entries(tmp_path)
    state = json.loads((folder / "state.json").read_text())
    legacy = {k: v for k, v in state.items() if k != "generation"} | {"inode": 4242}
    (folder / "state.json").write_text(json.dumps(legacy))
    remote.reads.clear()
    _check(tf.load_arrays("m.safetensors", store=tf.CachedStore(remote, tmp_path)).result())
    assert remote.reads
    [renewed] = _states(tmp_path)
    assert renewed["generation"] != state["generation"]
    assert "inode" not in renewed


def test_a_revalidating_cache_asks_once_per_file_per_process(tmp_path):
    remote = _remote(m=WEIGHTS)
    store = tf.CachedStore(remote, tf.Cache(tmp_path, revalidate=True))
    for _ in range(3):
        tf.load_arrays("m.safetensors", store=store).result()
    assert remote.stats == 1


def test_a_copy_is_trusted_offline_and_a_change_noticed_only_when_revalidating(tmp_path):
    remote = _remote(m=WEIGHTS)
    store = tf.CachedStore(remote, tmp_path)
    tf.load_arrays("m.safetensors", store=store).result()
    store.flush()
    changed = {k: v + 1 for k, v in WEIGHTS.items()}
    remote.replace("m.safetensors", safetensors_bytes(changed))
    offline = tf.CachedStore(Unreachable(), tmp_path, namespace=remote.url)
    got = tf.load_arrays("m.safetensors", store=offline).result()
    _check(got)
    assert all(_mapped(a) for a in got.values())
    checking = tf.CachedStore(remote, tf.Cache(tmp_path, revalidate=True))
    _check(tf.load_arrays("m.safetensors", store=checking).result(), changed)
    checking.flush()
    [state] = _states(tmp_path)
    assert state["version"] == "2"
    remote.reads.clear()
    _check(tf.load_arrays("m.safetensors", store=tf.CachedStore(remote, tmp_path)).result(), changed)
    assert remote.reads == []


def test_what_a_load_reads_is_cached_and_the_rest_fetched_later(tmp_path):
    remote = _remote(m=WEIGHTS)
    store = tf.CachedStore(remote, tmp_path)
    _check(tf.load_arrays("m.safetensors", store=store, names=["a"]).result(), {"a": WEIGHTS["a"]})
    store.flush()
    b = tf.index("m.safetensors", store=remote)["b"]
    remote.reads.clear()
    _check(tf.load_arrays("m.safetensors", store=tf.CachedStore(remote, tmp_path)).result())
    assert [(start, stop) for _, start, stop in remote.reads] == [(b.start, b.stop)]


def test_a_local_copy_is_adopted_without_a_second_copy(tmp_path):
    data = safetensors_bytes(WEIGHTS)
    remote = Remote({"m.safetensors": data})
    local = tmp_path / "weights" / "m.safetensors"
    local.parent.mkdir()
    local.write_bytes(data)
    local.chmod(0o444)
    cache = tf.Cache(tmp_path / "cache")
    folder = cache.adopt(tf.Blob(remote, "m.safetensors"), local)
    assert (folder / "data").stat().st_ino == local.stat().st_ino
    got = tf.load_arrays("m.safetensors", store=tf.CachedStore(remote, cache)).result()
    _check(got)
    assert remote.reads == []
    assert all(_mapped(a) for a in got.values())
    local.chmod(0o644)
    local.write_bytes(data[:-8])
    with pytest.raises(ValueError, match="bytes"):
        cache.adopt(tf.Blob(remote, "m.safetensors"), local, link=False)


def test_two_files_sharing_a_folder_never_read_each_other(tmp_path):
    first, second = safetensors_bytes(WEIGHTS), safetensors_bytes({k: v + 1 for k, v in WEIGHTS.items()})
    assert len(first) == len(second)
    plain = RecordingStore({"a//m.safetensors": first, "a/m.safetensors": second})
    cache = tf.Cache(tmp_path)
    for name, want in [("a//m.safetensors", WEIGHTS), ("a/m.safetensors", {k: v + 1 for k, v in WEIGHTS.items()})] * 2:
        store = tf.CachedStore(plain, cache, namespace="plain")
        _check(tf.load_arrays(name, store=store).result(), want)
        store.flush()
    assert len(_entries(tmp_path)) == 1


def test_a_revalidating_cache_passes_stores_without_versions_through(tmp_path):
    plain = RecordingStore({"m.safetensors": safetensors_bytes(WEIGHTS)})
    with pytest.raises(TypeError, match="namespace"):
        tf.CachedStore(plain, tmp_path)
    store = tf.CachedStore(plain, tf.Cache(tmp_path / "checked", revalidate=True), namespace="plain")
    with pytest.warns(RuntimeWarning, match="no file versions"):
        _check(tf.load_arrays("m.safetensors", store=store).result())
    assert not _entries(tmp_path / "checked")


def test_the_least_recently_used_files_make_room(tmp_path):
    remote = _remote(m0=WEIGHTS, m1=WEIGHTS, m2=WEIGHTS)
    size = remote.size("m0.safetensors")
    store = tf.CachedStore(remote, tf.Cache(tmp_path, max_bytes=2 * size + (64 << 10)))
    for name in ("m0.safetensors", "m1.safetensors", "m2.safetensors"):
        tf.load_arrays(name, store=store).result()
        store.flush()
    assert _held(tmp_path) == ["m1.safetensors", "m2.safetensors"]

    small = tf.CachedStore(remote, tf.Cache(tmp_path / "small", max_bytes=size // 2))
    _check(tf.load_arrays("m0.safetensors", store=small).result())
    assert not _entries(tmp_path / "small")


def test_a_failed_write_stops_caching_not_the_load(tmp_path, monkeypatch):
    def full(*_: Any) -> int:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "pwrite", full)
    remote = _remote(m=WEIGHTS)
    store = tf.CachedStore(remote, tmp_path)
    with pytest.warns(RuntimeWarning, match="No space left"):
        _check(tf.load_arrays("m.safetensors", store=store).result())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _check(tf.load_arrays("m.safetensors", store=store).result())
    store.flush()
    assert [s["ranges"] for s in _states(tmp_path)] == [[]]


def test_a_copy_evicted_elsewhere_is_left_alone_then_cached_afresh(tmp_path):
    remote = _remote(m=WEIGHTS)
    filling = tf.CachedStore(remote, tmp_path)
    tf.load_arrays("m.safetensors", store=filling, names=["a"]).result()
    filling.flush()
    tf.Cache(tmp_path).clear()
    _check(tf.load_arrays("m.safetensors", store=filling).result())
    filling.flush()
    assert _states(tmp_path) == []
    _check(tf.load_arrays("m.safetensors", store=filling).result())
    filling.flush()
    assert _held(tmp_path) == ["m.safetensors"]


def _script(remote: Path, cache: Path, log: Path, body: str) -> str:
    return textwrap.dedent(f"""
        import sys, time
        sys.path.insert(0, {SRC!r})
        import tensorferry as tf

        class Remote(tf.LocalStore):
            url = "test://remote"

            def fetch(self, name, start, stop):
                time.sleep(0.05)  # a slow network
                data = super().fetch(name, start, stop)
                with open({str(log)!r}, "a") as f:
                    f.write(f"{{len(data)}}\\n")
                return data

        remote = Remote({str(remote)!r})
        cache = {str(cache)!r}
    """) + textwrap.dedent(body)


def _logged(log: Path) -> int:
    return sum(int(n) for n in log.read_text().split()) if log.exists() else 0


def _race(code: str) -> list[str]:
    runs = [subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True) for _ in range(2)]
    outputs = [run.communicate(timeout=120)[0].strip() for run in runs]
    assert all(run.returncode == 0 for run in runs)
    return outputs


def test_what_was_written_is_recorded_at_exit(tmp_path):
    (tmp_path / "remote").mkdir()
    path = tmp_path / "remote" / "m.safetensors"
    path.write_bytes(safetensors_bytes(WEIGHTS))
    log = tmp_path / "fetched.log"
    code = _script(
        path.parent,
        tmp_path / "cache",
        log,
        """
        store = tf.CachedStore(remote, cache)
        tf.load_arrays("m.safetensors", store=store).result()  # and exit at once
    """,
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)
    assert _logged(log) >= path.stat().st_size
    assert _held(tmp_path / "cache") == ["m.safetensors"]


def test_processes_share_one_download(tmp_path):
    (tmp_path / "remote").mkdir()
    path = tmp_path / "remote" / "m.safetensors"
    path.write_bytes(safetensors_bytes(WEIGHTS))
    log = tmp_path / "fetched.log"
    start_at = time.time() + 2.0
    code = _script(
        path.parent,
        tmp_path / "cache",
        log,
        f"""
        store = tf.CachedStore(remote, cache)
        while time.time() < {start_at}:
            time.sleep(0.01)
        loader = tf.StreamingLoader(chunk_bytes=1 << 20)
        got = tf.load_arrays("m.safetensors", store=store, loader=loader).result()
        print(float(got["a"].sum() - got["b"].sum()))
    """,
    )
    outputs = _race(code)
    assert outputs[0] == outputs[1] == str(float(2 * WEIGHTS["a"].sum()))
    size = path.stat().st_size
    assert size <= _logged(log) < 1.5 * size


def _tree() -> dict[str, Any]:
    jax = pytest.importorskip("jax")
    return {k: jax.ShapeDtypeStruct(v.shape, v.dtype) for k, v in WEIGHTS.items()}


def _load_cast(remote: Remote, cache: Any, **kw: Any) -> dict[str, Any]:
    tree = _tree()
    import tensorferry.jax as tfj

    kw = {"device": "host", "dtype": ml_dtypes.bfloat16} | kw
    return tfj.load(tree, "m.safetensors", store=remote, cache=cache, **kw).result()


def test_cast_arrays_are_kept_at_their_final_size(tmp_path):
    remote = _remote(m=WEIGHTS)
    cache = tf.Cache(tmp_path)
    _check(_load_cast(remote, cache), BF16)
    cache.flush()
    [data] = _kept(tmp_path)
    assert data.stat().st_size < 0.6 * remote.size("m.safetensors")
    [sources] = _states(tmp_path)
    assert _Ranges(sources["ranges"]).total <= 1 << 20

    remote.reads.clear()
    got = _load_cast(remote, tf.Cache(tmp_path))
    _check(got, BF16)
    assert remote.reads == []
    assert all(_mapped(a) for a in got.values())
    _check(_load_cast(remote, tf.Cache(tmp_path), device=None), BF16)
    assert remote.reads == []
    f16 = {k: v.astype(np.float16) for k, v in WEIGHTS.items()}
    _check(_load_cast(remote, tf.Cache(tmp_path), dtype=np.float16), f16)
    assert len(_kept(tmp_path)) == 2


def test_the_kept_file_is_aligned_valid_safetensors(tmp_path):
    import safetensors

    cache = tf.Cache(tmp_path)
    _load_cast(_remote(m=WEIGHTS), cache, dtype=np.float16)
    cache.flush()
    [data] = _kept(tmp_path)
    with safetensors.safe_open(str(data), framework="numpy") as handle:
        for key, value in WEIGHTS.items():
            np.testing.assert_array_equal(handle.get_tensor(f"['{key}']"), value.astype(np.float16))
    assert all(t.start % 64 == 0 for t in tf.index(data).values())


def test_arrays_used_as_stored_are_not_kept_again(tmp_path):
    remote = _remote(m=WEIGHTS)
    _check(tf.load_arrays("m.safetensors", store=remote, cache=tf.Cache(tmp_path)).result())
    assert not _entries(tmp_path, "arrays")


def test_deflated_members_are_kept_inflated(tmp_path):
    rng = np.random.default_rng(0)
    arrays = {"x": rng.standard_normal(1 << 18).astype(np.float32), "ids": np.arange(1000)}
    remote = Remote({"m.npz": _npz(arrays)})
    cache = tf.Cache(tmp_path)
    _check(tf.load_arrays("m.npz", store=remote, cache=cache).result(), arrays)
    cache.flush()
    remote.reads.clear()
    got = tf.load_arrays("m.npz", store=remote, cache=tf.Cache(tmp_path)).result()
    _check(got, arrays)
    assert remote.reads == []
    assert all(_mapped(a) for a in got.values())


def test_a_changed_source_makes_its_arrays_afresh(tmp_path):
    remote = _remote(m=WEIGHTS)
    _check(_load_cast(remote, tf.Cache(tmp_path, revalidate=True)), BF16)
    changed = {k: v * 2 for k, v in WEIGHTS.items()}
    remote.replace("m.safetensors", safetensors_bytes(changed))
    fresh = tf.Cache(tmp_path, revalidate=True)
    _check(_load_cast(remote, fresh), {k: v.astype(ml_dtypes.bfloat16) for k, v in changed.items()})


def test_arrays_kept_before_an_interruption_are_reused(tmp_path):
    remote = _remote(m=WEIGHTS)
    _load_cast(remote, tf.Cache(tmp_path))
    tf.Cache(tmp_path).flush()
    # An unflushed range simulates a writer crash.
    [path] = [f / "state.json" for f in _entries(tmp_path, "arrays")]
    state = json.loads(path.read_text())
    state["ranges"] = [[0, tf.index(path.parent / "data.safetensors")["['b']"].start]]
    path.write_text(json.dumps(state))
    b = tf.index("m.safetensors", store=remote)["b"]
    remote.reads.clear()
    _check(_load_cast(remote, tf.Cache(tmp_path)), BF16)
    assert [(start, stop) for _, start, stop in remote.reads] == [(b.start, b.stop)]


def test_a_loader_without_a_sink_reads_kept_arrays_but_adds_none(tmp_path):
    class Plain:
        def __call__(self, plan: Any, backend: Any, *, cancel: Any = None) -> Any:
            return tf.StreamingLoader()(plan, backend, cancel=cancel)

    remote = _remote(m=WEIGHTS)
    _load_cast(remote, tf.Cache(tmp_path), loader=Plain())
    tf.Cache(tmp_path).flush()
    assert _held(tmp_path, "arrays") == []
    _load_cast(remote, tf.Cache(tmp_path))
    tf.Cache(tmp_path).flush()
    remote.reads.clear()
    _check(_load_cast(remote, tf.Cache(tmp_path), loader=Plain()), BF16)
    assert remote.reads == []


def test_torch_casts_are_kept_too(tmp_path):
    torch = pytest.importorskip("torch")
    import tensorferry.torch as tft

    remote = _remote(m=WEIGHTS)
    template = {k: torch.empty(v.shape, device="meta") for k, v in WEIGHTS.items()}

    def load() -> dict[str, Any]:
        cache = tf.Cache(tmp_path)
        return tft.load_state_dict(
            template, "m.safetensors", store=remote, dtype=torch.bfloat16, device="cpu", cache=cache
        ).result()

    load()
    tf.Cache(tmp_path).flush()
    remote.reads.clear()
    got = load()
    assert remote.reads == []
    for key, value in BF16.items():
        assert got[key].dtype == torch.bfloat16
        assert got[key].view(torch.int16).numpy().tobytes() == value.tobytes()


def test_processes_make_the_arrays_once(tmp_path):
    (tmp_path / "remote").mkdir()
    path = tmp_path / "remote" / "m.npz"
    rng = np.random.default_rng(0)
    path.write_bytes(_npz({f"x{i}": rng.standard_normal(1 << 19).astype(np.float32) for i in range(2)}))
    log = tmp_path / "fetched.log"
    start_at = time.time() + 2.0
    code = _script(
        path.parent,
        tmp_path / "cache",
        log,
        f"""
        while time.time() < {start_at}:
            time.sleep(0.01)
        loader = tf.StreamingLoader(chunk_bytes=1 << 20)
        got = tf.load_arrays("m.npz", store=remote, loader=loader, cache=cache).result()
        print(float(got["x0"].sum() + got["x1"].sum()))
    """,
    )
    outputs = _race(code)
    assert outputs[0] == outputs[1]
    size = path.stat().st_size
    assert size <= _logged(log) < 1.5 * size


def test_default_cache_reuses_remote_ranges_and_honors_opt_out(monkeypatch):
    remote = _remote(m=WEIGHTS)
    name = "m.safetensors"
    _check(tf.load_arrays(name, store=remote).result())
    assert remote.reads
    remote.reads.clear()
    assert set(tf.index(name, store=remote)) == set(WEIGHTS)
    _check(tf.load_arrays(name, store=remote).result())
    assert remote.reads == []

    tf.index(name, store=remote, cache=False)
    assert remote.reads
    remote.reads.clear()
    monkeypatch.setenv("TENSORFERRY_CACHE", "off")
    _check(tf.load_arrays(name, store=remote).result())
    assert remote.reads


def test_load_without_a_usable_default_cache(tmp_path, monkeypatch):
    blocked = tmp_path / "file"
    blocked.touch()
    monkeypatch.setenv("XDG_CACHE_HOME", str(blocked))
    remote = _remote(m=WEIGHTS)
    _check(tf.load_arrays("m.safetensors", store=remote).result())
    with pytest.raises(NotADirectoryError):
        tf.load_arrays("m.safetensors", store=remote, cache=True)


def test_default_cache_allows_range_reads_when_metadata_is_unavailable(monkeypatch):
    remote = _remote(m=WEIGHTS)

    def deny_stat(name):
        raise PermissionError(name)

    monkeypatch.setattr(remote, "stat", deny_stat)
    _check(tf.load_arrays("m.safetensors", store=remote).result())


def test_what_cache_means(tmp_path, monkeypatch):
    remote = _remote(m=WEIGHTS)
    monkeypatch.setenv("TENSORFERRY_CACHE", str(tmp_path / "env"))
    _load_cast(remote, None)
    assert len(_entries(tmp_path / "env", "arrays")) == 1
    _load_cast(remote, False, dtype=np.float16)
    assert len(_entries(tmp_path / "env", "arrays")) == 1
    with pytest.raises(TypeError, match="cache="):
        tf.load_arrays("m.safetensors", store=remote, cache=3)  # ty: ignore[invalid-argument-type]
    monkeypatch.delenv("TENSORFERRY_CACHE")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert default_cache_dir() == tmp_path / "xdg" / "tensorferry"
    assert tf.Cache().root == (tmp_path / "xdg" / "tensorferry").resolve()
    _load_cast(remote, True)
    assert len(_entries(tmp_path / "xdg" / "tensorferry", "arrays")) == 1
    monkeypatch.setenv("TENSORFERRY_CACHE", "1")
    _load_cast(remote, None, dtype=np.float16)
    assert len(_entries(tmp_path / "xdg" / "tensorferry", "arrays")) == 2
    for off in ("0", "false", ""):
        monkeypatch.setenv("TENSORFERRY_CACHE", off)
        assert resolve_cache(None) is None
    for value in (None, "", "relative/path"):
        if value is None:
            monkeypatch.delenv("XDG_CACHE_HOME")
        else:
            monkeypatch.setenv("XDG_CACHE_HOME", value)
        assert default_cache_dir() == Path.home() / ".cache" / "tensorferry"


def test_remote_stores_are_wrapped_and_local_ones_not(tmp_path):
    cache = tf.Cache(tmp_path)
    remote = tf.resolve(f"memory:///{tmp_path.name}/m.safetensors")
    local = tf.resolve(tmp_path / "m.safetensors")
    assert isinstance(cache.wrap(remote).store, tf.CachedStore)
    assert cache.wrap(remote).store is cache.wrap(remote).store
    assert cache.wrap(local) is local
    assert tf.Cache(tmp_path, sources=False).wrap(remote) is remote


def test_folders_follow_the_sources_urls_under_a_layout_version(tmp_path):
    remote = _remote(m=WEIGHTS)
    cache = tf.Cache(tmp_path)
    _load_cast(remote, cache)
    cache.flush()
    model = tmp_path / "v1" / "mem" / "remote"
    assert (model / "m.safetensors" / "data").is_file()
    [kept] = _entries(tmp_path, "arrays")
    assert kept.parent == model
    assert (kept / "data.safetensors").is_file()
    assert _place("s3://b/../x", "state.json").parts[:3] == ("s3", "b", _segment(".."))
    assert _segment("state.json") != "state.json"
    assert _segment("arrays-0123") != "arrays-0123"
    assert len(_segment("x" * 300)) < 100


def test_ranges():
    r = _Ranges([[10, 20], [30, 40]])
    assert r.gaps(0, 50) == [(0, 10), (20, 30), (40, 50)]
    assert r.gaps(12, 18) == []
    assert r.covers(12, 18)
    assert not r.covers(15, 35)
    r.add(20, 30)
    assert r.spans() == [[10, 40]]
    assert r.total == 30
    r.add(0, 5)
    r.add(45, 50)
    r.add(3, 47)
    assert r.spans() == [[0, 50]]


def test_parse_bytes():
    assert parse_bytes("50G") == parse_bytes("50GiB") == 50 << 30
    assert parse_bytes("1.5M") == 3 << 19
    assert parse_bytes("1000") == 1000
    assert parse_bytes(None) is None


def _mock_hf_remote(monkeypatch: pytest.MonkeyPatch, target_url: str) -> tuple[ObstoreMemoryStore, list[str]]:
    backing = ObstoreMemoryStore()
    calls: list[str] = []
    target_store = tf.resolve(f"{target_url}/placeholder").store
    assert isinstance(target_store, tf.ObjectStore)

    def redirect(method_name: str) -> Any:
        real = getattr(obstore, method_name)

        def call(backend: Any, path: str, *args: Any, **kwargs: Any) -> Any:
            if backend is target_store.store:
                calls.append(f"{method_name}:{path}")
                return real(backing, path, *args, **kwargs)
            return real(backend, path, *args, **kwargs)

        return call

    for name in ("get", "get_range", "head"):
        monkeypatch.setattr(obstore, name, redirect(name))
    return backing, calls


def test_hf_serves_from_hf_cache_and_downloads_go_to_tensorferry_cache(tmp_path, monkeypatch):
    hub_cache = tmp_path / "hf_hub"
    tf_cache_dir = tmp_path / "tf_cache"
    monkeypatch.setenv("HF_HUB_CACHE", str(hub_cache))

    repo_url = "hf://org/cache-demo"
    backing, remote_calls = _mock_hf_remote(monkeypatch, repo_url)

    local_bytes = safetensors_bytes(WEIGHTS)
    remote_weights = {k: v + 10.0 for k, v in WEIGHTS.items()}
    remote_bytes = safetensors_bytes(remote_weights)

    seed_hf_cache(hub_cache, "org/cache-demo", "local.safetensors", local_bytes)
    obstore.put(backing, "remote.safetensors", remote_bytes)

    cache = tf.Cache(tf_cache_dir)

    with tf.track_downloads() as progress:
        got_local = tf.load_arrays(f"{repo_url}/local.safetensors", cache=cache).result()
    _check(got_local, WEIGHTS)
    assert all(_mapped(a) for a in got_local.values())
    assert remote_calls == []
    assert progress.snapshot() == (0, 0)
    assert _entries(tf_cache_dir, "sources") == []

    with tf.track_downloads() as progress:
        got_remote = tf.load_arrays(f"{repo_url}/remote.safetensors", cache=cache).result()
    cache.flush()
    _check(got_remote, remote_weights)
    assert remote_calls
    assert progress.snapshot() == (len(remote_bytes), len(remote_bytes))
    assert _held(tf_cache_dir, "sources") == ["remote.safetensors"]
    assert not (hub_cache / "models--org--cache-demo" / "snapshots" / ("a" * 40) / "remote.safetensors").exists()

    remote_calls.clear()
    with tf.track_downloads() as warm:
        got_remote_again = tf.load_arrays(f"{repo_url}/remote.safetensors", cache=tf.Cache(tf_cache_dir)).result()
    _check(got_remote_again, remote_weights)
    assert remote_calls == []
    assert warm.snapshot() == (0, 0)

    # Once present in HF cache too, HF cache takes precedence over tensorferry's cache.
    updated_weights = {k: v + 20.0 for k, v in WEIGHTS.items()}
    seed_hf_cache(hub_cache, "org/cache-demo", "remote.safetensors", safetensors_bytes(updated_weights))
    _check(tf.load_arrays(f"{repo_url}/remote.safetensors", cache=cache).result(), updated_weights)
    assert remote_calls == []


def test_hf_sharded_checkpoint_mixes_hf_cache_and_tensorferry_cache(tmp_path, monkeypatch):
    hub_cache = tmp_path / "hf_hub"
    tf_cache_dir = tmp_path / "tf_cache"
    monkeypatch.setenv("HF_HUB_CACHE", str(hub_cache))

    repo_url = "hf://org/sharded-demo"
    backing, remote_calls = _mock_hf_remote(monkeypatch, repo_url)

    shard1_bytes = safetensors_bytes({"a": WEIGHTS["a"]})
    shard2_bytes = safetensors_bytes({"b": WEIGHTS["b"]})
    index_bytes = json.dumps({"weight_map": {"a": "shard-1.safetensors", "b": "shard-2.safetensors"}}).encode()

    seed_hf_cache(hub_cache, "org/sharded-demo", "model.safetensors.index.json", index_bytes)
    seed_hf_cache(hub_cache, "org/sharded-demo", "shard-1.safetensors", shard1_bytes)
    obstore.put(backing, "shard-2.safetensors", shard2_bytes)

    cache = tf.Cache(tf_cache_dir)
    with tf.track_downloads() as progress:
        got = tf.load_arrays(f"{repo_url}/model.safetensors.index.json", cache=cache).result()
    cache.flush()

    _check(got, WEIGHTS)
    assert all("shard-2.safetensors" in call for call in remote_calls)
    assert progress.snapshot() == (len(shard2_bytes), len(shard2_bytes))
    assert _held(tf_cache_dir, "sources") == ["shard-2.safetensors"]
    assert not (hub_cache / "models--org--sharded-demo" / "snapshots" / ("a" * 40) / "shard-2.safetensors").exists()

    remote_calls.clear()
    with tf.track_downloads() as warm:
        got_again = tf.load_arrays(f"{repo_url}/model.safetensors.index.json", cache=tf.Cache(tf_cache_dir)).result()
    _check(got_again, WEIGHTS)
    assert remote_calls == []
    assert warm.snapshot() == (0, 0)


def test_hf_cached_npz_keeps_inflated_arrays_in_tensorferry_array_cache(tmp_path, monkeypatch):
    hub_cache = tmp_path / "hf_hub"
    tf_cache_dir = tmp_path / "tf_cache"
    monkeypatch.setenv("HF_HUB_CACHE", str(hub_cache))

    for method in ("get", "get_range", "head"):

        def _fail(*args, _method=method, **kwargs):
            raise AssertionError(f"unexpected network call: obstore.{_method}")

        monkeypatch.setattr(obstore, method, _fail)

    v1 = {"x": np.arange(1 << 16, dtype=np.float32)}
    v2 = {"x": np.arange(1 << 16, dtype=np.float32) * 3.0}
    seed_hf_cache(hub_cache, "org/npz-demo", "m.npz", _npz(v1), revision="main", commit="c" * 40)

    url = "hf://org/npz-demo/m.npz"
    cache = tf.Cache(tf_cache_dir)
    _check(tf.load_arrays(url, cache=cache).result(), v1)
    cache.flush()

    assert _entries(tf_cache_dir, "sources") == []
    assert len(_entries(tf_cache_dir, "arrays")) == 1

    got = tf.load_arrays(url, cache=tf.Cache(tf_cache_dir)).result()
    _check(got, v1)
    assert all(_mapped(a) for a in got.values())

    seed_hf_cache(hub_cache, "org/npz-demo", "m.npz", _npz(v2), revision="main", commit="d" * 40)
    _check(tf.load_arrays(url, cache=tf.Cache(tf_cache_dir)).result(), v2)
