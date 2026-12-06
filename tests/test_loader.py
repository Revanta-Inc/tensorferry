import mmap
import os
import subprocess
import sys
import textwrap
import threading
import time
from concurrent.futures import CancelledError
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import tensorferry as tf
from tensorferry import (
    CheckpointMismatchError,
    Concat,
    NumpyBackend,
    Part,
    Request,
    Stack,
    StreamingLoader,
    Target,
)
from tensorferry.formats import FormatError
from tests._files import RecordingStore, safetensors_bytes, write_safetensors


def _run(requests, source, *, loader=None, backend=None, **plan_kw):
    planned = tf.build_plan(requests, tf.index(source), **plan_kw)
    results = (loader or StreamingLoader())(planned, backend or NumpyBackend())
    return {fill.name: array for fill, array in results}


def _request(i, name, shape, dtype, spec, **kw):
    return Request(i, name, Target(tuple(shape), np.dtype(dtype)), spec, **kw)


def _checkpoint(n=40, seed=0):
    rng = np.random.default_rng(seed)
    sizes = [1, 3, 17, 256, 4096, 70_000, 300_000]
    return {f"t{i:02d}": rng.standard_normal(sizes[i % len(sizes)]).astype(np.float32) for i in range(n)}


def test_stack_concat_and_explicit_parts(tmp_path):
    rng = np.random.default_rng(1)
    layers = {f"layers.{i}.w": rng.standard_normal((4, 5)).astype(np.float32) for i in range(3)}
    halves = {
        "left": rng.standard_normal((4, 2)).astype(np.float32),
        "right": rng.standard_normal((4, 3)).astype(np.float32),
    }
    path = write_safetensors(tmp_path / "m.safetensors", layers | halves)
    requests = [
        _request(0, "stacked", (3, 4, 5), np.float32, Stack(list(layers))),
        _request(1, "stacked_axis1", (4, 3, 5), np.float32, Stack(list(layers), axis=1)),
        _request(2, "fused", (4, 5), np.float32, Concat(["left", "right"], axis=-1)),
        _request(
            3,
            "by_hand",
            (4, 5),
            np.float32,
            [Part("left", (slice(None), slice(0, 2))), Part("right", (slice(None), slice(2, 5)))],
        ),
    ]
    got = _run(requests, path, loader=StreamingLoader(chunk_bytes=64))
    stacked = np.stack(list(layers.values()))
    fused = np.concatenate([halves["left"], halves["right"]], axis=-1)
    np.testing.assert_array_equal(got["stacked"], stacked)
    np.testing.assert_array_equal(got["stacked_axis1"], np.stack(list(layers.values()), axis=1))
    np.testing.assert_array_equal(got["fused"], fused)
    np.testing.assert_array_equal(got["by_hand"], fused)


def test_casts_and_singleton_axes(tmp_path):
    arrays = {"scalar": np.array([2.5], np.float32), "w": np.arange(6, dtype=np.float64)}
    path = write_safetensors(tmp_path / "m.safetensors", arrays)
    requests = [
        _request(0, "scalar", (), np.float32, "scalar"),
        _request(1, "w", (1, 6, 1), np.float16, "w"),
    ]
    got = _run(requests, path)
    assert got["scalar"].shape == ()
    assert float(got["scalar"]) == 2.5
    assert got["w"].dtype == np.float16
    np.testing.assert_array_equal(got["w"].ravel(), arrays["w"].astype(np.float16))


def test_a_budget_smaller_than_one_array_still_finishes(tmp_path):
    layers = {f"layers.{i}.w": np.full((64, 64), i, np.float32) for i in range(8)}
    path = write_safetensors(tmp_path / "m.safetensors", layers)
    requests = [_request(0, "stacked", (8, 64, 64), np.float32, Stack(list(layers)))]
    loader = StreamingLoader(workers=2, chunk_bytes=1024, staging_bytes=1)
    got = _run(requests, path, loader=loader)
    np.testing.assert_array_equal(got["stacked"][:, 0, 0], np.arange(8))


class _ConcurrencyStore(tf.MemoryStore):
    def __init__(self, files: dict[str, bytes], delay: float = 0.02) -> None:
        super().__init__(files)
        self.delay, self.running, self.peak = delay, 0, 0
        self._lock = threading.Lock()

    def fetch(self, name: str, start: int, stop: int):
        if start == 0:
            return super().fetch(name, start, stop)
        with self._lock:
            self.running += 1
            self.peak = max(self.peak, self.running)
        time.sleep(self.delay)
        with self._lock:
            self.running -= 1
        return super().fetch(name, start, stop)


def test_stacked_arrays_beyond_the_staging_budget_still_read_concurrently():
    layers, slots = 16, 4
    arrays = {f"layers.{i}.s{j}": np.full(16 << 10, i, np.float32) for i in range(layers) for j in range(slots)}
    store = _ConcurrencyStore({"m.safetensors": safetensors_bytes(arrays)})
    requests = [
        _request(j, f"s{j}", (layers, 16 << 10), np.float32, Stack([f"layers.{i}.s{j}" for i in range(layers)]))
        for j in range(slots)
    ]
    loader = StreamingLoader(workers=8, chunk_bytes=64 << 10, staging_bytes=layers * (64 << 10))
    results = loader(tf.build_plan(requests, tf.index("m.safetensors", store=store)), NumpyBackend())
    got = {fill.name: array for fill, array in results}
    for j in range(slots):
        np.testing.assert_array_equal(got[f"s{j}"][:, 0], np.arange(layers))
    assert store.peak >= 4, f"reads ran {store.peak} at a time"


def test_every_mismatch_is_reported_before_any_data_is_read():
    arrays = {"a": np.zeros((2, 3), np.float32), "b": np.zeros(4, np.float32), "extra": np.ones(1)}
    store = RecordingStore({"m.safetensors": safetensors_bytes(arrays)})
    requests = [
        _request(0, "a", (3, 2), np.float32, "a"),
        _request(1, "b", (4,), np.float32, "b"),
        _request(2, "gone", (4,), np.float32, "gone"),
    ]
    with pytest.raises(CheckpointMismatchError) as caught:
        tf.build_plan(requests, tf.index("m.safetensors", store=store))
    message = str(caught.value)
    assert "gone" in message
    assert "extra" in message
    assert "a (2, 3) != (3, 2)" in message
    assert store.reads == [("m.safetensors", 0, 1 << 20)]


def test_non_strict_drops_what_is_missing_and_scope_bounds_unexpected(tmp_path):
    arrays = {"enc.w": np.ones(3, np.float32), "dec.w": np.zeros(3, np.float32)}
    path = write_safetensors(tmp_path / "m.safetensors", arrays)
    requests = [_request(0, "w", (3,), np.float32, "enc.w")]
    assert set(_run(requests, path, scope="enc.")) == {"w"}
    with pytest.raises(CheckpointMismatchError, match=r"dec\.w"):
        _run(requests, path)
    loose = [*requests, _request(1, "gone", (1,), np.float32, "gone")]
    assert set(_run(loose, path, strict=False)) == {"w"}


class _TaggingBackend:
    def __init__(self):
        self.given, self.finished = {}, []
        self.lock = threading.Lock()

    def host_buffer(self, target):
        buffer = np.empty(target.shape, target.dtype)
        with self.lock:
            self.given[id(buffer)] = target
        return buffer

    def finish(self, target, buffer):
        with self.lock:
            assert self.given[id(buffer)] is target
            self.finished.append(target)
        return ("finished", buffer.copy())


def test_the_backend_supplies_buffers_and_finishes_each_array_once(tmp_path):
    arrays = _checkpoint(12)
    path = write_safetensors(tmp_path / "m.safetensors", arrays)
    requests = [_request(i, k, a.shape, a.dtype, k) for i, (k, a) in enumerate(arrays.items())]
    backend = _TaggingBackend()
    got = _run(requests, path, backend=backend, loader=StreamingLoader(chunk_bytes=4096))
    assert len(backend.finished) == len(arrays)
    for key, array in arrays.items():
        tag, value = got[key]
        assert tag == "finished"
        np.testing.assert_array_equal(value, array)


def test_a_backend_buffer_of_the_wrong_kind_is_rejected(tmp_path):
    class Wrong(NumpyBackend):
        def host_buffer(self, target):
            return np.empty(target.shape, np.float64)

    path = write_safetensors(tmp_path / "m.safetensors", {"w": np.ones(3, np.float32)})
    unmapped = StreamingLoader(map_local=False)
    with pytest.raises(TypeError, match="host buffer"):
        _run([_request(0, "w", (3,), np.float32, "w")], path, backend=Wrong(), loader=unmapped)


def test_store_errors_propagate(tmp_path):
    data = safetensors_bytes(_checkpoint(6))

    def fetch(name, start, stop):
        if start > 0:
            raise OSError("bucket on fire")
        return data[start:stop]

    with pytest.raises(OSError, match="bucket on fire"):
        tf.load_arrays("m.safetensors", store=fetch).result()


def test_plain_function_store_and_in_memory_sources():
    arrays = _checkpoint(5)
    data = safetensors_bytes(arrays)
    got = tf.load_arrays("m.safetensors", store=lambda name, a, b: data[a:b]).result()
    for key, array in arrays.items():
        np.testing.assert_array_equal(got[key], array)
    merged = tf.load_arrays(
        [{"x": np.arange(3)}, tf.Blob(tf.MemoryStore({"m.safetensors": data}), "m.safetensors")]
    ).result()
    assert list(merged) == ["x", *arrays]


def test_background_load_exposes_shape_and_progress():
    arrays = _checkpoint(8)
    gate = threading.Event()
    store = RecordingStore({"m.safetensors": safetensors_bytes(arrays)}, gate=gate)
    pending = tf.load_arrays("m.safetensors", store=store)
    shape = pending.shape
    assert shape["t00"] == Target(arrays["t00"].shape, arrays["t00"].dtype, None)
    assert not pending.done()
    assert pending.progress == (0, sum(a.nbytes for a in arrays.values()))
    gate.set()
    got = pending.result(timeout=30)
    assert pending.progress[0] == pending.progress[1]
    np.testing.assert_array_equal(got["t03"], arrays["t03"])


def test_fsspec_store_and_local_paths_stay_inside_their_root(tmp_path):
    fsspec = pytest.importorskip("fsspec")
    arrays = _checkpoint(4)
    fs = fsspec.filesystem("memory")
    fs.pipe("/bucket/m.safetensors", safetensors_bytes(arrays))
    got = tf.load_arrays("m.safetensors", store=tf.FsspecStore(fs, "/bucket")).result()
    for key, array in arrays.items():
        np.testing.assert_array_equal(got[key], array)
    with pytest.raises(ValueError, match="outside"):
        tf.LocalStore(tmp_path).fetch("../etc/passwd", 0, 10)


def test_one_large_tensor_into_two_arrays_through_ranged_reads():
    big = np.arange(3000, dtype=np.float32)
    after = np.arange(7, dtype=np.float32)
    store = tf.MemoryStore({"m.safetensors": safetensors_bytes({"big": big, "zz": after})})
    requests = [
        _request(0, "a", (3000,), np.float32, "big"),
        _request(1, "b", (3000,), np.float32, "big"),
        _request(2, "zz", (7,), np.float32, "zz"),
    ]
    got = _run(requests, tf.Blob(store, "m.safetensors"), loader=StreamingLoader(chunk_bytes=4096))
    np.testing.assert_array_equal(got["a"], big)
    np.testing.assert_array_equal(got["b"], big)
    np.testing.assert_array_equal(got["zz"], after)


def test_parts_must_cover_the_array_exactly_once():
    source = {"t": np.array([1.0, 2.0], np.float32), "u": np.array([3.0, 4.0], np.float32)}
    overlapping = [Part("t", (slice(0, 2),)), Part("u", (slice(0, 2),))]
    with pytest.raises(CheckpointMismatchError, match="overlap"):
        tf.build_plan([_request(0, "x", (4,), np.float32, overlapping)], tf.index(source))
    stacked_twice = Stack(["t", "t"])
    got = _run([_request(0, "x", (2, 2), np.float32, stacked_twice)], {"t": source["t"]})
    np.testing.assert_array_equal(got["x"], [[1, 2], [1, 2]])
    interleaved = [Part("t", (slice(0, 4, 2),)), Part("u", (slice(1, 4, 2),))]
    got = _run([_request(0, "x", (4,), np.float32, interleaved)], source)
    np.testing.assert_array_equal(got["x"], [1, 3, 2, 4])
    gap = [Part("t", (slice(0, 2),))]
    with pytest.raises(CheckpointMismatchError, match="cover 2 of 4"):
        tf.build_plan([_request(0, "x", (4,), np.float32, gap)], tf.index(source))


def _file_backed(array: np.ndarray) -> bool:
    base = array
    while isinstance(base, np.ndarray) and base.base is not None:
        base = base.base
    return isinstance(getattr(base, "obj", base), mmap.mmap)


def test_local_host_arrays_are_copy_on_write_views_of_the_file(tmp_path):
    arrays = _checkpoint(12)
    path = write_safetensors(tmp_path / "m.safetensors", arrays)
    before = path.read_bytes()
    got = tf.load_arrays(path).result()
    for key, array in arrays.items():
        assert _file_backed(got[key]), key
        np.testing.assert_array_equal(got[key], array)
    got["t05"][...] = -1.0
    assert path.read_bytes() == before
    write_safetensors(tmp_path / "new.safetensors", {k: v * 0 for k, v in arrays.items()})
    (tmp_path / "new.safetensors").replace(path)
    np.testing.assert_array_equal(got["t06"], arrays["t06"])


def test_what_is_copied_instead_of_mapped(tmp_path):
    arrays: dict[str, Any] = {
        "a": np.arange(6, dtype=np.float32),
        "b": np.arange(6, dtype=np.float32),
    }
    path = write_safetensors(tmp_path / "m.safetensors", arrays)
    cast = [_request(0, "a", (6,), np.float64, "a")]
    assert not _file_backed(_run(cast, path, strict=False)["a"])
    stacked = [_request(0, "s", (2, 6), np.float32, Stack(["a", "b"]))]
    assert not _file_backed(_run(stacked, path)["s"])
    plain = [_request(0, "a", (6,), np.float32, "a"), _request(1, "b", (6,), np.float32, "b")]
    assert _file_backed(_run(plain, path)["a"])
    assert not _file_backed(_run(plain, path, loader=StreamingLoader(map_local=False))["a"])
    np.savez(tmp_path / "x.npz", **arrays)
    assert not any(_file_backed(a) for a in tf.load_arrays(tmp_path / "x.npz").result().values())
    # Torch and XLA require aligned float32 tensors.
    odd = write_safetensors(tmp_path / "odd.safetensors", {"pad": np.zeros(3, np.uint8), "w": arrays["a"]})
    assert tf.index(odd)["w"].start % 4 != 0
    got = tf.load_arrays(odd).result()
    assert not _file_backed(got["w"])
    np.testing.assert_array_equal(got["w"], arrays["a"])
    twice = _run([_request(0, "x", (6,), np.float32, "a"), _request(1, "y", (6,), np.float32, "a")], path, strict=False)
    twice["x"][...] = 100.0
    np.testing.assert_array_equal(twice["y"], arrays["a"])
    assert not np.shares_memory(twice["x"], twice["y"])


def test_many_strided_parts_on_one_element_are_an_overlap():
    source = {"t": np.ones(1, np.float32)}
    parts = [Part("t", (slice(0, 1, 1),)) for _ in range(255)]
    parts.append(Part("t", (slice(0, 256, 256),)))
    with pytest.raises(CheckpointMismatchError, match="overlap"):
        tf.build_plan([_request(0, "x", (256,), np.float32, parts)], tf.index(source))


class _SlowStore(tf.MemoryStore):
    def __init__(self, files: dict[str, bytes], delay: float) -> None:
        super().__init__(files)
        self.delay = delay
        self.reads = 0

    def fetch(self, name: str, start: int, stop: int) -> Any:
        if start > 0:
            self.reads += 1
            time.sleep(self.delay)
        return super().fetch(name, start, stop)


def test_cancelling_stops_queued_reads_of_a_single_large_tensor():
    store = _SlowStore({"m.safetensors": safetensors_bytes({"big": np.zeros(1 << 17, np.float32)})}, 0.02)
    loader = StreamingLoader(workers=1, chunk_bytes=4096)
    pending = tf.load_arrays("m.safetensors", store=store, loader=loader)
    time.sleep(0.1)
    pending.cancel()
    started = time.perf_counter()
    with pytest.raises(CancelledError):
        pending.result(timeout=10)
    assert time.perf_counter() - started < 1.0
    time.sleep(0.1)
    assert store.reads < 20, f"{store.reads} of 128 reads ran after cancelling"


def test_a_derived_load_applies_its_function_to_the_result():
    files = {"m.safetensors": safetensors_bytes({"w": np.arange(3, dtype=np.float32)})}
    doubled = tf.load_arrays("m.safetensors", store=tf.MemoryStore(files)).then(lambda out: out["w"] * 2)
    np.testing.assert_array_equal(doubled.result(timeout=10), [0, 2, 4])


def test_cancelling_a_derived_load_cancels_the_load_it_waits_on():
    store = _SlowStore({"m.safetensors": safetensors_bytes({"big": np.zeros(1 << 17, np.float32)})}, 0.02)
    loader = StreamingLoader(workers=1, chunk_bytes=4096)
    arrays = tf.load_arrays("m.safetensors", store=store, loader=loader)
    derived = arrays.then(lambda out: out["big"])
    time.sleep(0.1)
    derived.cancel()
    with pytest.raises(CancelledError):
        derived.result(timeout=10)
    with pytest.raises(CancelledError):
        arrays.result(timeout=1)
    time.sleep(0.1)
    assert store.reads < 20, f"{store.reads} of 128 reads ran after cancelling"


def test_an_abandoned_load_does_not_hold_up_interpreter_exit():
    code = textwrap.dedent("""
        import threading
        import numpy as np
        import tensorferry as tf
        from safetensors.numpy import save

        class Stuck(tf.MemoryStore):
            def fetch(self, name, start, stop):
                if start > 0:
                    threading.Event().wait()  # a connection that never answers
                return super().fetch(name, start, stop)

        store = Stuck({"m.safetensors": save({"w": np.zeros(8, np.float32)})})
        tf.load_arrays("m.safetensors", store=store)
        threading.Event().wait(0.3)
        print("main done", flush=True)
    """)
    src = str(Path(tf.__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([src, os.environ.get("PYTHONPATH", "")])}
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "main done" in result.stdout


def test_cancelling_during_a_stalled_header_read_returns_promptly():
    gate = threading.Event()

    class Stalled(tf.MemoryStore):
        def fetch(self, name: str, start: int, stop: int) -> Any:
            gate.wait(30)
            return super().fetch(name, start, stop)

    files = {"m.safetensors": safetensors_bytes({"w": np.ones(3, np.float32)})}
    try:
        pending = tf.load_arrays("m.safetensors", store=Stalled(files))
        time.sleep(0.1)
        began = time.perf_counter()
        pending.cancel()
        with pytest.raises(CancelledError):
            pending.result(timeout=5)
        assert time.perf_counter() - began < 1.0
    finally:
        gate.set()


def test_cancelling_stops_decoding_a_deflated_member_between_reads():
    import io

    buffer = io.BytesIO()
    np.savez_compressed(buffer, a=np.random.default_rng(0).standard_normal(120_000))
    data = buffer.getvalue()
    reads: list[int] = []
    holder: dict[str, Any] = {}
    handed_over = threading.Event()

    class Counting(tf.MemoryStore):
        def fetch(self, name: str, start: int, stop: int) -> Any:
            handed_over.wait(10)
            reads.append(start)
            if len(reads) == 12:
                holder["pending"].cancel()
            return super().fetch(name, start, stop)

    loader = StreamingLoader(chunk_bytes=8 << 10)
    holder["pending"] = tf.load_arrays("x.npz", store=Counting({"x.npz": data}), loader=loader)
    handed_over.set()
    with pytest.raises(CancelledError):
        holder["pending"].result(timeout=30)
    assert len(reads) < 20


def test_a_custom_loader_with_the_documented_signature():
    seen: list[threading.Event | None] = []

    class Mine:
        def __call__(self, plan: Any, backend: Any, *, cancel: threading.Event | None = None) -> Any:
            seen.append(cancel)
            return StreamingLoader()(plan, backend, cancel=cancel)

    files = {"m.safetensors": safetensors_bytes({"w": np.arange(3, dtype=np.float32)})}
    out = tf.load_arrays("m.safetensors", store=tf.MemoryStore(files), loader=Mine()).result()
    np.testing.assert_array_equal(out["w"], np.arange(3, dtype=np.float32))
    assert len(seen) == 1
    assert isinstance(seen[0], threading.Event)


def test_a_malformed_checkpoint_fails_while_another_header_read_is_stalled():
    gate = threading.Event()
    files = {
        "a.safetensors": safetensors_bytes({"a": np.ones(3, np.float32)}),
        "b.safetensors": b"\x10\x00\x00\x00\x00\x00\x00\x00not json at all!",
    }

    class Stalled(tf.MemoryStore):
        def fetch(self, name: str, start: int, stop: int) -> Any:
            if name == "a.safetensors":
                gate.wait(30)
            return super().fetch(name, start, stop)

    try:
        began = time.perf_counter()
        with pytest.raises(FormatError):
            tf.index(["a.safetensors", "b.safetensors"], store=Stalled(files))
        assert time.perf_counter() - began < 1.0
    finally:
        gate.set()


def test_pending_context_manager_releases_result_and_cancels_inflight():
    import gc
    import weakref

    class Payload:
        pass

    # 1. Completed Pending drops its reference on context exit even while the variable stays in scope.
    ref: weakref.ReferenceType[Payload] | None = None
    with tf.Pending(lambda _: Payload(), shape="meta") as p:
        assert p.shape == "meta"
        ref = weakref.ref(p.result(timeout=5))
        assert ref() is not None
    gc.collect()
    assert ref() is None
    assert p.done()
    assert p.exception() is None
    with pytest.raises(RuntimeError, match="closed"):
        p.result()
    p.close()  # idempotent

    # 2. Closing a derived .then() Pending closes its upstream too.
    up_ref: weakref.ReferenceType[Payload] | None = None
    down_ref: weakref.ReferenceType[Payload] | None = None
    base = tf.Pending(lambda _: Payload())
    with base.then(lambda _: Payload()) as derived:
        down_ref = weakref.ref(derived.result(timeout=5))
        up_ref = weakref.ref(base.result(timeout=5))
    gc.collect()
    assert down_ref() is None
    assert up_ref() is None
    with pytest.raises(RuntimeError, match="closed"):
        base.result()

    # 3. Closing while work is still running cancels it and discards the late result without leaking.
    gate = threading.Event()
    started = threading.Event()
    late_ref: weakref.ReferenceType[Payload] | None = None

    def slow(_: tf.Pending[Payload]) -> Payload:
        nonlocal late_ref
        started.set()
        gate.wait(10)
        obj = Payload()
        late_ref = weakref.ref(obj)
        return obj

    with tf.Pending(slow) as inflight:
        assert started.wait(5)
    assert inflight._cancelled.is_set()
    with pytest.raises(RuntimeError, match="closed"):
        inflight.result()
    with pytest.raises(RuntimeError, match="closed"):
        _ = inflight.shape
    gate.set()
    inflight._thread.join(timeout=5)
    gc.collect()
    assert late_ref is not None
    assert late_ref() is None
