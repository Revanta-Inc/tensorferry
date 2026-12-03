"""Remote payload progress across independent background loads."""

import io
import json
import threading
from concurrent.futures import CancelledError

import numpy as np
import obstore
import pytest
from obstore.store import MemoryStore

import tensorferry as tf
from tests._files import safetensors_bytes


@pytest.fixture
def remote_store(monkeypatch):
    remote = tf.ObjectStore("https://progress.invalid")
    backing = MemoryStore()

    def redirect(method):
        def call(backend, *args, **kwargs):
            return method(backing if backend is remote.store else backend, *args, **kwargs)

        return call

    for method in ("get", "get_range", "head"):
        monkeypatch.setattr(obstore, method, redirect(getattr(obstore, method)))
    return remote, backing


def test_download_progress_tracks_shards_cache_gaps_and_npz(monkeypatch, tmp_path, remote_store):
    weights = np.arange(1 << 19, dtype=np.float32)
    codes = np.zeros(1 << 18, dtype=np.uint8)
    archive = io.BytesIO()
    np.savez_compressed(archive, codes=codes)
    index_name, shard_name, npz_name = "model.safetensors.index.json", "weights.safetensors", "mols.npz"
    index = json.dumps({"weight_map": {"weights": shard_name}}).encode()
    shard = safetensors_bytes({"weights": weights})
    store, backing = remote_store
    obstore.put(backing, index_name, index)
    obstore.put(backing, shard_name, shard)
    obstore.put(backing, npz_name, archive.getbuffer())

    cache = tf.Cache(tmp_path)
    shard_started, release_shard = threading.Event(), threading.Event()
    npz_started, release_npz = threading.Event(), threading.Event()
    received_npz = []
    get_range, get = obstore.get_range, obstore.get

    def read_range(store, name, *, start, end):
        if name == shard_name and start > 0:
            shard_started.set()
            assert release_shard.wait(10)
        data = get_range(store, name, start=start, end=end)
        if name == npz_name:
            received_npz.append(memoryview(data).nbytes)
        return data

    def read_tail(store, name, *, options):
        assert name == npz_name
        npz_started.set()
        assert release_npz.wait(10)
        received_npz.append(min(options["range"]["suffix"], archive.getbuffer().nbytes))
        return get(store, name, options=options)

    monkeypatch.setattr(obstore, "get_range", read_range)
    monkeypatch.setattr(obstore, "get", read_tail)

    try:
        with tf.track_downloads() as progress:
            pending = tf.load_arrays(index_name, store=store, cache=cache)
            assert shard_started.wait(10)
            received, estimate = progress.snapshot()
            assert estimate == len(index) + len(shard)
            assert len(index) < received < estimate

            mols = tf.load_arrays(npz_name, store=store, cache=False)
            assert npz_started.wait(10)
            assert progress.snapshot() == (received, None)
            release_npz.set()
            np.testing.assert_array_equal(mols.result(timeout=10)["codes"], codes)
            npz_bytes = sum(received_npz)
            assert 0 < npz_bytes < codes.nbytes
            assert progress.snapshot() == (received + npz_bytes, estimate + npz_bytes)

        # The weight load still belongs to its original scope.
        with tf.track_downloads() as other:
            release_shard.set()
            np.testing.assert_array_equal(pending.result(timeout=10)["weights"], weights)
            assert other.snapshot() == (0, 0)
    finally:
        release_shard.set()
        release_npz.set()

    total = len(index) + len(shard) + npz_bytes
    assert progress.snapshot() == (total, total)
    with tf.track_downloads() as warm:
        tf.load_arrays(index_name, store=store, cache=cache).result(timeout=10)
        assert warm.snapshot() == (0, 0)


def test_download_progress_counts_a_read_that_finishes_after_cancellation(monkeypatch, remote_store):
    store, backing = remote_store
    weights = np.arange(1 << 19, dtype=np.float32)
    obstore.put(backing, "weights.safetensors", safetensors_bytes({"weights": weights}))
    started, release, finished = threading.Event(), threading.Event(), threading.Event()
    fetch = store.fetch

    def fetch_gated(name, start, stop):
        if start == 0:
            return fetch(name, start, stop)
        started.set()
        assert release.wait(10)
        try:
            return fetch(name, start, stop)
        finally:
            finished.set()

    monkeypatch.setattr(store, "fetch", fetch_gated)
    with tf.track_downloads() as progress:
        pending = tf.load_arrays("weights.safetensors", store=store, cache=False)
        try:
            assert started.wait(10)
            received, _ = progress.snapshot()
            pending.cancel()
            with pytest.raises(CancelledError):
                pending.result(timeout=10)
            assert progress.snapshot() == (received, received)
        finally:
            release.set()
        assert finished.wait(10)
        assert progress.snapshot() == (received + weights.nbytes, received + weights.nbytes)


def test_download_progress_excludes_local_object_store():
    backing = MemoryStore()
    obstore.put(backing, "weights.safetensors", safetensors_bytes({"weights": np.arange(10)}))
    with tf.track_downloads() as progress:
        tf.load_arrays("weights.safetensors", store=tf.ObjectStore(backing), cache=False).result()
    assert progress.snapshot() == (0, 0)
