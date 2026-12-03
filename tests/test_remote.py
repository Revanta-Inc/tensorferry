import io
import json
import os
import uuid
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import obstore
import pytest
from obstore.store import from_url

import tensorferry as tf
import tensorferry.jax as tfj
from tensorferry import StreamingLoader
from tests._files import safetensors_bytes

URL = os.environ.get("TENSORFERRY_TEST_URL")
pytestmark = [
    pytest.mark.remote,
    pytest.mark.skipif(not URL, reason="set TENSORFERRY_TEST_URL to an object-store prefix"),
]


def _arrays() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    return {
        "big": rng.standard_normal((1280, 4096)).astype(np.float32),
        **{f"small.{i}": rng.standard_normal(97 * (i + 1)).astype(np.float32) for i in range(40)},
        "ids": np.arange(1000, dtype=np.int64),
    }


def _npz(arrays: dict[str, Any], *, compressed: bool) -> bytes:
    buffer = io.BytesIO()
    (np.savez_compressed if compressed else np.savez)(buffer, **arrays)
    return buffer.getvalue()


@pytest.fixture(scope="module")
def remote():
    assert URL is not None
    base = f"{URL.rstrip('/')}/{uuid.uuid4().hex}"
    arrays = _arrays()
    first = {k: v for k, v in arrays.items() if k.startswith("small")}
    second = {k: v for k, v in arrays.items() if k not in first}
    weight_map = dict.fromkeys(first, "model-1.safetensors")
    weight_map |= dict.fromkeys(second, "model-2.safetensors")
    files = {
        "m.safetensors": safetensors_bytes(arrays),
        "stored.npz": _npz(arrays, compressed=False),
        "deflated.npz": _npz(arrays, compressed=True),
        "model-1.safetensors": safetensors_bytes(first),
        "model-2.safetensors": safetensors_bytes(second),
        "model.safetensors.index.json": json.dumps({"weight_map": weight_map}).encode(),
    }
    store = from_url(base)
    for name, data in files.items():
        obstore.put(store, name, data)
    try:
        yield base, arrays
    finally:
        obstore.delete(store, list(files))


def _check(got: dict, arrays: dict) -> None:
    assert set(got) == set(arrays)
    for key, array in arrays.items():
        np.testing.assert_array_equal(np.asarray(got[key]), array)


@pytest.mark.parametrize("name", ["m.safetensors", "stored.npz", "deflated.npz", "model.safetensors.index.json"])
def test_every_format_by_url(remote, name):
    base, arrays = remote
    loader = StreamingLoader(workers=8, chunk_bytes=4 << 20)
    _check(tf.load_arrays(f"{base}/{name}", loader=loader).result(), arrays)


def test_a_jax_tree_straight_from_a_bucket(remote):
    base, arrays = remote
    tree = {"big": jax.ShapeDtypeStruct((1280, 4096), jnp.float32)}
    pending = tfj.load(tree, f"{base}/m.safetensors", strict=False)
    assert pending.shape["big"].shape == (1280, 4096)
    out = pending.result(timeout=120)
    assert isinstance(out["big"], jax.Array)
    np.testing.assert_array_equal(out["big"], arrays["big"])


def test_a_missing_object(remote):
    base, _ = remote
    with pytest.raises(FileNotFoundError):
        tf.index(f"{base}/nope.safetensors")


class _Offline:
    def fetch(self, name: str, start: int, stop: int) -> bytes:
        raise ConnectionError("offline")

    def size(self, name: str) -> int:
        raise ConnectionError("offline")


def test_a_cached_bucket_file_is_fetched_once(remote, tmp_path):
    base, arrays = remote
    store = tf.CachedStore(base, tmp_path)
    _check(tf.load_arrays("m.safetensors", store=store).result(timeout=120), arrays)
    store.flush()
    [state] = [json.loads(p.read_text()) for p in tmp_path.glob("v1/**/state.json") if "arrays-" not in p.parent.name]
    assert state["version"]
    assert state["ranges"] == [[0, state["size"]]]
    offline = tf.CachedStore(_Offline(), tmp_path, namespace=base)
    _check(tf.load_arrays("m.safetensors", store=offline).result(), arrays)


def test_cast_arrays_from_a_bucket_are_kept(remote, tmp_path):
    base, arrays = remote
    tree = {"big": jax.ShapeDtypeStruct((1280, 4096), jnp.float32)}
    url = f"{base}/m.safetensors"
    first = tfj.load(tree, url, dtype=jnp.bfloat16, strict=False, cache=tmp_path).result(timeout=120)
    tf.Cache(tmp_path).flush()
    [state] = [json.loads(p.read_text()) for p in tmp_path.glob("v1/**/arrays-*/state.json")]
    assert state["ranges"] == [[0, state["size"]]]
    again = tfj.load(tree, url, dtype=jnp.bfloat16, strict=False, cache=tf.Cache(tmp_path))
    np.testing.assert_array_equal(np.asarray(again.result()["big"]), np.asarray(first["big"]))
    np.testing.assert_array_equal(np.asarray(first["big"]), arrays["big"].astype(jnp.bfloat16))
