import json
import zipfile
from typing import Any

import ml_dtypes
import numpy as np
import pytest
from safetensors.numpy import save_file

import tensorferry as tf
from tensorferry import formats
from tensorferry.formats import FormatError
from tests._files import write_safetensors


def _arrays() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    return {
        "blocks.0.w": rng.standard_normal((7, 5)).astype(np.float32),
        "blocks.0.b": rng.standard_normal(5).astype(np.float32),
        "ids": np.arange(11, dtype=np.int64),
        "flag": np.array([True, False, True]),
        "scalar": np.array(3.5, dtype=np.float64),
        "empty": np.zeros((0, 4), np.float16),
    }


@pytest.mark.parametrize("refetch", [False, True], ids=["prefetched", "refetched"])
def test_safetensors_index_locates_every_tensor(tmp_path, monkeypatch, refetch):
    if refetch:
        monkeypatch.setattr(formats, "_SAFETENSORS_PREFETCH", 16)
    arrays = _arrays()
    path = tmp_path / "m.safetensors"
    save_file(arrays, str(path), metadata={"model": "demo"})
    index = tf.index(path)
    raw = path.read_bytes()
    assert set(index) == set(arrays)
    assert index.metadata == {"m.safetensors": {"model": "demo"}}
    for key, array in arrays.items():
        t = index[key]
        assert t.dtype == array.dtype
        assert t.shape == array.shape
        stored = np.frombuffer(raw[t.start : t.stop], t.dtype).reshape(t.shape)
        np.testing.assert_array_equal(stored, array)


def test_safetensors_low_precision_dtypes(tmp_path):
    arrays = {
        "bf16": np.arange(6, dtype=np.float32).astype(ml_dtypes.bfloat16).reshape(2, 3),
        "fp8": np.linspace(-2, 2, 8).astype(ml_dtypes.float8_e4m3fn),
    }
    path = write_safetensors(tmp_path / "m.safetensors", arrays)
    got = tf.load_arrays(path).result()
    for key, array in arrays.items():
        assert got[key].dtype == array.dtype
        np.testing.assert_array_equal(got[key].astype(np.float32), array.astype(np.float32))


def _npz_arrays() -> dict[str, Any]:  # NumPy's savez stubs reject ndarray keyword values.
    rng = np.random.default_rng(1)
    return {
        "coords": rng.standard_normal((50, 3)).astype(np.float32),
        "fortran": np.asfortranarray(rng.standard_normal((4, 6))),
        "names": np.array([b"CA", b"N", b"C"], dtype="S4"),
        "meta": np.asarray(json.dumps({"format": 2})),
        "zero_d": np.array(7, dtype=np.int32),
        "empty": np.zeros((0,), np.uint8),
        "bools": rng.random(17) > 0.5,
    }


@pytest.mark.parametrize("compressed", [False, True], ids=["stored", "deflated"])
@pytest.mark.parametrize("refetch", [False, True], ids=["prefetched", "refetched"])
def test_npz_matches_numpy(tmp_path, monkeypatch, compressed, refetch):
    if refetch:
        monkeypatch.setattr(formats, "_NPZ_TAIL", 64)
        monkeypatch.setattr(formats, "_NPY_WINDOW", 40)
    path = tmp_path / "x.npz"
    (np.savez_compressed if compressed else np.savez)(path, **_npz_arrays())
    got = tf.load_arrays(path).result()
    with np.load(path, allow_pickle=False) as ref:
        assert list(got) == ref.files
        for key in ref.files:
            assert got[key].dtype == ref[key].dtype
            np.testing.assert_array_equal(got[key], ref[key])
    codec = tf.index(path)["coords"].codec
    assert codec == ("deflate" if compressed else "raw")


def test_npz_zip64_records(tmp_path, monkeypatch):
    monkeypatch.setattr(zipfile, "ZIP64_LIMIT", 16)
    monkeypatch.setattr(zipfile, "ZIP_FILECOUNT_LIMIT", 1)
    path = tmp_path / "x.npz"
    arrays = _npz_arrays()
    np.savez(path, **arrays)
    assert b"PK\x06\x06" in path.read_bytes()
    got = tf.load_arrays(path).result()
    for key, array in arrays.items():
        np.testing.assert_array_equal(got[key], array)


def test_npz_never_unpickles(tmp_path):
    path = tmp_path / "x.npz"
    np.savez(path, ok=np.arange(3), bad=np.array([{"a": 1}], dtype=object))
    with pytest.raises(FormatError, match="pickle"):
        tf.index(path)


def test_sharded_safetensors_index(tmp_path):
    arrays = _arrays()
    first = {k: v for k, v in arrays.items() if k.startswith("blocks")}
    second = {k: v for k, v in arrays.items() if k not in first}
    save_file(first, str(tmp_path / "model-1.safetensors"))
    save_file(second, str(tmp_path / "model-2.safetensors"))
    weight_map = dict.fromkeys(first, "model-1.safetensors") | dict.fromkeys(second, "model-2.safetensors")
    index_path = tmp_path / "model.safetensors.index.json"
    index_path.write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    got = tf.load_arrays(index_path).result()
    for key, array in arrays.items():
        np.testing.assert_array_equal(got[key], array)

    weight_map["ids"] = "model-1.safetensors"
    index_path.write_text(json.dumps({"weight_map": weight_map}))
    with pytest.raises(FormatError, match="the index says"):
        tf.index(index_path)


def test_the_index_rejects_bad_files(tmp_path):
    save_file({"w": np.ones(2, np.float32)}, str(tmp_path / "a.safetensors"))
    save_file({"w": np.zeros(2, np.float32)}, str(tmp_path / "b.safetensors"))
    with pytest.raises(FormatError, match="is in both"):
        tf.index([tmp_path / "a.safetensors", tmp_path / "b.safetensors"])
    (tmp_path / "m.pt").write_bytes(b"\x00" * 64)
    with pytest.raises(FormatError, match="unknown format"):
        tf.index(tmp_path / "m.pt")
    header = {
        "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
        "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]},
    }
    text = json.dumps(header).encode()
    (tmp_path / "bad.safetensors").write_bytes(len(text).to_bytes(8, "little") + text + bytes(12))
    with pytest.raises(FormatError, match="overlap"):
        tf.index(tmp_path / "bad.safetensors")


def test_truncated_data_is_an_error(tmp_path):
    path = tmp_path / "m.safetensors"
    save_file({"w": np.ones((256, 256), np.float32)}, str(path))
    path.write_bytes(path.read_bytes()[:-1000])
    with pytest.raises(EOFError):
        tf.load_arrays(path).result()


@pytest.mark.parametrize("compressed", [False, True], ids=["stored", "deflated"])
def test_npz_checksums_are_verified(tmp_path, compressed):
    path = tmp_path / "x.npz"
    (np.savez_compressed if compressed else np.savez)(path, a=np.arange(1000, dtype=np.int64))
    t = tf.index(path)["a"]
    data = bytearray(path.read_bytes())
    data[(t.start + t.stop) // 2] ^= 0xFF
    path.write_bytes(bytes(data))
    with pytest.raises(FormatError):
        tf.load_arrays(path).result()
