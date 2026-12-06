import gc
from collections import OrderedDict
from typing import Any

import ml_dtypes
import numpy as np
import pytest

from tensorferry import CheckpointMismatchError, Concat, Part, Stack, StreamingLoader
from tests._files import write_safetensors

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
import tensorferry.mlx as tfm  # noqa: E402


def _to_np(arr):
    if arr.dtype == mx.bfloat16:
        return np.asarray(arr.view(mx.uint16)).view(ml_dtypes.bfloat16).reshape(tuple(arr.shape))
    return np.asarray(arr)


def test_dtype_roundtrips():
    for dt in (
        mx.bool_,
        mx.int8,
        mx.int16,
        mx.int32,
        mx.int64,
        mx.uint8,
        mx.uint16,
        mx.uint32,
        mx.uint64,
        mx.float16,
        mx.float32,
        mx.bfloat16,
        mx.complex64,
    ):
        assert tfm.mlx_dtype(tfm.numpy_dtype(dt)) == dt
    assert tfm.mlx_dtype(np.dtype(">f4")) == mx.float32
    with pytest.raises(TypeError, match="no mlx dtype"):
        tfm.mlx_dtype(np.dtype(np.complex128))


def test_mlx_backend_dtypes_scalars_and_empty(tmp_path):
    rng = np.random.default_rng(0)
    weights = {
        "f32": rng.standard_normal((4, 3)).astype(np.float32),
        "f16": rng.standard_normal((2, 5)).astype(np.float16),
        "bf16": rng.standard_normal((3, 4)).astype(ml_dtypes.bfloat16),
        "bf16_scalar": np.array(1.5, dtype=ml_dtypes.bfloat16),
        "f32_scalar": np.array(-2.25, dtype=np.float32),
        "i32_scalar": np.array(7, dtype=np.int32),
        "empty_f32": np.empty((0, 3), dtype=np.float32),
        "empty_bf16": np.empty((0,), dtype=ml_dtypes.bfloat16),
        "i32": np.arange(6, dtype=np.int32),
        "flag": np.array([True, False], dtype=np.bool_),
    }
    path = write_safetensors(tmp_path / "m.safetensors", weights)
    pending = tfm.load_arrays(path)
    shapes = pending.shape
    assert shapes["bf16"] == ((3, 4), mx.bfloat16)
    assert shapes["bf16_scalar"] == ((), mx.bfloat16)
    assert shapes["f32_scalar"] == ((), mx.float32)
    assert shapes["empty_bf16"] == ((0,), mx.bfloat16)

    loaded = pending.result()
    del pending
    gc.collect()  # Verify loaded arrays survive after mmap / loader cleanup.
    for name, expected in weights.items():
        got = loaded[name]
        assert isinstance(got, mx.array)
        assert tuple(got.shape) == expected.shape
        assert got.dtype == tfm.mlx_dtype(expected.dtype)
        np.testing.assert_array_equal(_to_np(got), expected)

    subset = tfm.load_arrays(path, names=("f32", "bf16")).result()
    assert set(subset) == {"f32", "bf16"}


def test_mlx_backend_handles_big_endian_and_float64(tmp_path):
    from tensorferry.plan import Target

    backend = tfm.MlxBackend(downcast_float64=True)
    be = np.array([1.0, 2.5, -3.0], dtype=">f4")
    got_be = backend.finish(Target((3,), np.dtype(">f4"), None), be)
    assert isinstance(got_be, mx.array)
    assert got_be.dtype == mx.float32
    np.testing.assert_array_equal(np.asarray(got_be), be.astype(np.float32))

    # On GPU (downcast_float64=True), both pending.shape and pending.result() report float32.
    f64 = np.array([[1.0, 2.5]], dtype=np.float64)
    path = write_safetensors(tmp_path / "f64.safetensors", {"x": f64})
    pending = tfm.load_arrays(path, backend=backend)
    assert pending.shape["x"] == ((1, 2), mx.float32)
    got_f64 = pending.result()["x"]
    assert got_f64.dtype == mx.float32
    np.testing.assert_allclose(np.asarray(got_f64), f64, rtol=1e-6)

    # With downcast_float64=False on CPU, float64 stays float64.
    if hasattr(mx, "float64"):
        with mx.stream(mx.cpu):
            cpu_backend = tfm.MlxBackend(downcast_float64=False)
            p_cpu = tfm.load_arrays(path, backend=cpu_backend)
            assert p_cpu.shape["x"] == ((1, 2), mx.float64)
            got_cpu = p_cpu.result()["x"]
            assert got_cpu.dtype == mx.float64


def test_multithreaded_streaming_loader_is_thread_safe(tmp_path):
    rng = np.random.default_rng(11)
    weights = {f"w.{i}": rng.standard_normal((16, 16)).astype(ml_dtypes.bfloat16) for i in range(32)}
    weights |= {f"b.{i}": rng.standard_normal(16).astype(np.float32) for i in range(32)}
    path = write_safetensors(tmp_path / "mt.safetensors", weights)
    loader = StreamingLoader(workers=16, map_local=False, chunk_bytes=4096)
    loaded = tfm.load_arrays(path, loader=loader).result()
    assert len(loaded) == 64
    for name, expected in weights.items():
        got = loaded[name]
        assert got.dtype == tfm.mlx_dtype(expected.dtype)
        np.testing.assert_array_equal(_to_np(got), expected)


def test_load_into_mlx_module_including_tied_weights_and_numeric_dict_keys(tmp_path):
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = nn.Linear(4, 3)
            self.l2 = nn.Linear(3, 2, bias=False)
            self.heads = {"0": nn.Linear(2, 2, bias=False), "1": nn.Linear(2, 2, bias=False)}
            # Tie weight to l1.weight.
            self.tied = nn.Linear(4, 3, bias=False)
            self.tied.weight = self.l1.weight

    mod = Tiny()
    rng = np.random.default_rng(1)
    weights = {
        "l1.weight": rng.standard_normal((3, 4)).astype(np.float32),
        "l1.bias": rng.standard_normal(3).astype(np.float32),
        "l2.weight": rng.standard_normal((2, 3)).astype(np.float32),
        "heads.0.weight": rng.standard_normal((2, 2)).astype(np.float32),
        "heads.1.weight": rng.standard_normal((2, 2)).astype(np.float32),
    }
    path = write_safetensors(tmp_path / "tiny.safetensors", weights)
    out = tfm.load(mod, path, dtype=mx.bfloat16).result()
    assert out is mod
    assert mod.l1.weight.dtype == mx.bfloat16
    assert mod.tied.weight is mod.l1.weight
    np.testing.assert_array_equal(_to_np(mod.l1.weight), weights["l1.weight"].astype(ml_dtypes.bfloat16))
    np.testing.assert_array_equal(_to_np(mod.heads["0"].weight), weights["heads.0.weight"].astype(ml_dtypes.bfloat16))
    np.testing.assert_array_equal(_to_np(mod.heads["1"].weight), weights["heads.1.weight"].astype(ml_dtypes.bfloat16))


def test_load_preserves_tree_structure_metadata_strict_false_and_specs(tmp_path):
    rng = np.random.default_rng(2)
    weights = {
        "enc.blocks.0.w": rng.standard_normal((2, 3)).astype(np.float32),
        "enc.blocks.1.w": rng.standard_normal((2, 3)).astype(np.float32),
        "extra.unused": np.ones(4, dtype=np.float32),
    }
    path = write_safetensors(tmp_path / "enc.safetensors", weights)

    # Preserves non-array metadata, numeric-string dict keys, OrderedDict, and empty dicts.
    tree: OrderedDict[str, Any] = OrderedDict(
        blocks=[{"w": mx.zeros((2, 3))}, {"w": mx.zeros((2, 3)), "tag": "keep"}],
        meta="v1",
        count=mx.array(3, dtype=mx.int32),
    )
    out = tfm.load(
        tree,
        path,
        prefix="enc",
        keys=lambda name, _: None if name == "count" else f"enc.{name}",
        dtype=mx.bfloat16,
        ignore=("extra.unused",),
    ).result()
    assert out["meta"] == "v1"
    assert out["blocks"][1]["tag"] == "keep"
    assert out["count"].dtype == mx.int32
    assert int(out["count"]) == 3
    assert out["blocks"][0]["w"].dtype == mx.bfloat16
    np.testing.assert_array_equal(_to_np(out["blocks"][0]["w"]), weights["enc.blocks.0.w"].astype(ml_dtypes.bfloat16))

    # Numeric-string dict keys stay a dict, and empty dict stays {}.
    num_dict = {"0": mx.zeros((2, 3)), "1": mx.zeros((2, 3))}
    num_out = tfm.load(
        num_dict,
        path,
        keys=lambda name, _: f"enc.blocks.{name}.w",
        ignore=("extra.unused",),
    ).result()
    assert isinstance(num_out, dict)
    np.testing.assert_array_equal(np.asarray(num_out["0"]), weights["enc.blocks.0.w"])
    assert tfm.load({}, path, strict=False).result() == {}

    # strict=False leaves missing slots untouched and reflects template dtype in pending.shape.
    partial = {"present": mx.zeros((2, 3)), "missing": mx.ones((2,), dtype=mx.float32)}
    p_non_strict = tfm.load(
        partial,
        path,
        keys=lambda name, _: "enc.blocks.0.w" if name == "present" else "no.such.key",
        dtype=mx.bfloat16,
        strict=False,
    )
    assert p_non_strict.shape["present"] == ((2, 3), mx.bfloat16)
    assert p_non_strict.shape["missing"] == ((2,), mx.float32)
    r_non_strict = p_non_strict.result()
    assert r_non_strict["missing"] is partial["missing"]

    with pytest.raises(CheckpointMismatchError, match=r"extra\.unused"):
        tfm.load(num_dict, path, keys=lambda name, _: f"enc.blocks.{name}.w").result()

    # Stack and Concat specs.
    stacked_out = tfm.load(
        {"w": mx.zeros((2, 2, 3)), "cat": mx.zeros((4, 3))},
        path,
        keys=lambda name, _: (
            Stack([f"enc.blocks.{i}.w" for i in range(2)])
            if name == "w"
            else Concat([f"enc.blocks.{i}.w" for i in range(2)], axis=0)
        ),
        ignore=("extra.unused",),
    ).result()
    np.testing.assert_array_equal(
        np.asarray(stacked_out["w"]), np.stack([weights["enc.blocks.0.w"], weights["enc.blocks.1.w"]])
    )
    np.testing.assert_array_equal(
        np.asarray(stacked_out["cat"]), np.concatenate([weights["enc.blocks.0.w"], weights["enc.blocks.1.w"]], axis=0)
    )


def test_jax_load_with_mlx_backend_produces_mx_arrays_and_jax_shapes(tmp_path):
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    tfj = pytest.importorskip("tensorferry.jax")

    rng = np.random.default_rng(3)
    weights = {
        "layers.0.fc1.weight": rng.standard_normal((4, 3)).astype(np.float32),
        "layers.0.fc2.weight": rng.standard_normal((4, 3)).astype(np.float32),
        "layers.1.fc1.weight": rng.standard_normal((4, 3)).astype(np.float32),
        "layers.1.fc2.weight": rng.standard_normal((4, 3)).astype(np.float32),
        "norm.weight": rng.standard_normal(3).astype(np.float32),
    }
    path = write_safetensors(tmp_path / "stacked.safetensors", weights)

    tree = {
        "packed": jax.ShapeDtypeStruct((2, 8, 3), jnp.bfloat16),
        "norm": jax.ShapeDtypeStruct((3,), jnp.float32),
        "static_flag": True,
    }

    def keys(path_key, _):
        name = tfj.state_dict_key(path_key)
        if name == "packed":
            return [
                Part(f"layers.{i}.fc{p + 1}.weight", (i, slice(p * 4, (p + 1) * 4))) for i in range(2) for p in range(2)
            ]
        return "norm.weight"

    pending = tfj.load(tree, path, keys=keys, backend=tfm.MlxBackend())
    assert isinstance(pending.shape["packed"], jax.ShapeDtypeStruct)
    assert pending.shape["packed"].dtype == jnp.bfloat16

    loaded = pending.result()
    assert loaded["static_flag"] is True
    assert isinstance(loaded["packed"], mx.array)
    assert isinstance(loaded["norm"], mx.array)
    assert loaded["packed"].dtype == mx.bfloat16
    assert loaded["norm"].dtype == mx.float32

    expected_packed = np.stack(
        [
            np.concatenate([weights[f"layers.{i}.fc1.weight"], weights[f"layers.{i}.fc2.weight"]], axis=0)
            for i in range(2)
        ]
    ).astype(ml_dtypes.bfloat16)
    np.testing.assert_array_equal(_to_np(loaded["packed"]), expected_packed)
    np.testing.assert_array_equal(np.asarray(loaded["norm"]), weights["norm.weight"])


def test_mlx_backend_host_buffer_is_zero_copy_and_batched():
    from tensorferry.plan import Target

    backend = tfm.MlxBackend(downcast_float64=True)

    # 1. Single host_buffer -> write -> finish returns the exact underlying MLX buffer without copying.
    t_f32 = Target((1024, 512), np.dtype(np.float32))
    t_bf16 = Target((1024, 512), np.dtype(ml_dtypes.bfloat16))
    t_0d = Target((), np.dtype(ml_dtypes.bfloat16))
    t_empty = Target((0, 4), np.dtype(ml_dtypes.bfloat16))
    t_f64 = Target((4,), np.dtype(np.float64))

    mx.clear_cache()
    mx.reset_peak_memory()
    buf_f32, buf_bf16, buf_0d, buf_empty, buf_f64 = backend.host_buffers([t_f32, t_bf16, t_0d, t_empty, t_f64])
    peak_after_alloc = mx.get_peak_memory()

    assert buf_f32.flags.writeable
    assert buf_f32.flags.c_contiguous
    assert buf_bf16.flags.writeable
    assert buf_bf16.flags.c_contiguous
    assert buf_0d.shape == ()
    assert buf_0d.dtype == np.dtype(ml_dtypes.bfloat16)
    assert buf_empty.shape == (0, 4)
    assert buf_empty.dtype == np.dtype(ml_dtypes.bfloat16)

    buf_f32[:] = 2.5
    buf_bf16[:] = ml_dtypes.bfloat16(-1.5)
    buf_0d[...] = ml_dtypes.bfloat16(3.25)
    buf_f64[:] = [1.0, 2.0, 3.0, 4.0]

    arr_f32, arr_bf16, arr_0d, arr_empty, arr_f64 = backend.finish_many(
        [t_f32, t_bf16, t_0d, t_empty, t_f64], [buf_f32, buf_bf16, buf_0d, buf_empty, buf_f64]
    )
    # Peak MLX memory should only grow by the 16-byte float64->float32 downcast, not a duplicate of the 3 MiB buffers.
    assert mx.get_peak_memory() - peak_after_alloc < 1024

    # Verify GPU kernels observe CPU-written data directly.
    gpu_sum = mx.sum(arr_f32) + mx.sum(arr_bf16.astype(mx.float32)) + arr_0d.astype(mx.float32)
    mx.eval(gpu_sum)
    expected_sum = 1024 * 512 * (2.5 - 1.5) + 3.25
    np.testing.assert_allclose(float(gpu_sum.item()), expected_sum, rtol=1e-5)
    assert arr_empty.shape == (0, 4)
    assert arr_empty.dtype == mx.bfloat16
    assert arr_f64.dtype == mx.float32
    np.testing.assert_array_equal(np.asarray(arr_f64), np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))

    # 2. A sub-slice of a host_buffer must copy safely rather than aliasing the full buffer.
    big = backend.host_buffer(Target((6, 4), np.dtype(np.float32)))
    big[:] = np.arange(24, dtype=np.float32).reshape(6, 4)
    sub = backend.finish(Target((2, 4), np.dtype(np.float32)), big[2:4])
    assert tuple(sub.shape) == (2, 4)
    np.testing.assert_array_equal(np.asarray(sub), np.arange(8, 16, dtype=np.float32).reshape(2, 4))

    # 3. CPU float64 host_buffer works directly when downcast_float64=False.
    if hasattr(mx, "float64"):
        cpu_backend = tfm.MlxBackend(downcast_float64=False)
        t_cpu = Target((3,), np.dtype(np.float64))
        buf_cpu = cpu_backend.host_buffer(t_cpu)
        buf_cpu[:] = [1.125, 2.25, 3.5]
        out_cpu = cpu_backend.finish(t_cpu, buf_cpu)
        assert out_cpu.dtype == mx.float64
        with mx.stream(mx.cpu):
            np.testing.assert_array_equal(np.asarray(out_cpu), np.array([1.125, 2.25, 3.5], dtype=np.float64))


def test_pending_context_manager_frees_mlx_memory(tmp_path):
    weights = {"w": np.ones((2048, 2048), dtype=np.float32)}  # 16 MiB
    path = write_safetensors(tmp_path / "big.safetensors", weights)

    mx.clear_cache()
    base_active = mx.get_active_memory()
    with tfm.load_arrays(path) as p:
        assert p.result()["w"].nbytes == 16 * 1024 * 1024
        assert mx.get_active_memory() >= base_active + 16 * 1024 * 1024
    # Even though `p` is still in scope, exiting the with-block frees the MLX buffer and clears cache.
    assert mx.get_active_memory() == base_active
    assert mx.get_cache_memory() == 0
    with pytest.raises(RuntimeError, match="closed"):
        p.result()
