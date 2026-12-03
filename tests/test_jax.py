import threading
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tensorferry as tf
import tensorferry.jax as tfj
from tensorferry import CheckpointMismatchError, Stack
from tests._files import RecordingStore, safetensors_bytes, write_safetensors


def _tree() -> dict[str, Any]:
    return {
        "blocks": [
            {
                "w": jax.ShapeDtypeStruct((4, 3), jnp.float32),
                "b": jax.ShapeDtypeStruct((3,), jnp.float32),
            }
            for _ in range(2)
        ],
        "scale": 2.0,
        "ids": np.arange(5),
    }


def _weights() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    out = {}
    for i in range(2):
        out[f"blocks.{i}.w"] = rng.standard_normal((4, 3)).astype(np.float32)
        out[f"blocks.{i}.b"] = rng.standard_normal(3).astype(np.float32)
    return out


def test_slots_are_filled_and_everything_else_is_the_same_object(tmp_path):
    path = write_safetensors(tmp_path / "m.safetensors", _weights())
    tree = _tree()
    out = tfj.load(tree, path).result()
    assert out["scale"] is tree["scale"]
    assert out["ids"] is tree["ids"]
    for i in range(2):
        w = out["blocks"][i]["w"]
        assert isinstance(w, jax.Array)
        assert not w.committed
        assert w.devices() == {jax.devices()[0]}
        np.testing.assert_array_equal(w, _weights()[f"blocks.{i}.w"])


def test_equinox_module_keeps_its_static_parts(tmp_path):
    eqx = pytest.importorskip("equinox")

    class Block(eqx.Module):
        linear: eqx.nn.Linear
        norm: eqx.nn.LayerNorm
        tag: object = eqx.field(static=True)

        def __init__(self, key):
            self.linear = eqx.nn.Linear(3, 4, key=key)
            self.norm = eqx.nn.LayerNorm(4)
            self.tag = object()

    real = Block(jax.random.key(0))
    weights = {k: np.asarray(v) for k, v in _paths(real).items()}
    path = write_safetensors(tmp_path / "m.safetensors", weights)
    shape = eqx.filter_eval_shape(lambda: real)
    out = tfj.load(shape, path).result()
    assert out.tag is real.tag
    np.testing.assert_array_equal(out.linear.weight, real.linear.weight)
    np.testing.assert_array_equal(out.norm.bias, real.norm.bias)


def _paths(tree: Any) -> dict[str, Any]:
    flat = jax.tree_util.tree_leaves_with_path(tree)
    return {tfj.state_dict_key(p): leaf for p, leaf in flat if isinstance(leaf, jax.Array)}


def test_prefix_and_custom_keys(tmp_path):
    weights = {f"model.{k}": v for k, v in _weights().items()} | {"head.w": np.ones(2, np.float32)}
    path = write_safetensors(tmp_path / "m.safetensors", weights)
    out = tfj.load(_tree(), path, prefix="model").result()
    np.testing.assert_array_equal(out["blocks"][1]["b"], _weights()["blocks.1.b"])

    def haiku_style(p: Any, _: Any) -> str:
        return "model/" + tfj.state_dict_key(p).replace(".", "/")

    slash = {k.replace(".", "/"): v for k, v in weights.items()}
    path = write_safetensors(tmp_path / "slash.safetensors", slash)
    out = tfj.load(_tree(), path, keys=haiku_style, prefix="model/").result()
    np.testing.assert_array_equal(out["blocks"][0]["w"], _weights()["blocks.0.w"])
    with pytest.raises(CheckpointMismatchError, match="head/w"):
        tfj.load(_tree(), path, keys=haiku_style).result()


def test_dtype_casts_floating_slots_only(tmp_path):
    weights = _weights() | {"count": np.array([7], np.int32)}
    path = write_safetensors(tmp_path / "m.safetensors", weights)
    tree = _tree() | {"count": jax.ShapeDtypeStruct((), jnp.int32)}
    out = tfj.load(tree, path, dtype=jnp.bfloat16).result()
    assert out["blocks"][0]["w"].dtype == jnp.bfloat16
    assert out["count"].dtype == jnp.int32
    assert int(out["count"]) == 7


def test_a_stacked_layout_from_per_layer_keys(tmp_path):
    path = write_safetensors(tmp_path / "m.safetensors", _weights())
    tree = {
        "w": jax.ShapeDtypeStruct((2, 4, 3), jnp.float32),
        "b": jax.ShapeDtypeStruct((2, 3), jnp.float32),
    }

    def keys(p: Any, _: Any) -> Stack:
        name = tfj.state_dict_key(p)
        return Stack([f"blocks.{i}.{name}" for i in range(2)])

    out = tfj.load(tree, path, keys=keys).result()
    np.testing.assert_array_equal(out["w"], np.stack([_weights()[f"blocks.{i}.w"] for i in range(2)]))


def test_placement_options(tmp_path):
    path = write_safetensors(tmp_path / "m.safetensors", _weights())
    host = tfj.load(_tree(), path, device="host").result()
    assert isinstance(host["blocks"][0]["w"], np.ndarray)

    def per_leaf(p: Any, _: Any) -> Any:
        return None if tfj.state_dict_key(p).endswith(".b") else jax.devices()[0]

    mixed = tfj.load(_tree(), path, device=per_leaf).result()
    assert isinstance(mixed["blocks"][0]["b"], np.ndarray)
    assert isinstance(mixed["blocks"][0]["w"], jax.Array)

    arrays = tfj.load_arrays(path, device=jax.devices()[0]).result()
    assert all(isinstance(a, jax.Array) for a in arrays.values())


def test_compile_against_the_shape_while_the_weights_are_held_back():
    weights = _weights()
    gate = threading.Event()
    store = RecordingStore({"m.safetensors": safetensors_bytes(weights)}, gate=gate)
    pending = tfj.load(_tree(), "m.safetensors", store=store)

    def forward(params: Any, x: jax.Array) -> jax.Array:
        return sum(x @ block["w"] + block["b"] for block in params["blocks"])

    x = jnp.ones((2, 4))
    blocks_shape = {"blocks": pending.shape["blocks"]}
    compiled = jax.jit(forward).lower(blocks_shape, x).compile()
    assert not pending.done()
    gate.set()
    params = pending.result(timeout=30)
    blocks = {"blocks": params["blocks"]}
    np.testing.assert_allclose(compiled(blocks, x), forward(blocks, x), rtol=1e-6)


def test_errors_surface_from_result(tmp_path):
    path = write_safetensors(tmp_path / "m.safetensors", {"blocks.0.w": np.zeros((4, 3), np.float32)})
    pending = tfj.load(_tree(), path)
    assert pending.shape["blocks"][0]["w"].shape == (4, 3)
    with pytest.raises(CheckpointMismatchError, match="missing"):
        pending.result(timeout=30)


def test_x64_mode_reaches_the_transfer_threads():
    exact = {"i": np.array([1099511627777], np.int64), "f": np.array([0.1], np.float64)}
    store = RecordingStore({"m.safetensors": safetensors_bytes(exact)})
    # MPS has no float64.
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        tree = {
            "i": jax.ShapeDtypeStruct((1,), jnp.int64),
            "f": jax.ShapeDtypeStruct((1,), jnp.float64),
        }
        out = tfj.load(tree, "m.safetensors", store=store).result()
        assert out["i"].dtype == jnp.int64
        assert int(out["i"][0]) == 1099511627777
        assert out["f"].dtype == jnp.float64
        assert float(out["f"][0]) == 0.1


def test_the_shape_shows_skipped_and_missing_slots_as_they_stay(tmp_path):
    path = write_safetensors(tmp_path / "m.safetensors", {"w": np.ones(3, np.float32)})
    keep = jnp.zeros(2, jnp.float32)
    tree = {"w": jax.ShapeDtypeStruct((3,), jnp.float32), "keep": keep}

    def keys(p: Any, _: Any) -> Any:
        return None if tfj.state_dict_key(p) == "keep" else tfj.state_dict_key(p)

    pending = tfj.load(tree, path, keys=keys, dtype=jnp.bfloat16)
    assert pending.shape["w"].dtype == jnp.bfloat16
    assert pending.shape["keep"] is keep
    compiled = jax.jit(lambda t: t["w"].sum() + t["keep"].sum()).lower(pending.shape).compile()
    assert float(compiled(pending.result())) == 3.0

    loose = {"w": jax.ShapeDtypeStruct((3,), jnp.float32), "gone": jnp.zeros(4, jnp.float32)}
    pending = tfj.load(loose, path, dtype=jnp.bfloat16, strict=False)
    assert pending.shape["gone"].dtype == jnp.float32
    assert pending.result()["gone"].dtype == jnp.float32


def test_ignored_checkpoint_keys_are_not_unexpected(tmp_path):
    extras = {"blocks.0.w._extra_state": np.zeros(4, np.uint8)}
    path = write_safetensors(tmp_path / "m.safetensors", _weights() | extras)
    with pytest.raises(CheckpointMismatchError, match="_extra_state"):
        tfj.load(_tree(), path).result()
    out = tfj.load(_tree(), path, ignore=lambda k: k.endswith("._extra_state")).result()
    np.testing.assert_array_equal(out["blocks"][0]["w"], _weights()["blocks.0.w"])
    assert tfj.load(_tree(), path, ignore=list(extras)).result()["scale"] == 2.0


def test_big_endian_npz_members_arrive_in_native_order(tmp_path):
    np.savez(tmp_path / "be.npz", x=np.array([1.5, -2.0], dtype=">f4"))
    got = tfj.load_arrays(tmp_path / "be.npz", device=None).result()["x"]
    assert got.dtype == jnp.float32
    np.testing.assert_array_equal(np.asarray(got), [1.5, -2.0])


def test_default_placement_compiles_the_same_program_as_jnp_asarray(tmp_path):
    path = write_safetensors(tmp_path / "m.safetensors", _weights())
    pending = tfj.load(_tree(), path)
    assert all(
        leaf.sharding is None for leaf in jax.tree.leaves(pending.shape) if isinstance(leaf, jax.ShapeDtypeStruct)
    )
    ours = pending.result()
    theirs = jax.tree.map(jnp.asarray, ours)

    def forward(t: Any) -> Any:
        return sum(b["w"].sum() for b in t["blocks"]) * t["scale"]

    lowered = [jax.jit(forward).lower(t).as_text() for t in (ours, theirs, pending.shape)]
    assert lowered[0] == lowered[1] == lowered[2]
    committed = tfj.load(_tree(), path, device=jax.devices()[0]).result()
    assert jax.jit(forward).lower(committed).as_text() != lowered[0]


def test_every_jax_placement_form_is_honored_or_rejected():
    store = RecordingStore({"m.safetensors": safetensors_bytes({"w": np.ones(3, np.float32)})})
    device = jax.devices()[0]
    for placement in (device, jax.sharding.SingleDeviceSharding(device), tfj.Uncommitted(device)):
        out = tf.load_arrays("m.safetensors", store=store, backend=tfj.JaxBackend(), placement=placement).result()
        assert isinstance(out["w"], jax.Array), placement
        assert out["w"].committed == (not isinstance(placement, tfj.Uncommitted))
    host = tf.load_arrays("m.safetensors", store=store, backend=tfj.JaxBackend(), placement=None).result()
    assert isinstance(host["w"], np.ndarray)
    with pytest.raises(TypeError, match="cannot place a JAX array"):
        tf.load_arrays("m.safetensors", store=store, backend=tfj.JaxBackend(), placement="cuda").result()
