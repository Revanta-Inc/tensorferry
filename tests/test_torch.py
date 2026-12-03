import threading
from typing import Any

import ml_dtypes
import numpy as np
import pytest
import torch

import tensorferry.torch as tft
from tensorferry import CheckpointMismatchError, Stack, Target
from tests._files import RecordingStore, safetensors_bytes, write_safetensors


class TinyLM(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(11, 8)
        self.block = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.GELU(), torch.nn.Linear(16, 8))
        self.norm = torch.nn.LayerNorm(8)
        self.head = torch.nn.Linear(8, 11, bias=False)
        self.head.weight = self.embed.weight
        self.register_buffer("steps", torch.tensor(7, dtype=torch.int64))
        self.register_buffer("cache", torch.arange(4.0), persistent=False)

    def forward(self, ids: Any) -> Any:
        return self.head(self.norm(self.block(self.embed(ids))))


def _real() -> TinyLM:
    torch.manual_seed(0)
    return TinyLM()


def _checkpoint(model: torch.nn.Module, *, drop: tuple[str, ...] = ()) -> dict[str, np.ndarray]:
    return {k: v.detach().numpy().copy() for k, v in model.state_dict().items() if k not in drop}


def _meta() -> TinyLM:
    with torch.device("meta"):
        return TinyLM()


@pytest.mark.parametrize("drop", [(), ("head.weight",), ("embed.weight",)], ids=["both", "embed", "head"])
def test_a_meta_module_is_filled_in_place_and_ties_survive(tmp_path, drop):
    real = _real()
    path = write_safetensors(tmp_path / "m.safetensors", _checkpoint(real, drop=drop))
    model = _meta()
    assert tft.load(model, path).result() is model
    assert model.head.weight is model.embed.weight
    assert isinstance(model.embed.weight, torch.nn.Parameter)
    assert model.embed.weight.requires_grad
    assert model.cache.is_meta
    for name, tensor in real.state_dict().items():
        got = model.state_dict()[name]
        assert got.device.type == "cpu"
        assert got.dtype == tensor.dtype
        torch.testing.assert_close(got, tensor)
    ids = torch.tensor([[1, 2, 3]])
    model.cache = torch.arange(4.0)
    torch.testing.assert_close(model(ids), real(ids))


def test_state_dict_without_touching_the_module(tmp_path):
    real = _real()
    path = write_safetensors(tmp_path / "m.safetensors", _checkpoint(real))
    model = _meta()
    state = tft.load_state_dict(model, path).result()
    assert model.embed.weight.is_meta
    assert state["head.weight"] is state["embed.weight"]
    fresh = TinyLM()
    fresh.load_state_dict(state)
    torch.testing.assert_close(fresh.block[2].bias, real.block[2].bias)


def test_every_mismatch_is_reported_at_once(tmp_path):
    arrays = _checkpoint(_real(), drop=("norm.bias",))
    arrays["block.0.weight"] = arrays["block.0.weight"].T.copy()
    arrays["stray"] = np.zeros(3, np.float32)
    path = write_safetensors(tmp_path / "m.safetensors", arrays)
    with pytest.raises(CheckpointMismatchError) as caught:
        tft.load(_meta(), path).result()
    message = str(caught.value)
    assert "norm.bias" in message
    assert "stray" in message
    assert "block.0.weight" in message


def test_prefix_dtype_and_non_strict(tmp_path):
    real = _real()
    arrays = {f"model.{k}": v for k, v in _checkpoint(real).items()}
    path = write_safetensors(tmp_path / "m.safetensors", arrays)
    model = tft.load(_meta(), path, prefix="model", dtype=torch.bfloat16).result()
    assert model.norm.weight.dtype == torch.bfloat16
    assert model.steps.dtype == torch.int64
    assert int(model.steps) == 7

    partial = write_safetensors(tmp_path / "p.safetensors", _checkpoint(real, drop=("norm.weight",)))
    model = tft.load(_meta(), partial, strict=False).result()
    assert model.norm.weight.is_meta
    assert not model.norm.bias.is_meta


def test_a_stacked_parameter_from_per_layer_keys(tmp_path):
    rng = np.random.default_rng(0)
    layers = {f"layers.{i}.w": rng.standard_normal((4, 5)).astype(np.float32) for i in range(3)}
    path = write_safetensors(tmp_path / "m.safetensors", layers)
    template = {"w": torch.empty(3, 4, 5, device="meta")}
    state = tft.load_state_dict(template, path, keys=lambda name, _: Stack(list(layers))).result()
    torch.testing.assert_close(state["w"], torch.from_numpy(np.stack(list(layers.values()))))


def test_cpu_buffers_are_shared_not_copied():
    backend = tft.TorchBackend()
    target = Target((3, 4), np.dtype("float32"), torch.device("cpu"))
    buffer = backend.host_buffer(target)
    buffer[...] = np.arange(12, dtype=np.float32).reshape(3, 4)
    tensor = backend.finish(target, buffer)
    assert tensor.data_ptr() == buffer.ctypes.data


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS device")
def test_onto_mps(tmp_path):
    real = _real()
    path = write_safetensors(tmp_path / "m.safetensors", _checkpoint(real))
    model = tft.load(_meta(), path, device="mps").result()
    assert model.embed.weight.device.type == "mps"
    assert model.head.weight is model.embed.weight
    torch.testing.assert_close(model.norm.weight.cpu(), real.norm.weight)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_onto_cuda_through_pinned_memory(tmp_path):
    real = _real()
    path = write_safetensors(tmp_path / "m.safetensors", _checkpoint(real))
    backend = tft.TorchBackend(pin_memory=True)
    target = Target((8, 8), np.dtype("float32"), torch.device("cuda"))
    assert torch.from_numpy(backend.host_buffer(target)).is_pinned()
    model = tft.load(_meta(), path, device="cuda", backend=backend).result()
    assert model.embed.weight.is_cuda
    torch.testing.assert_close(model.block[0].weight.cpu(), real.block[0].weight)


def test_mapped_cuda_batches_preserve_order_values_and_independence(tmp_path):
    from tensorferry import LocalStore

    path = tmp_path / "raw.bin"
    path.write_bytes(np.arange(64, dtype=np.uint8).tobytes())
    mapping = LocalStore(tmp_path).map(path.name)
    # Unaligned offsets and repeated ranges require independent arrays.
    buffers = [
        np.frombuffer(mapping, np.float32, count=3, offset=32),
        np.frombuffer(mapping, np.float32, count=1, offset=44),
        np.frombuffer(mapping, np.uint8, count=3, offset=29),
        np.frombuffer(mapping, np.float32, count=3, offset=32),
    ]
    targets = [Target(b.shape, b.dtype, torch.device("cuda")) for b in buffers]

    class CopyOnCpu(tft.TorchBackend):
        _ALIGN = 4
        _MAPPED_BATCH_BYTES = 16
        copies = 0

        def _move(self, host: Any, device: Any) -> Any:
            self.copies += 1
            return host.clone()

    backend = CopyOnCpu()
    got = backend.finish_many(targets, buffers)
    assert backend.copies == 3
    for actual, expected in zip(got, buffers, strict=True):
        torch.testing.assert_close(actual, torch.from_numpy(expected))
    got[0].zero_()
    torch.testing.assert_close(got[3], torch.from_numpy(buffers[3]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_cuda_maps_local_weights_without_host_staging(tmp_path):
    real = _real()
    path = write_safetensors(tmp_path / "m.safetensors", _checkpoint(real))

    class NoStaging(tft.TorchBackend):
        def _raw(self, nbytes: int, device: Any) -> Any:
            raise AssertionError("a mapped local CUDA load must not allocate staging")

    model = tft.load(_meta(), path, device="cuda", backend=NoStaging()).result()
    assert model.head.weight is model.embed.weight
    for name, expected in real.state_dict().items():
        assert model.state_dict()[name].data_ptr() % 64 == 0
        torch.testing.assert_close(model.state_dict()[name].cpu(), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_mapped_cuda_batches_preserve_mixed_dtype_bytes(tmp_path):
    arrays = {
        "bf16": np.arange(4, dtype=np.float32).astype(ml_dtypes.bfloat16),
        "fp32": np.arange(4, dtype=np.float32),
        "fp8": np.arange(8, dtype=np.float32).astype(ml_dtypes.float8_e4m3fn),
        "ids": np.arange(2, dtype=np.int64),
    }
    path = write_safetensors(tmp_path / "mixed.safetensors", arrays)
    got = tft.load_arrays(path, device="cuda").result()
    for name, expected in arrays.items():
        assert got[name].dtype == tft.torch_dtype(expected.dtype)
        raw = got[name].cpu().reshape(-1).view(torch.uint8).numpy()
        assert raw.tobytes() == expected.tobytes()


def test_background_load_leaves_the_module_alone_until_done():
    real = _real()
    gate = threading.Event()
    store = RecordingStore({"m.safetensors": safetensors_bytes(_checkpoint(real))}, gate=gate)
    model = _meta()
    pending = tft.load(model, "m.safetensors", store=store)
    shape = pending.shape
    assert shape["block.0.weight"].is_meta
    assert shape["block.0.weight"].shape == (16, 8)
    assert shape["head.weight"] is shape["embed.weight"]
    assert model.block[0].weight.is_meta
    gate.set()
    assert pending.result(timeout=30) is model
    torch.testing.assert_close(model.block[0].weight, real.block[0].weight)


def test_the_shape_shows_skipped_tensors_as_they_stay(tmp_path):
    path = write_safetensors(tmp_path / "m.safetensors", _checkpoint(_real(), drop=("norm.weight",)))
    model = _meta()

    def keys(name: str, _: Any) -> Any:
        return None if name == "norm.weight" else name

    pending = tft.load(model, path, keys=keys, dtype=torch.bfloat16, strict=False)
    assert pending.shape["norm.weight"].dtype == torch.float32
    assert pending.shape["norm.bias"].dtype == torch.bfloat16
    pending.result(timeout=30)
    assert model.norm.weight.is_meta
    assert model.norm.weight.dtype == torch.float32


def test_big_endian_arrays_keep_their_values(tmp_path):
    np.savez(tmp_path / "be.npz", x=np.array([1.5, -2.0], dtype=">f4"), i=np.array([7], ">i8"))
    got = tft.load_arrays(tmp_path / "be.npz").result()
    torch.testing.assert_close(got["x"], torch.tensor([1.5, -2.0]))
    assert got["i"].dtype == torch.int64
    assert int(got["i"]) == 7


@pytest.mark.parametrize(
    "dtype",
    [ml_dtypes.bfloat16, ml_dtypes.float8_e4m3fn, ml_dtypes.float8_e5m2],
    ids=["bf16", "e4m3", "e5m2"],
)
def test_every_ml_dtype_reaches_torch(tmp_path, dtype):
    values = np.array([1.0, -2.0, 0.5], np.float32)
    path = write_safetensors(tmp_path / "m.safetensors", {"x": values.astype(dtype)})
    got = tft.load_arrays(path).result()["x"]
    assert got.dtype == tft.torch_dtype(np.dtype(dtype))
    torch.testing.assert_close(got.float(), torch.from_numpy(values))


def test_abandoned_batches_do_not_keep_their_arenas():
    import gc

    backend = tft.TorchBackend()
    targets = [Target((8,), np.dtype("float32"), torch.device("meta"))] * 3
    buffers = backend.host_buffers(targets)
    assert len(backend._arenas) == 1
    del buffers
    gc.collect()
    assert backend._arenas == {}


@pytest.mark.skipif(not (torch.cuda.is_available() or torch.backends.mps.is_available()), reason="no device")
def test_failed_loads_leave_the_backend_reusable():
    device = "cuda" if torch.cuda.is_available() else "mps"
    arrays = {f"k{i}": np.full(8, i, np.float32) for i in range(10)}

    class Failing(RecordingStore):
        def fetch(self, name: str, start: int, stop: int) -> Any:
            if start > 0:
                raise OSError("storage went away")
            return super().fetch(name, start, stop)

    backend = tft.TorchBackend()
    template = {k: torch.empty(8, device="meta") for k in arrays}
    failing = Failing({"m.safetensors": safetensors_bytes(arrays)})
    for _ in range(2):
        with pytest.raises(OSError, match="went away"):
            tft.load_state_dict(template, "m.safetensors", store=failing, backend=backend, device=device).result()
    working = RecordingStore({"m.safetensors": safetensors_bytes(arrays)})
    state = tft.load_state_dict(template, "m.safetensors", store=working, backend=backend, device=device).result()
    for i in range(10):
        torch.testing.assert_close(state[f"k{i}"].cpu(), torch.full((8,), float(i)))
    import gc

    gc.collect()
    assert backend._arenas == {}


def test_batched_transfers_convert_big_endian_arrays():
    class OnCpu(tft.TorchBackend):
        def _move(self, host: Any, device: Any) -> Any:
            return host.clone()

    backend = OnCpu()
    targets = [Target((2,), np.dtype(">f4"), torch.device("meta"))] * 2
    buffers = backend.host_buffers(targets)
    for buffer in buffers:
        buffer[...] = np.array([1.5, -2.0], ">f4")
    for tensor in backend.finish_many(targets, buffers):
        torch.testing.assert_close(tensor, torch.tensor([1.5, -2.0]))
    assert backend._arenas == {}
