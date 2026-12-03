# TensorFerry

TensorFerry streams model weights from disk or object storage. It reads safetensors and NumPy `.npz` checkpoints by byte range, so you can fetch a single embedding table as a NumPy array without downloading the whole model.

To load a full model, give TensorFerry a PyTorch module or a JAX pytree. It assembles the weights in the layout and dtype your model expects. Device transfers can begin as soon as the first weights are ready, while the rest are still loading.

## Features

- **Fetch tensors by name** from single-file or sharded checkpoints on disk, cloud storage, or the Hugging Face Hub.
- **Assemble model weights** by stacking, concatenating, or casting tensors as they load.
- **Load in the background** so device transfers and compilation can overlap checkpoint reads.
- **Reduce peak host memory** by releasing staging buffers as finished weights move onto the GPU.
- **Cache weights across runs** to reuse downloaded byte ranges and skip repeated casts or decompression.

## From checkpoint to first JAX prediction

![Two JAX workflows from checkpoint to first prediction. TensorFerry overlaps selected reads, remapping, device transfers, and compilation. In a separate ESM-C 6B GPU benchmark, the model process peaked at 2.8 GiB of host RAM with TensorFerry versus 25.5 GiB with the download-first loader.](docs/checkpoint-to-prediction.svg)

## Install

TensorFerry requires Python 3.12 or newer. Once the first release is on PyPI, add it to your project with uv.

```sh
uv add tensorferry
```

This install supports local files and HTTP(S), S3, GCS, and Hugging Face Hub (`hf://`) URLs.

## Read the embeddings from ESM-2

The 8M-parameter ESM-2 model stores its token embeddings in a 29.9 MiB checkpoint on the Hugging Face Hub. To fetch just the embedding table, pass its key to `load_arrays`. With caching disabled, `track_downloads` counts the bytes it takes to read the table from the Hub.

```python
import tensorferry as tf

source = "hf://facebook/esm2_t6_8M_UR50D@c731040fcd8d73dceaa04b0a8e6329b345b0f5df/model.safetensors"
key = "esm.embeddings.word_embeddings.weight"

with tf.track_downloads() as transfer:
    embeddings = tf.load_arrays(source, names=[key], cache=False).result()[key]

print(embeddings.shape)        # (33, 320)
print(transfer.snapshot()[0])  # 1090816 bytes received
```

TensorFerry first fetches 1 MiB from the start of the file to read its header. The header locates the embedding table, so the next read covers just its 41.25 KiB. Together those two reads bring the total transfer to **1.04 MiB**.

If you don't know the key, `tf.index(source)` lists each tensor's name, shape, dtype, and byte range without building any arrays. Both `index` and `load_arrays` accept local paths, S3 or GCS URLs, and HTTP(S) URLs that support range requests. For a sharded checkpoint, give either function the `.safetensors.index.json` file and TensorFerry will follow it to each shard's header.

You can also combine files and in-memory arrays in one load, use your own storage client, or load named tensors directly onto a PyTorch or JAX device. [Loading options](docs/loading.md)

## Cache weights across runs

TensorFerry caches weights on disk by default on supported POSIX systems. The ESM-2 example turns caching off to measure the download. Omit `cache=False` and try the same `source` and `key` twice.

```python
for _ in range(2):
    with tf.track_downloads() as transfer:
        embeddings = tf.load_arrays(source, names=[key]).result()[key]
    print(transfer.snapshot()[0])
```

With an empty cache, the first load fetches the byte ranges it needs. The second reads them from disk and prints **0**. If you ask for another tensor from the same file, TensorFerry fetches any missing ranges. Processes can share the same cache directory on POSIX systems with `preadv`.

The cache also saves work after download. If your model uses bfloat16 weights from a float32 checkpoint, TensorFerry can keep the converted arrays at their final size. It can do the same for decompressed `.npz` members. To cap disk usage, set a budget such as `TENSORFERRY_CACHE_MAX_BYTES=20G`. Source ranges and converted arrays share that budget, and TensorFerry evicts the least recently used entries it can release.

Set `TENSORFERRY_CACHE` to a directory to move the cache or to `off` to disable it across an application. To bypass it for one load, pass `cache=False`. By default, TensorFerry trusts the cached copy, which suits a pinned revision like the one above. If the contents can change at the same URL, use `tf.Cache(revalidate=True)` to check the source version on first access. [Cache configuration](docs/loading.md#configure-the-disk-cache)

## Load the same weights into different model layouts

The ESM-2 embedding table was ready to use as stored. When a model needs a different layout, you can tell TensorFerry how the stored tensors fit together. Consider an attention checkpoint with three 4 × 4 matrices, one each for the query, key, and value projections.

```python
import numpy as np

eye = np.eye(4, dtype=np.float32)
np.savez("attention.npz", q=eye, k=2 * eye, v=3 * eye)
```

### Fill a fused PyTorch projection

One PyTorch linear layer can compute all three projections at once. Its `weight` parameter needs 12 rows, so `Concat` joins `q`, `k`, and `v` along their rows in that order. Creating the layer on the `meta` device avoids allocating weights that the load would immediately replace.

```python
import torch
from tensorferry import Concat
from tensorferry.torch import load

qkv = torch.nn.Linear(4, 12, bias=False, device="meta")
weight = Concat(["q", "k", "v"], axis=0)
load(qkv, "attention.npz", keys=lambda name, tensor: weight, device="cpu").result()
print(qkv(torch.ones(4)).reshape(3, 4)[:, 0].tolist())  # [1.0, 2.0, 3.0]
```

Once `.result()` returns, you can call the layer directly. TensorFerry updates the module in place, replacing its parameters and persistent buffers while keeping tied weights shared. If the checkpoint names already match the module's `state_dict()`, you can omit `keys`. To load floating-point weights as bfloat16 on a CUDA GPU, pass `dtype=torch.bfloat16, device="cuda"`.

If you need the populated state dictionary itself, `tensorferry.torch.load_state_dict(module, source).result()` gives you the tensors while preserving the original module.

### Compile in JAX while weights load

In JAX, the same three matrices can form a batch. `Stack` adds a leading axis so `matmul` can apply all three projections to one vector. To compile that operation, JAX needs to know the shape and dtype of the weights. Both are available in `pending.shape` as soon as this load starts.

```python
import jax
import jax.numpy as jnp
from tensorferry import Stack
from tensorferry.jax import load

template = jax.ShapeDtypeStruct((3, 4, 4), jnp.float32)
weights = Stack(["q", "k", "v"], axis=0)
pending = load(template, "attention.npz", keys=lambda path, target: weights)
x = jnp.ones(4, dtype=jnp.float32)
project = jax.jit(jnp.matmul).lower(pending.shape, x).compile()
print(project(pending.result(), x)[:, 0].tolist())  # [1.0, 2.0, 3.0]
```

The compiled function gets the actual weights from `pending.result()`, which waits for the load to finish. When you load a nested pytree, `.result()` returns the filled tree. By default, TensorFerry matches its leaves to checkpoint keys using dotted paths such as `blocks.0.weight`. To distribute the arrays across devices, pass a JAX `Sharding` as the `device` argument.

## How TensorFerry plans a load

Before assembling weights for PyTorch or JAX, TensorFerry checks how the checkpoint maps to the model. With the default `strict=True`, `.result()` reports missing keys, unexpected keys, and incompatible shapes together in a `CheckpointMismatchError`. To load one subtree or allow known extra keys, use `prefix` or `ignore`. A `keys` callback can also map individual tensors to slices of a destination array. [Model mapping and placement](docs/loading.md#map-checkpoint-keys-to-a-model)

Once it has a plan, TensorFerry groups nearby weights into byte ranges it can read concurrently. Reading across a small gap between weights can save a network round trip. For `.npz` files, TensorFerry indexes the archive's member headers so it can find individual arrays and decompress those stored with deflate.

A local safetensors file can back compatible NumPy arrays and CPU PyTorch tensors directly through a copy-on-write memory map. For GPU loads, TensorFerry releases host staging buffers as transfers finish. The `staging_bytes` setting on `tf.StreamingLoader` controls the budget for those buffers. A read that needs more room can run on its own.

In an archived ESM-C 6B benchmark, the download-first workflow fetched six float32 shards from GCS and loaded them with `EsmcModel.from_pretrained`. TensorFerry streamed the same weights to CUDA. Both used bfloat16 on the GPU and ran in fresh JAX processes on a G4 VM in the bucket's region. Through the first prediction, the model process's peak resident set size was **25.5 GiB** with the download-first loader and **2.8 GiB** with TensorFerry. [Archived benchmark results](https://github.com/Revanta-Inc/tensorferry/blob/fdbe378feab9de4df292bbc245a666056cd1a3f7/README.md#numbers)

While a load runs, `pending.progress` counts completed output bytes. The download counter in the ESM-2 example measures bytes received over the network, which can be much smaller on a cache hit. [Progress and cancellation](docs/loading.md#monitor-a-background-load)

## Measure throughput on your storage

Run both benchmark modes on the same checkpoint. `ceiling` measures how fast your storage serves raw byte ranges. `sweep` bypasses TensorFerry's cache and measures the full load, including the work of building the NumPy arrays. [Benchmark script](scripts/bench_remote.py)

```sh
url=gs://your-bucket/model.safetensors
python scripts/bench_remote.py ceiling "$url" --workers 4,16 --chunk-mib 8,32
python scripts/bench_remote.py sweep "$url" --workers 4,16 --chunk-mib 8,32
```

Licensed under [Apache 2.0](LICENSE).
