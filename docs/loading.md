# Loading options

## Choose the result you need

Use `load_arrays` when you want tensors by checkpoint name. Pass `names=[...]` for a subset or omit `names` to load them all. Each call returns a `Pending` whose `.result()` is a dictionary keyed by those names.

| Result | Call |
| --- | --- |
| NumPy arrays | `tensorferry.load_arrays(source)` |
| PyTorch tensors on CPU or GPU | `tensorferry.torch.load_arrays(source, device="cpu")` or `device="cuda"` |
| JAX arrays on a device or sharding | `tensorferry.jax.load_arrays(source, device=jax.devices()[0])` or pass a JAX `Sharding`. The default for this function is host NumPy arrays. |

If you have a PyTorch module or a mapping of tensor names to template tensors, `tensorferry.torch.load_state_dict(template, source).result()` builds a state dictionary with the template's layout. Use this form when another component owns the step that installs the weights.

## Combine sources or bring a storage client

When weights live in several files, you can pass a list such as `["encoder.safetensors", "head.npz"]` to `index` or any of the loaders. You can also include a mapping of names to in-memory arrays in that list. tensorferry builds one index across the sources, so each tensor name must be unique.

For `hf://` URLs, tensorferry first checks the local Hugging Face Hub cache (`HF_HUB_CACHE`, `HUGGINGFACE_HUB_CACHE`, or `$HF_HOME/hub`) and serves files directly from there when present; anything not found locally is downloaded into tensorferry's cache. For a private Hugging Face repository, an `hf://` URL uses `HF_TOKEN` or the locally saved Hub token. Remote requests send `tensorferry/<version>` as the HTTP `User-Agent` by default; override it with `tf.ObjectStore(url, user_agent=...)` (or `client_options={"user_agent": ...}`), `tf.set_user_agent(...)`, or the `TENSORFERRY_USER_AGENT` environment variable. To reuse a storage client you already have, pass the object name and the store separately. For example, `tf.index("model.safetensors", store=tf.FsspecStore(fs, root="bucket/checkpoints"))` uses your existing fsspec filesystem `fs`. For an obstore client, use `store=tf.ObjectStore(client)`.

## Map checkpoint keys to a model

With the default key mapping, `prefix="encoder"` loads `encoder.weight` into a target named `weight` and scopes strict checks to that prefix. Use `ignore=["training.step"]` to allow a known extra checkpoint key. For a partial load, `strict=False` allows missing and extra keys while still checking shapes. A missing target retains its original value, so a skipped `meta` tensor or shape-only JAX leaf remains a placeholder.

For more involved mappings, the `keys` callback receives a parameter name and tensor in PyTorch, or a key path and target shape/dtype in JAX. Return a string to rename a weight, a `Stack` or `Concat` to combine weights, or a sequence of `Part` objects to fill explicit destination slices. For example, these parts fill the top and bottom rows of a four-row target. Each element of the target must be covered exactly once.

```python
import numpy as np
import torch
from tensorferry import Part
from tensorferry.torch import load_state_dict

source = {"upper": np.ones((2, 3), np.float32), "lower": np.zeros((2, 3), np.float32)}
template = {"weight": torch.empty(4, 3, device="meta")}
rows = [Part("upper", at=(slice(0, 2),)), Part("lower", at=(slice(2, 4),))]
state = load_state_dict(template, source, keys=lambda name, tensor: rows).result()
print(state["weight"][:, 0].tolist())  # [1.0, 1.0, 0.0, 0.0]
```

You can also choose placement per tensor. In PyTorch, `device` can be a function of the state dictionary name and the current tensor. In JAX it can be a function of the key path and leaf, returning a device, a sharding, or `None` to keep that leaf in NumPy. By default the JAX model loader fills shape-only leaves and existing floating-point or complex arrays, preserving other leaves and the tree structure.

## Monitor a background load

`pending.result(timeout=30)` waits up to 30 seconds. A timeout leaves the load running. Call `pending.cancel()` to stop an active load, then `.result()` will raise `concurrent.futures.CancelledError` once cancellation takes effect.

For a progress display, choose the counter that matches what you're showing. `pending.progress` returns completed and total output bytes for one load. For tensorferry's built-in remote stores, `tf.track_downloads()` counts payload bytes across loads started inside its context, including header reads. Its `snapshot()` returns bytes received and an estimated total. The total can be `None` during discovery and can change as loads start or finish.

## Configure the disk cache

tensorferry uses a disk cache by default for checkpoint loads and index reads. The cache lives in `$XDG_CACHE_HOME/tensorferry` or, if unset, `~/.cache/tensorferry`. If the platform lacks POSIX file locks or `preadv`, or the default directory is unavailable, reads proceed uncached.

Set `TENSORFERRY_CACHE` to a directory to choose another location, or set it to `off` to disable caching. You can also pass `cache=False` to bypass the cache for one call, or pass a directory or `Cache` instance to override the environment. For calls that omit `cache`, `TENSORFERRY_CACHE_MAX_BYTES` sets the shared disk budget.

`tf.Cache(root, max_bytes="20G")` gives cached source ranges and converted arrays a shared disk budget. tensorferry makes room by evicting the least recently used entries it can release. A source file larger than the budget bypasses the source cache even if you request only one small tensor. To keep just one kind of data, set `sources=False` or `arrays=False`.

For mutable remote objects, `revalidate=True` checks the store's version or ETag when the cache first opens each file. If the store supplies no version identifier, the revalidating cache reads that source directly. For a pinned URL, the default policy lets a later run use the ranges already on disk even when the remote store is unavailable.

If you've already downloaded an exact copy, `cache.adopt(url, path, link=False)` seeds the cache from that file. The caller is responsible for the contents matching the remote object. By default `adopt` tries to hard-link the file, so in-place edits would affect the cached copy. Use `cache.clear()` to evict cached files that are free to remove.
