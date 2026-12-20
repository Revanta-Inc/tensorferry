import io
import os
from pathlib import Path

import numpy as np
import obstore
import pytest
from obstore.store import MemoryStore

import tensorferry as tf
from tests._files import safetensors_bytes, seed_hf_cache

# Use an unsigned S3 client to test without credentials.
ESM2 = "hf://facebook/esm2_t6_8M_UR50D@c731040fcd8d73dceaa04b0a8e6329b345b0f5df/model.safetensors"


@pytest.mark.parametrize("base", ["s3://bucket/prefix/", "gs://bucket/prefix/", "hf://org/repo/", "file:///tmp/"])
def test_join_preserves_url_schemes(base):
    assert tf.join(base, "model", "weights.npz") == base + "model/weights.npz"
    assert tf.is_url(base) == (not base.startswith("file://"))


def test_local_locations_and_file_urls(tmp_path):
    source = tmp_path / "weights.npz"
    assert tf.join(tmp_path, "weights.npz") == source
    assert not tf.is_url(source)
    assert not tf.exists(source)
    source.write_bytes(b"checkpoint")
    assert tf.exists(source.as_uri())
    assert tf.exists(source)


def test_exists_uses_store_metadata_and_propagates_failures():
    store = tf.MemoryStore({"weights": b"checkpoint"})
    assert tf.exists("weights", store=store)
    assert not tf.exists("missing", store=store)

    class BrokenStore(tf.MemoryStore):
        def size(self, name):
            raise PermissionError("credentials rejected")

    with pytest.raises(PermissionError, match="credentials rejected"):
        tf.exists("weights", store=BrokenStore())


def test_exists_handles_obstore_missing_objects():
    underlying = MemoryStore()
    store = tf.ObjectStore(underlying)
    assert not tf.exists("weights", store=store)
    obstore.put(underlying, "weights", b"checkpoint")
    assert tf.exists("weights", store=store)


@pytest.fixture
def no_token(monkeypatch, tmp_path):
    for name in ("HF_TOKEN", "HF_TOKEN_PATH", "HF_ENDPOINT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))


@pytest.mark.parametrize(
    ("url", "https"),
    [
        ("hf://facebook/esm2_t6_8M_UR50D", "https://huggingface.co/facebook/esm2_t6_8M_UR50D/resolve/main"),
        ("hf://org/repo@v1.0.0/sub/dir", "https://huggingface.co/org/repo/resolve/v1.0.0/sub/dir"),
        ("hf://org/repo@refs%2Fpr%2F3", "https://huggingface.co/org/repo/resolve/refs%2Fpr%2F3"),
        ("hf://datasets/org/data@abc123/x", "https://huggingface.co/datasets/org/data/resolve/abc123/x"),
        ("hf://spaces/org/app", "https://huggingface.co/spaces/org/app/resolve/main"),
    ],
)
def test_hf_urls_are_spelled_as_huggingface_hub_spells_them(url, https, no_token):
    assert tf.hub_url(url) == https


def test_hf_urls_need_a_namespaced_repository(no_token, monkeypatch):
    for url in ("hf://gpt2", "hf://org/", "hf://datasets/org"):
        with pytest.raises(ValueError, match="<namespace>/<repo>"):
            tf.hub_url(url)
    monkeypatch.setenv("HF_ENDPOINT", "https://hub.example.org/")
    assert tf.hub_url("hf://org/repo") == "https://hub.example.org/org/repo/resolve/main"


def test_the_token_is_found_where_huggingface_hub_finds_it(no_token, monkeypatch, tmp_path):
    assert tf.hub_token() is None
    (tmp_path / "hf").mkdir()
    (tmp_path / "hf" / "token").write_text("hf_saved\n")
    assert tf.hub_token() == "hf_saved"
    (tmp_path / "elsewhere").write_text("hf_path")
    monkeypatch.setenv("HF_TOKEN_PATH", str(tmp_path / "elsewhere"))
    assert tf.hub_token() == "hf_path"
    monkeypatch.setenv("HF_TOKEN", "hf_env")
    assert tf.hub_token() == "hf_env"


def test_the_token_is_sent_and_not_shown(no_token, monkeypatch):
    monkeypatch.delenv("TENSORFERRY_USER_AGENT", raising=False)
    assert "default_headers" not in (tf.ObjectStore("hf://org/repo").store.client_options or {})
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    store = tf.ObjectStore("hf://org/repo", client_options={"timeout": "60s"})
    assert store.store.client_options == {
        "default_headers": {"authorization": b"Bearer hf_secret"},
        "timeout": "60s",
        "user_agent": tf.default_user_agent(),
    }
    assert "hf_secret" not in repr(store)
    assert tf.ObjectStore("hf://org/repo", token="hf_given").store.client_options["default_headers"] == {
        "authorization": b"Bearer hf_given"
    }
    with pytest.raises(TypeError, match="hf://"):
        tf.ObjectStore("s3://bucket/prefix", token="hf_given", skip_signature=True, region="auto")


@pytest.fixture
def clean_user_agent(monkeypatch):
    monkeypatch.delenv("TENSORFERRY_USER_AGENT", raising=False)
    tf.set_user_agent(None)
    yield
    tf.set_user_agent(None)


def test_default_user_agent_uses_tensorferry_and_version(clean_user_agent):
    expected = f"tensorferry/{tf.__version__}"
    assert tf.default_user_agent() == expected
    assert tf.user_agent() == expected
    assert tf.ObjectStore("https://example.com/checkpoints").store.client_options == {"user_agent": expected}
    assert tf.ObjectStore("s3://bucket/prefix", skip_signature=True, region="auto").store.client_options == {
        "user_agent": expected
    }


def test_user_agent_override_precedence_and_validation(clean_user_agent, monkeypatch):
    default = tf.default_user_agent()

    monkeypatch.setenv("TENSORFERRY_USER_AGENT", "   ")
    assert tf.user_agent() == default

    monkeypatch.setenv("TENSORFERRY_USER_AGENT", "ci-runner/2.0")
    assert tf.user_agent() == "ci-runner/2.0"
    assert tf.ObjectStore("https://example.com/a").store.client_options["user_agent"] == "ci-runner/2.0"

    tf.set_user_agent(f"myapp/1.0 {default}")
    assert tf.user_agent() == f"myapp/1.0 {default}"
    assert tf.ObjectStore("https://example.com/a").store.client_options["user_agent"] == f"myapp/1.0 {default}"

    # Per-store overrides beat both process-wide and env overrides.
    assert (
        tf.ObjectStore("https://example.com/a", user_agent="per-store/3.0").store.client_options["user_agent"]
        == "per-store/3.0"
    )
    assert (
        tf.ObjectStore("https://example.com/a", client_options={"user_agent": "via-options/4.0"}).store.client_options[
            "user_agent"
        ]
        == "via-options/4.0"
    )
    # Explicit User-Agent header in default_headers is left alone.
    header_opts = tf.ObjectStore(
        "https://example.com/a", client_options={"default_headers": {"User-Agent": "header/5.0"}}
    ).store.client_options
    assert header_opts == {"default_headers": {"user-agent": b"header/5.0"}}

    # Resetting falls back to env, then default.
    tf.set_user_agent(None)
    assert tf.user_agent() == "ci-runner/2.0"
    monkeypatch.delenv("TENSORFERRY_USER_AGENT")
    assert tf.user_agent() == default

    with pytest.raises(ValueError, match="non-empty"):
        tf.set_user_agent("")
    with pytest.raises(ValueError, match="non-empty"):
        tf.ObjectStore("https://example.com/a", user_agent="  ")
    with pytest.raises(TypeError, match="not both"):
        tf.ObjectStore("https://example.com/a", user_agent="a/1", client_options={"user_agent": "b/2"})
    with pytest.raises(TypeError, match="URL"):
        tf.ObjectStore(MemoryStore(), user_agent="a/1")


def test_resolve_picks_up_user_agent_changes_without_changing_store_url(clean_user_agent, monkeypatch):
    url = "https://example.com/models/weights.safetensors"
    b1 = tf.resolve(url)
    b2 = tf.resolve(url)
    assert b1.store is b2.store
    assert b1.store.store.client_options["user_agent"] == tf.default_user_agent()

    tf.set_user_agent("myapp/1.0")
    b3 = tf.resolve(url)
    assert b3.store is not b1.store
    assert b3.store.store.client_options["user_agent"] == "myapp/1.0"
    assert b3.store.url == b1.store.url == "https://example.com/models"

    tf.set_user_agent(None)
    monkeypatch.setenv("TENSORFERRY_USER_AGENT", "env-app/2.0")
    b4 = tf.resolve(url)
    assert b4.store.store.client_options["user_agent"] == "env-app/2.0"
    assert b4.store.url == b1.store.url


def test_hf_urls_serve_from_local_hf_cache_offline(tmp_path, monkeypatch):
    hub_cache = tmp_path / "hf_hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(hub_cache))

    for method in ("get", "get_range", "head"):

        def _fail(*args, _method=method, **kwargs):
            raise AssertionError(f"unexpected network call: obstore.{_method}")

        monkeypatch.setattr(obstore, method, _fail)

    weights = {"w": np.arange(16, dtype=np.float32)}
    raw_st = safetensors_bytes(weights)

    buf = io.BytesIO()
    np.savez(buf, **weights)
    raw_npz = buf.getvalue()

    commit_main, commit_pin, commit_tag, commit_pr = "1" * 40, "2" * 40, "3" * 40, "4" * 40
    seed_hf_cache(hub_cache, "org/repo", "model.safetensors", raw_st, revision="main", commit=commit_main)
    seed_hf_cache(hub_cache, "org/repo", "weights.npz", raw_npz, revision="main", commit=commit_main)
    seed_hf_cache(hub_cache, "org/repo", "model.safetensors", raw_st, revision=commit_pin, commit=commit_pin)
    seed_hf_cache(hub_cache, "org/repo", "sub/dir/model.safetensors", raw_st, revision="v1.0.0", commit=commit_tag)
    seed_hf_cache(hub_cache, "org/repo", "model.safetensors", raw_st, revision="refs/pr/3", commit=commit_pr)
    seed_hf_cache(hub_cache, "org/data", "model.safetensors", raw_st, kind="datasets", commit=commit_main)
    seed_hf_cache(hub_cache, "org/app", "model.safetensors", raw_st, kind="spaces", commit=commit_main, symlink=False)

    urls = [
        "hf://org/repo/model.safetensors",
        f"hf://org/repo@{commit_pin}/model.safetensors",
        "hf://org/repo@v1.0.0/sub/dir/model.safetensors",
        "hf://org/repo@refs%2Fpr%2F3/model.safetensors",
        "hf://datasets/org/data/model.safetensors",
        "hf://spaces/org/app/model.safetensors",
    ]
    for url in urls:
        assert tf.exists(url)
        assert list(tf.index(url)) == ["w"]
        with tf.track_downloads() as progress:
            loaded = tf.load_arrays(url).result()
        assert progress.snapshot() == (0, 0)
        np.testing.assert_array_equal(loaded["w"], weights["w"])

    with tf.track_downloads() as progress:
        direct = tf.load_arrays("model.safetensors", store=tf.ObjectStore("hf://org/repo"), cache=False).result()
        npz_loaded = tf.load_arrays("hf://org/repo/weights.npz", cache=False).result()
    assert progress.snapshot() == (0, 0)
    np.testing.assert_array_equal(direct["w"], weights["w"])
    np.testing.assert_array_equal(npz_loaded["w"], weights["w"])


def test_hf_cache_env_var_precedence(tmp_path, monkeypatch):
    def _weights(val: float) -> bytes:
        return safetensors_bytes({"w": np.full(4, val, dtype=np.float32)})

    xdg_hub = tmp_path / "xdg" / "huggingface" / "hub"
    hf_home = tmp_path / "hf_home"
    legacy_hub = tmp_path / "legacy_hub"
    hub_cache = tmp_path / "hub_cache"

    seed_hf_cache(xdg_hub, "org/prec", "m.safetensors", _weights(1.0))
    seed_hf_cache(hf_home / "hub", "org/prec", "m.safetensors", _weights(2.0))
    seed_hf_cache(legacy_hub, "org/prec", "m.safetensors", _weights(3.0))
    seed_hf_cache(hub_cache, "org/prec", "m.safetensors", _weights(4.0))

    url = "hf://org/prec/m.safetensors"
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert float(tf.load_arrays(url, cache=False).result()["w"][0]) == 1.0

    monkeypatch.setenv("HF_HOME", str(hf_home))
    assert float(tf.load_arrays(url, cache=False).result()["w"][0]) == 2.0

    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(legacy_hub))
    assert float(tf.load_arrays(url, cache=False).result()["w"][0]) == 3.0

    monkeypatch.setenv("HF_HUB_CACHE", str(hub_cache))
    assert float(tf.load_arrays(url, cache=False).result()["w"][0]) == 4.0


def test_hf_cache_ignores_broken_symlinks_empty_refs_and_unsafe_paths(tmp_path, monkeypatch):
    hub_cache = tmp_path / "hf_hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(hub_cache))

    commit = "b" * 40
    storage = hub_cache / "models--org--safe"
    (storage / "refs").mkdir(parents=True)
    (storage / "refs" / "empty").write_text("   \n", encoding="utf-8")
    (storage / "refs" / "escape").write_text("../../outside\n", encoding="utf-8")
    (storage / "refs" / "main").write_text(f"{commit}\n", encoding="utf-8")

    snap = storage / "snapshots" / commit
    snap.mkdir(parents=True)
    (snap / "dangling.safetensors").symlink_to("../../blobs/does-not-exist")
    (snap / "subdir").mkdir()
    (tmp_path / "secret.safetensors").write_bytes(b"secret")

    from tensorferry.store import _hub_cache_path, _parse_hub_url

    store = tf.ObjectStore("hf://org/safe")
    assert store._local_path("dangling.safetensors") is None
    assert store._local_path("subdir") is None
    assert store._local_path("../secret.safetensors") is None
    assert store._local_path("/etc/passwd") is None
    assert tf.ObjectStore("hf://org/safe@empty")._local_path("m.safetensors") is None
    assert tf.ObjectStore("hf://org/safe@escape")._local_path("m.safetensors") is None
    assert _hub_cache_path(_parse_hub_url("hf://org/safe@..%2F..%2Foutside"), "m.safetensors") is None


@pytest.mark.remote
@pytest.mark.skipif(not os.environ.get("TENSORFERRY_TEST_HUB"), reason="set TENSORFERRY_TEST_HUB=1 to read the Hub")
def test_a_public_hub_checkpoint_reads_as_the_released_file():
    index = tf.index(ESM2)
    key = "esm.embeddings.word_embeddings.weight"
    got = tf.load_arrays(ESM2, names=[key]).result()[key]
    assert got.shape == (33, 320)
    local = Path(__file__).resolve().parents[5] / "weights" / "esm2" / "esm2_t6_8M_UR50D.safetensors"
    if local.exists():
        mine = tf.index(local)
        assert {k: (t.shape, t.start, t.stop) for k, t in index.items()} == {
            k: (t.shape, t.start, t.stop) for k, t in mine.items()
        }
        np.testing.assert_array_equal(got, tf.load_arrays(local, names=[key]).result()[key])
