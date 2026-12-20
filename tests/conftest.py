from importlib.util import find_spec

import pytest

_NEEDS = {
    "test_jax.py": "jax",
    "test_remote.py": "jax",
    "test_torch.py": "torch",
}

collect_ignore = [module for module, package in _NEEDS.items() if find_spec(package) is None]


@pytest.fixture(autouse=True)
def _isolated_cache(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> None:
    monkeypatch.delenv("TENSORFERRY_CACHE", raising=False)
    monkeypatch.delenv("TENSORFERRY_CACHE_MAX_BYTES", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path_factory.mktemp("xdg")))
