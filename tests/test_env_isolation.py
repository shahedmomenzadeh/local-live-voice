"""Tests for strict project-local cache and model path isolation."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from persian_voice.env_setup import find_project_root, setup_local_env


def test_cache_env_vars_stay_inside_project_cache():
    root = setup_local_env()
    cache_root = (root / ".cache").resolve()

    expected_vars = (
        "UV_CACHE_DIR",
        "UV_PYTHON_INSTALL_DIR",
        "HF_HOME",
        "HF_HUB_CACHE",
        "AVA_CACHE_DIR",
        "TORCH_HOME",
        "XDG_CACHE_HOME",
        "PIP_CACHE_DIR",
        "TMPDIR",
        "TEMP",
        "TMP",
    )
    for var in expected_vars:
        value = os.environ.get(var)
        assert value, f"{var} must be set"
        resolved = Path(value).resolve()
        assert resolved.is_relative_to(cache_root), f"{var}={resolved} escaped {cache_root}"
        assert resolved.exists(), f"{var}={resolved} directory was not created"


def test_tempfile_uses_local_tmp():
    root = setup_local_env()
    local_tmp = (root / ".cache" / "tmp").resolve()
    assert Path(tempfile.gettempdir()).resolve() == local_tmp


def test_setup_overrides_external_cache_paths(monkeypatch):
    root = find_project_root()
    monkeypatch.setenv("HF_HOME", "/tmp/bad-hf-home")
    monkeypatch.setenv("TORCH_HOME", "/root/.cache/torch")
    setup_local_env(project_root=root, load_dotenv_file=False)

    cache_root = (root / ".cache").resolve()
    assert Path(os.environ["HF_HOME"]).resolve().is_relative_to(cache_root)
    assert Path(os.environ["TORCH_HOME"]).resolve().is_relative_to(cache_root)


def test_local_model_directories_and_weights_present():
    root = setup_local_env()
    asr_dir = root / "models" / "asr" / "shenava-rizeh-v1.6"
    for filename in ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"):
        path = asr_dir / filename
        assert path.exists(), f"Missing ASR file: {path}"
        assert path.stat().st_size > 0, f"Empty ASR file: {path}"

    hf_hub = root / ".cache" / "huggingface" / "hub"
    assert hf_hub.exists()
    assert any("Ava-82M" in p.name for p in hf_hub.iterdir()), "Expected xmanii/Ava-82M cached in local HF_HUB_CACHE"
