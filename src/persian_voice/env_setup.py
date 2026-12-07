"""Project-local cache and environment isolation bootstrap.

Must be called before importing ML/HF/torch libraries so no artifacts are ever
written to global directories (~/.cache, ~/.local, /tmp).
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from dotenv import load_dotenv

_CACHE_SUBDIRS: tuple[tuple[str, str], ...] = (
    ("UV_CACHE_DIR", "uv"),
    ("UV_PYTHON_INSTALL_DIR", "uv-python"),
    ("HF_HOME", "huggingface"),
    ("HF_HUB_CACHE", "huggingface/hub"),
    ("AVA_CACHE_DIR", "huggingface"),
    ("TORCH_HOME", "torch"),
    ("XDG_CACHE_HOME", "xdg"),
    ("PIP_CACHE_DIR", "pip"),
    ("TMPDIR", "tmp"),
)


def find_project_root() -> Path:
    """Locate the repository root containing pyproject.toml."""
    env_root = os.environ.get("PROJECT_ROOT")
    if env_root:
        candidate = Path(env_root).resolve()
        if (candidate / "pyproject.toml").exists():
            return candidate

    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "pyproject.toml").exists():
            return parent

    return Path.cwd().resolve()


def _resolve_isolated_path(raw_value: str | None, root: Path, default_rel: str) -> Path:
    """Resolve a path under root/.cache, overriding any external/global path."""
    cache_root = (root / ".cache").resolve()
    if raw_value:
        candidate = Path(raw_value)
        if not candidate.is_absolute():
            candidate = (root / candidate).resolve()
        else:
            candidate = candidate.resolve()
        try:
            candidate.relative_to(cache_root)
            return candidate
        except ValueError:
            pass
    return (cache_root / default_rel).resolve()


def setup_local_env(
    project_root: Path | None = None,
    load_dotenv_file: bool = True,
    override_dotenv: bool = False,
) -> Path:
    """Configure environment variables and directories for strict local isolation."""
    root = (project_root or find_project_root()).resolve()

    if load_dotenv_file:
        dotenv_path = root / ".env"
        if dotenv_path.exists():
            load_dotenv(dotenv_path, override=override_dotenv)

    os.environ["PROJECT_ROOT"] = str(root)
    os.environ.setdefault("UV_LINK_MODE", "copy")

    for env_var, rel_subdir in _CACHE_SUBDIRS:
        target = _resolve_isolated_path(os.environ.get(env_var), root, rel_subdir)
        target.mkdir(parents=True, exist_ok=True)
        os.environ[env_var] = str(target)

    tmpdir = os.environ["TMPDIR"]
    os.environ["TEMP"] = tmpdir
    os.environ["TMP"] = tmpdir
    tempfile.tempdir = tmpdir

    (root / "models" / "asr" / "shenava-rizeh-v1.6").mkdir(parents=True, exist_ok=True)
    (root / "models" / "tts" / "ava-82m").mkdir(parents=True, exist_ok=True)

    return root
