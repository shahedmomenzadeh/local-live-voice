"""Central ASR/TTS model catalog, installation detection, HuggingFace cards, and on-demand downloads."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loguru import logger

from persian_voice.env_setup import setup_local_env
from persian_voice.services.tts_engines import (
    TTS_CATALOG,
    TTSModelSpec,
    TTSRegistry,
    get_tts_registry,
)

PERSIAN_G2P_TINY_REPO = "mehdi-hf/persian-g2p-tiny"
PERSIAN_G2P_TINY_REV = "3f6994c82e52628fe948102a7009d281fc9aa99d"

SHENAVA_FILES = (
    "encoder.int8.onnx",
    "decoder.int8.onnx",
    "joiner.int8.onnx",
    "tokens.txt",
)

NIAGARA_COMMON_FILES = (
    "config.json",
    "config.py",
    "feature_extraction.py",
    "model.py",
    "preprocessor_config.json",
    "sentencepiece_1024.model",
    "tokenization.py",
    "tokenizer_config.json",
)

TINY_AVA_FILES = (
    "onnx/tiny-ava-v2.onnx",
    "onnx/tiny-ava-v2.json",
    "config_v2.json",
)

TINY_VOCA_PATTERNS = (
    "tiny-voca-persian.pt",
    "config.json",
    "code/**",
)

GOOYA_PATTERNS = (
    "gooya_tts/**",
    "frontend/**",
    "acoustic.safetensors",
    "vocoder.safetensors",
    "gooya_config.json",
)

KOKORO_VOICES = (
    "af_heart",
    "af_bella",
    "af_sky",
    "af_nova",
    "am_adam",
    "am_michael",
    "bf_emma",
    "bm_george",
)

KOKORO_PATTERNS = (
    "config.json",
    "kokoro-v1_0.pth",
    *(f"voices/{v}.pt" for v in KOKORO_VOICES),
)


@dataclass(frozen=True, slots=True)
class ASRModelSpec:
    """Metadata for a supported speech recognition (ASR) model."""

    id: str
    name: str
    language: str
    description: str
    params_label: str
    size_label: str
    repo_id: str
    model_card_url: str


ASR_CATALOG: tuple[ASRModelSpec, ...] = (
    ASRModelSpec(
        id="shenava-rizeh-v1.6",
        name="Shenava-Rizeh v1.6",
        language="fa",
        description="Fast offline Persian speech recognition (sherpa-onnx int8 transducer)",
        params_label="CPU · ONNX Int8",
        size_label="~70 MB",
        repo_id="Reza2kn/Shenava-Rizeh-v1.6-sherpa-onnx",
        model_card_url="https://huggingface.co/Reza2kn/Shenava-Rizeh-v1.6-sherpa-onnx",
    ),
    ASRModelSpec(
        id="niagara-84m-batch.en",
        name="Niagara 84M English",
        language="en",
        description="Low-latency English speech recognition (AOTInductor CUDA/CPU)",
        params_label="84M · GPU/CPU",
        size_label="~850 MB",
        repo_id="abr-ai/niagara-84m-batch.en",
        model_card_url="https://huggingface.co/abr-ai/niagara-84m-batch.en",
    ),
)

_ASR_INDEX: dict[str, ASRModelSpec] = {spec.id: spec for spec in ASR_CATALOG}
_TTS_INDEX: dict[str, TTSModelSpec] = {spec.id: spec for spec in TTS_CATALOG}


def _non_empty(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _has_hf_snapshot(project_root: Path, repo_dir_name: str) -> bool:
    root = Path(project_root)
    candidates = (
        root / ".cache" / "huggingface" / "hub" / repo_dir_name / "snapshots",
        root / ".cache" / "huggingface" / "huggingface" / "hub" / repo_dir_name / "snapshots",
    )
    for snap_root in candidates:
        if snap_root.is_dir():
            for child in snap_root.iterdir():
                if child.is_dir() and any(child.iterdir()):
                    return True
    return False


def asr_model_id_for_language(language: str) -> str:
    """Return the ASR model ID used for 'fa' or 'en'."""
    return "niagara-84m-batch.en" if (language or "").strip().lower() == "en" else "shenava-rizeh-v1.6"


def is_asr_model_installed(project_root: Path, model_id: str) -> bool:
    """Return True if all required local files exist for an ASR model."""
    root = Path(project_root)
    if model_id == "shenava-rizeh-v1.6":
        base = root / "models" / "asr" / "shenava-rizeh-v1.6"
        return all(_non_empty(base / rel) for rel in SHENAVA_FILES)
    if model_id == "niagara-84m-batch.en":
        base = root / "models" / "asr" / "niagara-84m-batch.en"
        core_ok = all(_non_empty(base / rel) for rel in ("config.json", "model.py", "sentencepiece_1024.model"))
        pt2_ok = _non_empty(base / "niagara-84m-batch.en-cuda.pt2") or _non_empty(
            base / "niagara-84m-batch.en-cpu.pt2"
        )
        return core_ok and pt2_ok
    return False


def is_tts_model_installed(project_root: Path, model_id: str) -> bool:
    """Return True if all required local files/cache exist for a TTS model."""
    root = Path(project_root)
    if model_id == "ava-82m":
        return _has_hf_snapshot(root, "models--xmanii--Ava-82M")
    if model_id == "tiny-ava":
        return _non_empty(root / "models" / "tts" / "tiny-ava" / "onnx" / "tiny-ava-v2.onnx")
    if model_id == "tiny-voca-persian":
        base = root / "models" / "tts" / "tiny-voca-persian"
        return _non_empty(base / "tiny-voca-persian.pt") and _non_empty(base / "code" / "tiny_voca" / "infer.py")
    if model_id == "gooya-v2":
        base = root / "models" / "tts" / "gooya-v2"
        return all(
            _non_empty(base / rel)
            for rel in ("gooya_config.json", "acoustic.safetensors", "vocoder.safetensors")
        )
    if model_id == "kokoro-82m":
        base = root / "models" / "tts" / "kokoro-82m"
        return (
            _non_empty(base / "config.json")
            and _non_empty(base / "kokoro-v1_0.pth")
            and _non_empty(base / "voices" / "af_heart.pt")
        )
    return False


def has_any_installed_models(project_root: Path) -> bool:
    """Return True if at least one ASR model and at least one TTS model are installed."""
    has_asr = any(is_asr_model_installed(project_root, spec.id) for spec in ASR_CATALOG)
    has_tts = any(is_tts_model_installed(project_root, spec.id) for spec in TTS_CATALOG)
    return has_asr and has_tts


def best_installed_tts_for_language(project_root: Path, language: str) -> tuple[str, str] | None:
    """Return the first installed (model_id, voice_id) matching language, or None."""
    lang = "en" if (language or "").strip().lower() == "en" else "fa"
    target_tag = "EN" if lang == "en" else "FA"
    preferred_order = (
        ("kokoro-82m", "tiny-ava")
        if lang == "en"
        else ("ava-82m", "tiny-ava", "tiny-voca-persian", "gooya-v2")
    )
    for model_id in preferred_order:
        if not is_tts_model_installed(project_root, model_id):
            continue
        spec = _TTS_INDEX[model_id]
        for voice in spec.voices:
            if target_tag in voice.language.upper():
                return model_id, voice.id
    return None


def recommended_models_for_language(choice: str) -> tuple[list[str], list[str]]:
    """Return recommended (asr_ids, tts_ids) for 'fa', 'en', or 'both'."""
    norm = (choice or "fa").strip().lower()
    if norm == "en":
        return ["niagara-84m-batch.en"], ["kokoro-82m"]
    if norm == "both":
        return ["shenava-rizeh-v1.6", "niagara-84m-batch.en"], ["ava-82m", "kokoro-82m"]
    return ["shenava-rizeh-v1.6"], ["ava-82m"]


def _verify_files(base_dir: Path, files: tuple[str, ...], label: str) -> None:
    for rel in files:
        path = base_dir / rel
        if not path.exists() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Expected non-empty {label} artifact missing: {path}")


def _prewarm_persian_g2p_tiny(notify: Callable[[str], None]) -> None:
    from huggingface_hub import snapshot_download

    for rev in (None, PERSIAN_G2P_TINY_REV):
        label = rev[:8] if rev else "main"
        notify(f"Caching {PERSIAN_G2P_TINY_REPO}@{label}...")
        snapshot_download(repo_id=PERSIAN_G2P_TINY_REPO, revision=rev)


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def download_asr_model(
    project_root: Path,
    model_id: str,
    *,
    include_both_devices: bool = False,
    progress_cb: Callable[[str], None] | None = None,
) -> Path:
    """Download a selected ASR model into <project_root>/models/asr/<id>/."""
    if model_id not in _ASR_INDEX:
        raise KeyError(f"Unknown ASR model: {model_id!r}")

    root = setup_local_env(Path(project_root))
    notify = progress_cb or (lambda msg: logger.info(msg))
    from huggingface_hub import snapshot_download

    spec = _ASR_INDEX[model_id]
    if model_id == "shenava-rizeh-v1.6":
        target_dir = root / "models" / "asr" / "shenava-rizeh-v1.6"
        target_dir.mkdir(parents=True, exist_ok=True)
        notify(f"Downloading {spec.repo_id}...")
        snapshot_download(
            repo_id=spec.repo_id,
            local_dir=str(target_dir),
            allow_patterns=list(SHENAVA_FILES),
        )
        _verify_files(target_dir, SHENAVA_FILES, "Shenava ASR")
        return target_dir

    # niagara-84m-batch.en
    target_dir = root / "models" / "asr" / "niagara-84m-batch.en"
    target_dir.mkdir(parents=True, exist_ok=True)
    if include_both_devices:
        pt2_files = ("niagara-84m-batch.en-cpu.pt2", "niagara-84m-batch.en-cuda.pt2")
    else:
        pt2_files = (
            ("niagara-84m-batch.en-cuda.pt2",)
            if _cuda_available()
            else ("niagara-84m-batch.en-cpu.pt2",)
        )
    patterns = [*NIAGARA_COMMON_FILES, *pt2_files]
    notify(f"Downloading {spec.repo_id} ({', '.join(pt2_files)})...")
    snapshot_download(
        repo_id=spec.repo_id,
        local_dir=str(target_dir),
        allow_patterns=patterns,
    )
    _verify_files(target_dir, tuple(patterns), "Niagara ASR")
    return target_dir


def download_tts_model(
    project_root: Path,
    model_id: str,
    *,
    generate_samples: bool = True,
    progress_cb: Callable[[str], None] | None = None,
) -> Path:
    """Download a selected TTS model into local project directories and optionally build WAV samples."""
    if model_id not in _TTS_INDEX:
        raise KeyError(f"Unknown TTS model: {model_id!r}")

    root = setup_local_env(Path(project_root))
    notify = progress_cb or (lambda msg: logger.info(msg))
    from huggingface_hub import snapshot_download

    spec = _TTS_INDEX[model_id]
    result_dir: Path

    if model_id == "ava-82m":
        from ava_tts import Ava

        cache_dir = Path(os.environ["AVA_CACHE_DIR"])
        cache_dir.mkdir(parents=True, exist_ok=True)
        notify(f"Downloading & warming {spec.repo_id}...")
        ava = Ava.from_pretrained(spec.repo_id, cache_dir=cache_dir)
        ava.generate("سلام")
        result_dir = cache_dir

    elif model_id == "tiny-ava":
        target_dir = root / "models" / "tts" / "tiny-ava"
        target_dir.mkdir(parents=True, exist_ok=True)
        notify(f"Downloading {spec.repo_id}...")
        snapshot_download(
            repo_id=spec.repo_id,
            local_dir=str(target_dir),
            allow_patterns=list(TINY_AVA_FILES),
        )
        _verify_files(target_dir, TINY_AVA_FILES, "tiny-ava")
        _prewarm_persian_g2p_tiny(notify)
        result_dir = target_dir

    elif model_id == "tiny-voca-persian":
        target_dir = root / "models" / "tts" / "tiny-voca-persian"
        target_dir.mkdir(parents=True, exist_ok=True)
        notify(f"Downloading {spec.repo_id}...")
        snapshot_download(
            repo_id=spec.repo_id,
            local_dir=str(target_dir),
            allow_patterns=list(TINY_VOCA_PATTERNS),
        )
        _verify_files(
            target_dir,
            ("tiny-voca-persian.pt", "config.json", "code/tiny_voca/infer.py"),
            "tiny-voca-persian",
        )
        _prewarm_persian_g2p_tiny(notify)
        result_dir = target_dir

    elif model_id == "gooya-v2":
        target_dir = root / "models" / "tts" / "gooya-v2"
        target_dir.mkdir(parents=True, exist_ok=True)
        notify(f"Downloading {spec.repo_id}...")
        snapshot_download(
            repo_id=spec.repo_id,
            local_dir=str(target_dir),
            allow_patterns=list(GOOYA_PATTERNS),
        )
        _verify_files(
            target_dir,
            (
                "acoustic.safetensors",
                "vocoder.safetensors",
                "gooya_config.json",
                "gooya_tts/runtime.py",
                "frontend/model.safetensors",
            ),
            "gooya-v2",
        )
        result_dir = target_dir

    else:  # kokoro-82m
        target_dir = root / "models" / "tts" / "kokoro-82m"
        target_dir.mkdir(parents=True, exist_ok=True)
        notify(f"Downloading {spec.repo_id}...")
        snapshot_download(
            repo_id=spec.repo_id,
            local_dir=str(target_dir),
            allow_patterns=list(KOKORO_PATTERNS),
        )
        _verify_files(target_dir, KOKORO_PATTERNS, "Kokoro-82M")
        result_dir = target_dir

    if generate_samples:
        notify(f"Generating voice preview samples for {spec.name}...")
        try:
            reg = get_tts_registry()
            if reg.project_root != root:
                reg = TTSRegistry(project_root=root)
        except Exception:
            reg = TTSRegistry(project_root=root)
        for voice in spec.voices:
            reg.get_or_create_sample_wav(spec.id, voice.id)

    return result_dir


class ModelManager:
    """Tracks installed models and orchestrates serialized background downloads."""

    def __init__(self, project_root: Path):
        self._project_root = Path(project_root).resolve()
        self._lock = threading.Lock()
        self._states: dict[str, dict[str, Any]] = {}
        self._queue: list[tuple[str, str, bool]] = []
        self._worker: threading.Thread | None = None

    @property
    def project_root(self) -> Path:
        return self._project_root

    @staticmethod
    def _key(kind: str, model_id: str) -> str:
        return f"{kind}:{model_id}"

    def _set_state(
        self,
        kind: str,
        model_id: str,
        state: str,
        message: str = "",
        error: str = "",
    ) -> None:
        key = self._key(kind, model_id)
        with self._lock:
            self._states[key] = {
                "state": state,
                "message": message,
                "error": error,
                "updated_at": round(time.time(), 3),
            }

    def get_item_status(self, kind: str, model_id: str) -> dict[str, Any]:
        key = self._key(kind, model_id)
        with self._lock:
            entry = self._states.get(key)
            if entry:
                return dict(entry)
        return {"state": "idle", "message": "", "error": "", "updated_at": 0.0}

    def start_downloads(
        self,
        asr_ids: list[str] | tuple[str, ...] = (),
        tts_ids: list[str] | tuple[str, ...] = (),
        *,
        generate_samples: bool = True,
    ) -> dict[str, Any]:
        """Validate model IDs, queue missing/requested downloads, and start background worker."""
        validated: list[tuple[str, str, bool]] = []
        for aid in asr_ids:
            clean = str(aid).strip()
            if not clean:
                continue
            if clean not in _ASR_INDEX:
                raise KeyError(f"Unknown ASR model: {clean!r}")
            validated.append(("asr", clean, False))

        for tid in tts_ids:
            clean = str(tid).strip()
            if not clean:
                continue
            if clean not in _TTS_INDEX:
                raise KeyError(f"Unknown TTS model: {clean!r}")
            validated.append(("tts", clean, bool(generate_samples)))

        with self._lock:
            queued_keys = {(k, mid) for k, mid, _ in self._queue}
            for kind, model_id, gen_samples in validated:
                key = self._key(kind, model_id)
                cur_state = (self._states.get(key) or {}).get("state")
                if cur_state in ("queued", "downloading") or (kind, model_id) in queued_keys:
                    continue
                self._states[key] = {
                    "state": "queued",
                    "message": "Queued for download",
                    "error": "",
                    "updated_at": round(time.time(), 3),
                }
                self._queue.append((kind, model_id, gen_samples))
                queued_keys.add((kind, model_id))

            if self._queue and (self._worker is None or not self._worker.is_alive()):
                self._worker = threading.Thread(
                    target=self._worker_loop,
                    name="model-download-worker",
                    daemon=True,
                )
                self._worker.start()

        return self.get_status()

    def _worker_loop(self) -> None:
        while True:
            with self._lock:
                if not self._queue:
                    self._worker = None
                    return
                kind, model_id, gen_samples = self._queue.pop(0)

            def _notify(msg: str, k: str = kind, m: str = model_id) -> None:
                self._set_state(k, m, "downloading", msg)

            self._set_state(kind, model_id, "downloading", "Starting download...")
            try:
                if kind == "asr":
                    download_asr_model(self._project_root, model_id, progress_cb=_notify)
                else:
                    download_tts_model(
                        self._project_root,
                        model_id,
                        generate_samples=gen_samples,
                        progress_cb=_notify,
                    )
                self._set_state(kind, model_id, "ready", "Downloaded and verified")
            except Exception as exc:
                logger.exception(f"Download failed for {kind}:{model_id}: {exc}")
                self._set_state(kind, model_id, "error", "Download failed", error=str(exc))

    def get_status(self) -> dict[str, Any]:
        """Return full ASR + TTS catalog with install status, model cards, and active jobs."""
        asr_items = []
        any_downloading = False

        for spec in ASR_CATALOG:
            installed = is_asr_model_installed(self._project_root, spec.id)
            dl = self.get_item_status("asr", spec.id)
            if dl["state"] in ("queued", "downloading"):
                any_downloading = True
            asr_items.append(
                {
                    "id": spec.id,
                    "name": spec.name,
                    "language": spec.language,
                    "description": spec.description,
                    "params_label": spec.params_label,
                    "size_label": spec.size_label,
                    "repo_id": spec.repo_id,
                    "model_card_url": spec.model_card_url,
                    "installed": installed,
                    "download": dl,
                }
            )

        tts_items = []
        for spec in TTS_CATALOG:
            installed = is_tts_model_installed(self._project_root, spec.id)
            dl = self.get_item_status("tts", spec.id)
            if dl["state"] in ("queued", "downloading"):
                any_downloading = True
            tts_items.append(
                {
                    "id": spec.id,
                    "name": spec.name,
                    "short_name": spec.short_name,
                    "languages": list(spec.languages),
                    "description": spec.description,
                    "params_label": spec.params_label,
                    "size_label": spec.size_label,
                    "repo_id": spec.repo_id,
                    "model_card_url": spec.model_card_url,
                    "voice_count": len(spec.voices),
                    "installed": installed,
                    "download": dl,
                }
            )

        return {
            "asr": asr_items,
            "tts": tts_items,
            "any_downloading": any_downloading,
            "has_installed_models": has_any_installed_models(self._project_root),
        }


_SHARED_MANAGER: ModelManager | None = None
_MANAGER_LOCK = threading.Lock()


def get_model_manager(project_root: Path | None = None) -> ModelManager:
    """Return a ModelManager for the target project root (cached per default root)."""
    global _SHARED_MANAGER
    if project_root is not None:
        resolved = Path(project_root).resolve()
        with _MANAGER_LOCK:
            if _SHARED_MANAGER is None or _SHARED_MANAGER.project_root != resolved:
                return ModelManager(resolved)
            return _SHARED_MANAGER

    from persian_voice.config import PipelineConfig

    cfg = PipelineConfig.from_env(reload_dotenv=False)
    with _MANAGER_LOCK:
        if _SHARED_MANAGER is None:
            _SHARED_MANAGER = ModelManager(cfg.project_root)
        return _SHARED_MANAGER
