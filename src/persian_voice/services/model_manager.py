"""Central ASR/TTS model catalog, installation detection, HuggingFace cards, and on-demand downloads."""

from __future__ import annotations

import fnmatch
import inspect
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


def _cuda_available() -> bool:
    if os.environ.get("ASR_DEVICE", "auto").strip().lower() == "cpu":
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _make_emitter(
    progress_cb: Callable[..., None] | None,
) -> Callable[[str, int | None], None]:
    if progress_cb is None:
        return lambda msg, pct=None: logger.info(
            f"[{pct}%] {msg}" if pct is not None else msg
        )
    try:
        sig = inspect.signature(progress_cb)
        params = [
            p
            for p in sig.parameters.values()
            if p.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(
            p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
        )
        accepts_two = has_varargs or len(params) >= 2
    except Exception:
        accepts_two = False

    if accepts_two:
        return lambda msg, pct=None: progress_cb(msg, pct)  # type: ignore[misc]
    return lambda msg, pct=None: progress_cb(msg)


def _match_patterns(filename: str, patterns: list[str] | tuple[str, ...] | None) -> bool:
    if not patterns:
        return True
    for pat in patterns:
        if fnmatch.fnmatch(filename, pat):
            return True
        if pat.endswith("/**") and filename.startswith(pat[:-2]):
            return True
    return False


def _sum_incomplete_bytes(scan_dirs: tuple[Path, ...]) -> int:
    total = 0
    for base in scan_dirs:
        if not base.exists():
            continue
        try:
            for path in base.rglob("*.incomplete"):
                try:
                    total += path.stat().st_size
                except OSError:
                    pass
        except OSError:
            pass
    return total


def _download_repo_with_progress(
    repo_id: str,
    *,
    root: Path,
    local_dir: Path | None = None,
    allow_patterns: list[str] | tuple[str, ...] | None = None,
    revision: str | None = None,
    base_pct: int = 0,
    end_pct: int = 100,
    emit: Callable[[str, int | None], None],
) -> None:
    """Download matching HuggingFace repo files while reporting byte-level percentage progress."""
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    matched = []
    try:
        info = HfApi().model_info(
            repo_id=repo_id,
            revision=revision,
            files_metadata=True,
        )
        matched = [
            sib
            for sib in (info.siblings or [])
            if getattr(sib, "rfilename", None)
            and _match_patterns(sib.rfilename, allow_patterns)
        ]
    except Exception as exc:
        logger.debug(f"Could not inspect file sizes for {repo_id}: {exc}")

    total_bytes = sum(int(getattr(s, "size", 0) or 0) for s in matched)
    if not matched or total_bytes <= 0:
        emit(f"Downloading {repo_id}...", base_pct + max(1, (end_pct - base_pct) // 5))
        snapshot_download(
            repo_id=repo_id,
            revision=revision,
            local_dir=str(local_dir) if local_dir is not None else None,
            allow_patterns=list(allow_patterns) if allow_patterns else None,
        )
        emit(f"Finished downloading {repo_id}", end_pct)
        return

    scan_dirs: tuple[Path, ...] = tuple(
        d
        for d in (
            (local_dir / ".cache") if local_dir is not None else None,
            root / ".cache" / "huggingface" / "hub",
        )
        if d is not None
    )
    completed_bytes = 0
    total_mb = total_bytes / (1024 * 1024)

    for sib in matched:
        fname = sib.rfilename
        fsize = int(getattr(sib, "size", 0) or 0)
        short_name = Path(fname).name
        stop_evt = threading.Event()
        last_reported = [-1]

        def _watch(
            cur_base: int = completed_bytes,
            cur_name: str = short_name,
            evt: threading.Event = stop_evt,
            last: list[int] = last_reported,
        ) -> None:
            while not evt.wait(0.35):
                active = _sum_incomplete_bytes(scan_dirs)
                done = min(total_bytes, cur_base + active)
                frac = done / total_bytes
                pct = min(end_pct - 1, max(base_pct, int(base_pct + frac * (end_pct - base_pct))))
                if pct != last[0]:
                    last[0] = pct
                    done_mb = done / (1024 * 1024)
                    emit(f"Downloading {cur_name} ({done_mb:.0f} / {total_mb:.0f} MB)", pct)

        watcher = threading.Thread(target=_watch, daemon=True)
        watcher.start()
        try:
            hf_hub_download(
                repo_id=repo_id,
                filename=fname,
                revision=revision,
                local_dir=str(local_dir) if local_dir is not None else None,
            )
        finally:
            stop_evt.set()
            watcher.join(timeout=1.0)

        completed_bytes = min(total_bytes, completed_bytes + fsize)
        pct = min(end_pct, int(base_pct + (completed_bytes / total_bytes) * (end_pct - base_pct)))
        done_mb = completed_bytes / (1024 * 1024)
        emit(f"Downloading {short_name} ({done_mb:.0f} / {total_mb:.0f} MB)", pct)


def _prewarm_persian_g2p_tiny(
    root: Path,
    emit: Callable[[str, int | None], None],
    *,
    base_pct: int = 60,
    end_pct: int = 85,
) -> None:
    span = max(2, (end_pct - base_pct) // 2)
    for idx, rev in enumerate((None, PERSIAN_G2P_TINY_REV)):
        label = rev[:8] if rev else "main"
        s_pct = base_pct + idx * span
        e_pct = end_pct if idx == 1 else base_pct + span
        emit(f"Caching {PERSIAN_G2P_TINY_REPO}@{label}...", s_pct)
        _download_repo_with_progress(
            PERSIAN_G2P_TINY_REPO,
            root=root,
            revision=rev,
            base_pct=s_pct,
            end_pct=e_pct,
            emit=emit,
        )


def download_asr_model(
    project_root: Path,
    model_id: str,
    *,
    include_both_devices: bool = False,
    progress_cb: Callable[..., None] | None = None,
) -> Path:
    """Download a selected ASR model into <project_root>/models/asr/<id>/."""
    if model_id not in _ASR_INDEX:
        raise KeyError(f"Unknown ASR model: {model_id!r}")

    root = setup_local_env(Path(project_root))
    emit = _make_emitter(progress_cb)
    spec = _ASR_INDEX[model_id]

    if model_id == "shenava-rizeh-v1.6":
        target_dir = root / "models" / "asr" / "shenava-rizeh-v1.6"
        target_dir.mkdir(parents=True, exist_ok=True)
        emit(f"Downloading {spec.repo_id}...", 5)
        _download_repo_with_progress(
            spec.repo_id,
            root=root,
            local_dir=target_dir,
            allow_patterns=SHENAVA_FILES,
            base_pct=5,
            end_pct=96,
            emit=emit,
        )
        _verify_files(target_dir, SHENAVA_FILES, "Shenava ASR")
        emit(f"{spec.name} ready", 100)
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
    emit(f"Downloading {spec.repo_id} ({', '.join(pt2_files)})...", 5)
    _download_repo_with_progress(
        spec.repo_id,
        root=root,
        local_dir=target_dir,
        allow_patterns=patterns,
        base_pct=5,
        end_pct=96,
        emit=emit,
    )
    _verify_files(target_dir, tuple(patterns), "Niagara ASR")
    emit(f"{spec.name} ready", 100)
    return target_dir


def download_tts_model(
    project_root: Path,
    model_id: str,
    *,
    generate_samples: bool = True,
    progress_cb: Callable[..., None] | None = None,
) -> Path:
    """Download a selected TTS model into local project directories and optionally build WAV samples."""
    if model_id not in _TTS_INDEX:
        raise KeyError(f"Unknown TTS model: {model_id!r}")

    root = setup_local_env(Path(project_root))
    emit = _make_emitter(progress_cb)
    spec = _TTS_INDEX[model_id]
    result_dir: Path

    if model_id == "ava-82m":
        from ava_tts import Ava

        cache_dir = Path(os.environ["AVA_CACHE_DIR"])
        cache_dir.mkdir(parents=True, exist_ok=True)
        emit(f"Downloading {spec.repo_id}...", 5)
        _download_repo_with_progress(
            spec.repo_id,
            root=root,
            base_pct=5,
            end_pct=78,
            emit=emit,
        )
        emit(f"Warming up {spec.name} + Homo-GE2PE...", 82)
        ava = Ava.from_pretrained(spec.repo_id, cache_dir=cache_dir)
        ava.generate("سلام")
        result_dir = cache_dir

    elif model_id == "tiny-ava":
        target_dir = root / "models" / "tts" / "tiny-ava"
        target_dir.mkdir(parents=True, exist_ok=True)
        emit(f"Downloading {spec.repo_id}...", 5)
        _download_repo_with_progress(
            spec.repo_id,
            root=root,
            local_dir=target_dir,
            allow_patterns=TINY_AVA_FILES,
            base_pct=5,
            end_pct=58,
            emit=emit,
        )
        _verify_files(target_dir, TINY_AVA_FILES, "tiny-ava")
        _prewarm_persian_g2p_tiny(root, emit, base_pct=60, end_pct=86)
        result_dir = target_dir

    elif model_id == "tiny-voca-persian":
        target_dir = root / "models" / "tts" / "tiny-voca-persian"
        target_dir.mkdir(parents=True, exist_ok=True)
        emit(f"Downloading {spec.repo_id}...", 5)
        _download_repo_with_progress(
            spec.repo_id,
            root=root,
            local_dir=target_dir,
            allow_patterns=TINY_VOCA_PATTERNS,
            base_pct=5,
            end_pct=58,
            emit=emit,
        )
        _verify_files(
            target_dir,
            ("tiny-voca-persian.pt", "config.json", "code/tiny_voca/infer.py"),
            "tiny-voca-persian",
        )
        _prewarm_persian_g2p_tiny(root, emit, base_pct=60, end_pct=86)
        result_dir = target_dir

    elif model_id == "gooya-v2":
        target_dir = root / "models" / "tts" / "gooya-v2"
        target_dir.mkdir(parents=True, exist_ok=True)
        emit(f"Downloading {spec.repo_id}...", 5)
        _download_repo_with_progress(
            spec.repo_id,
            root=root,
            local_dir=target_dir,
            allow_patterns=GOOYA_PATTERNS,
            base_pct=5,
            end_pct=86,
            emit=emit,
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
        emit(f"Downloading {spec.repo_id}...", 5)
        _download_repo_with_progress(
            spec.repo_id,
            root=root,
            local_dir=target_dir,
            allow_patterns=KOKORO_PATTERNS,
            base_pct=5,
            end_pct=86,
            emit=emit,
        )
        _verify_files(target_dir, KOKORO_PATTERNS, "Kokoro-82M")
        result_dir = target_dir

    if generate_samples:
        emit(f"Generating voice preview samples for {spec.name}...", 90)
        try:
            reg = get_tts_registry()
            if reg.project_root != root:
                reg = TTSRegistry(project_root=root)
        except Exception:
            reg = TTSRegistry(project_root=root)
        total_v = max(1, len(spec.voices))
        for idx, voice in enumerate(spec.voices, start=1):
            reg.get_or_create_sample_wav(spec.id, voice.id)
            emit(
                f"Prepared sample {idx}/{total_v} ({voice.name})",
                min(99, 90 + int((idx / total_v) * 9)),
            )

    emit(f"{spec.name} ready", 100)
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
        percent: int | None = None,
    ) -> None:
        key = self._key(kind, model_id)
        with self._lock:
            prev_pct = int((self._states.get(key) or {}).get("percent", 0))
            if percent is None:
                eff_pct = 100 if state == "ready" else (0 if state == "queued" else prev_pct)
            else:
                eff_pct = max(0, min(100, int(percent)))
            self._states[key] = {
                "state": state,
                "message": message,
                "error": error,
                "percent": eff_pct,
                "updated_at": round(time.time(), 3),
            }

    def get_item_status(self, kind: str, model_id: str) -> dict[str, Any]:
        key = self._key(kind, model_id)
        with self._lock:
            entry = self._states.get(key)
            if entry:
                return dict(entry)
        return {"state": "idle", "message": "", "error": "", "percent": 0, "updated_at": 0.0}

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
                    "percent": 0,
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

            def _notify(msg: str, percent: int | None = None, k: str = kind, m: str = model_id) -> None:
                self._set_state(k, m, "downloading", msg, percent=percent)

            self._set_state(kind, model_id, "downloading", "Starting download...", percent=1)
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
                self._set_state(kind, model_id, "ready", "Downloaded and verified", percent=100)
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
