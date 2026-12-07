#!/usr/bin/env python3
"""Download local ASR and all 4 Persian TTS models inside project directories."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from persian_voice.env_setup import setup_local_env  # noqa: E402

# Must run before importing huggingface_hub or ava_tts.
setup_local_env(PROJECT_ROOT)

from ava_tts import Ava  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402

ASR_REPO_ID = "Reza2kn/Shenava-Rizeh-v1.6-sherpa-onnx"
ASR_FILES = (
    "encoder.int8.onnx",
    "decoder.int8.onnx",
    "joiner.int8.onnx",
    "tokens.txt",
)

TTS_AVA_REPO_ID = "xmanii/Ava-82M"
TINY_AVA_REPO_ID = "mehdi-hf/tiny-ava"
TINY_AVA_FILES = (
    "onnx/tiny-ava-v2.onnx",
    "onnx/tiny-ava-v2.json",
    "config_v2.json",
)
TINY_VOCA_REPO_ID = "oddadmix/tiny-voca-persian"
TINY_VOCA_PATTERNS = (
    "tiny-voca-persian.pt",
    "config.json",
    "code/**",
)
GOOYA_REPO_ID = "Reza2kn/Gooya-RizehPizeh-v2-exp"
GOOYA_PATTERNS = (
    "gooya_tts/**",
    "frontend/**",
    "acoustic.safetensors",
    "vocoder.safetensors",
    "gooya_config.json",
)
PERSIAN_G2P_TINY_REPO = "mehdi-hf/persian-g2p-tiny"
PERSIAN_G2P_TINY_REV = "3f6994c82e52628fe948102a7009d281fc9aa99d"

NIAGARA_REPO_ID = "abr-ai/niagara-84m-batch.en"
NIAGARA_PATTERNS = (
    "config.json",
    "config.py",
    "feature_extraction.py",
    "model.py",
    "preprocessor_config.json",
    "sentencepiece_1024.model",
    "tokenization.py",
    "tokenizer_config.json",
    "niagara-84m-batch.en-cpu.pt2",
    "niagara-84m-batch.en-cuda.pt2",
)

KOKORO_REPO_ID = "hexgrad/Kokoro-82M"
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


def _verify_files(base_dir: Path, files: tuple[str, ...], label: str) -> None:
    for rel in files:
        path = base_dir / rel
        if not path.exists() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Expected non-empty {label} artifact missing: {path}")
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"  [OK] {rel} ({size_mb:.2f} MiB)")


def download_asr_model(root: Path) -> Path:
    """Download Shenava-Rizeh v1.6 int8 transducer weights into ./models/asr/."""
    target_dir = root / "models" / "asr" / "shenava-rizeh-v1.6"
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {ASR_REPO_ID} -> {target_dir} ...")
    snapshot_download(
        repo_id=ASR_REPO_ID,
        local_dir=str(target_dir),
        allow_patterns=list(ASR_FILES),
    )
    _verify_files(target_dir, ASR_FILES, "ASR")
    return target_dir


def prewarm_ava_tts() -> None:
    """Download and pre-warm xmanii/Ava-82M and Homo-GE2PE inside ./.cache/huggingface."""
    cache_dir = Path(os.environ["AVA_CACHE_DIR"])
    print(f"Pre-warming {TTS_AVA_REPO_ID} with cache_dir={cache_dir} ...")
    ava = Ava.from_pretrained(TTS_AVA_REPO_ID, cache_dir=cache_dir)
    gen = ava.generate("سلام")
    print(
        f"  [OK] Ava-82M ready (device={gen.device}, sample_rate={gen.sample_rate}, "
        f"samples={len(gen.audio)})"
    )


def download_tiny_ava(root: Path) -> Path:
    """Download mehdi-hf/tiny-ava v2 ONNX model into ./models/tts/tiny-ava/."""
    target_dir = root / "models" / "tts" / "tiny-ava"
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {TINY_AVA_REPO_ID} -> {target_dir} ...")
    snapshot_download(
        repo_id=TINY_AVA_REPO_ID,
        local_dir=str(target_dir),
        allow_patterns=list(TINY_AVA_FILES),
    )
    _verify_files(target_dir, TINY_AVA_FILES, "tiny-ava")
    return target_dir


def download_tiny_voca_persian(root: Path) -> Path:
    """Download oddadmix/tiny-voca-persian into ./models/tts/tiny-voca-persian/."""
    target_dir = root / "models" / "tts" / "tiny-voca-persian"
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {TINY_VOCA_REPO_ID} -> {target_dir} ...")
    snapshot_download(
        repo_id=TINY_VOCA_REPO_ID,
        local_dir=str(target_dir),
        allow_patterns=list(TINY_VOCA_PATTERNS),
    )
    _verify_files(
        target_dir,
        ("tiny-voca-persian.pt", "config.json", "code/tiny_voca/infer.py"),
        "tiny-voca-persian",
    )
    return target_dir


def download_gooya_v2(root: Path) -> Path:
    """Download Reza2kn/Gooya-RizehPizeh-v2-exp into ./models/tts/gooya-v2/."""
    target_dir = root / "models" / "tts" / "gooya-v2"
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {GOOYA_REPO_ID} -> {target_dir} ...")
    snapshot_download(
        repo_id=GOOYA_REPO_ID,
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
    return target_dir


def prewarm_persian_g2p_tiny() -> None:
    """Cache both main and pinned revisions of mehdi-hf/persian-g2p-tiny locally."""
    for rev in (None, PERSIAN_G2P_TINY_REV):
        label = rev or "main"
        print(f"Caching {PERSIAN_G2P_TINY_REPO}@{label} ...")
        snapshot_download(repo_id=PERSIAN_G2P_TINY_REPO, revision=rev)
        print(f"  [OK] {PERSIAN_G2P_TINY_REPO}@{label}")


def setup_niagara_runtime(root: Path) -> Path:
    """Ensure isolated ./.cache/niagara-venv has PyTorch>=2.14 (CPU) + transformers for Niagara ASR."""
    venv_dir = root / ".cache" / "niagara-venv"
    py_bin = venv_dir / "bin" / "python"
    if not py_bin.exists():
        print(f"Creating isolated Niagara venv at {venv_dir} ...")
        subprocess.run(["uv", "venv", "--python", "3.12", str(venv_dir)], check=True)
    print(f"Installing Niagara runtime dependencies into {venv_dir} ...")
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(py_bin),
            "--index-url",
            "https://download.pytorch.org/whl/cpu",
            "torch>=2.14.0,<2.16",
        ],
        check=True,
    )
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(py_bin),
            "transformers",
            "sentencepiece",
            "numpy",
        ],
        check=True,
    )
    return py_bin


def download_niagara_asr(root: Path) -> Path:
    """Download abr-ai/niagara-84m-batch.en into ./models/asr/niagara-84m-batch.en/."""
    target_dir = root / "models" / "asr" / "niagara-84m-batch.en"
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {NIAGARA_REPO_ID} -> {target_dir} ...")
    snapshot_download(
        repo_id=NIAGARA_REPO_ID,
        local_dir=str(target_dir),
        allow_patterns=list(NIAGARA_PATTERNS),
    )
    _verify_files(target_dir, NIAGARA_PATTERNS, "Niagara ASR")
    return target_dir


def download_kokoro_en_tts(root: Path) -> Path:
    """Download hexgrad/Kokoro-82M weights and curated voices into ./models/tts/kokoro-82m/."""
    target_dir = root / "models" / "tts" / "kokoro-82m"
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {KOKORO_REPO_ID} -> {target_dir} ...")
    snapshot_download(
        repo_id=KOKORO_REPO_ID,
        local_dir=str(target_dir),
        allow_patterns=list(KOKORO_PATTERNS),
    )
    _verify_files(target_dir, KOKORO_PATTERNS, "Kokoro-82M")
    return target_dir


def prewarm_voice_samples() -> None:
    """Pre-generate cached 24 kHz WAV previews for all TTS models and voices."""
    from persian_voice.config import PipelineConfig
    from persian_voice.services.tts_engines import TTS_CATALOG, get_tts_registry

    config = PipelineConfig.from_env(PROJECT_ROOT)
    registry = get_tts_registry(config)
    for spec in TTS_CATALOG:
        for voice in spec.voices:
            wav_path = registry.get_or_create_sample_wav(spec.id, voice.id)
            size_kb = wav_path.stat().st_size / 1024.0
            print(f"  [SAMPLE OK] {spec.id}/{voice.id} -> {wav_path.name} ({size_kb:.1f} KiB)")


def main() -> None:
    root = setup_local_env(PROJECT_ROOT)
    download_asr_model(root)
    download_niagara_asr(root)
    setup_niagara_runtime(root)
    prewarm_ava_tts()
    download_tiny_ava(root)
    download_tiny_voca_persian(root)
    download_gooya_v2(root)
    download_kokoro_en_tts(root)
    prewarm_persian_g2p_tiny()
    prewarm_voice_samples()
    print("All ASR and TTS models downloaded and verified inside project directories.")


if __name__ == "__main__":
    main()
