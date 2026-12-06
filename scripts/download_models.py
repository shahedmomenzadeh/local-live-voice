#!/usr/bin/env python3
"""Download local ASR weights and pre-warm Ava-82M TTS inside project directories."""

from __future__ import annotations

import os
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
TTS_REPO_ID = "xmanii/Ava-82M"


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

    for filename in ASR_FILES:
        file_path = target_dir / filename
        if not file_path.exists() or file_path.stat().st_size == 0:
            raise FileNotFoundError(f"Expected non-empty ASR artifact missing: {file_path}")
        size_mb = file_path.stat().st_size / (1024 * 1024)
        print(f"  [OK] {filename} ({size_mb:.2f} MiB)")

    return target_dir


def prewarm_ava_tts() -> None:
    """Download and pre-warm xmanii/Ava-82M and Homo-GE2PE inside ./.cache/huggingface."""
    cache_dir = Path(os.environ["AVA_CACHE_DIR"])
    print(f"Pre-warming {TTS_REPO_ID} with cache_dir={cache_dir} ...")
    ava = Ava.from_pretrained(TTS_REPO_ID, cache_dir=cache_dir)

    # Trigger lazy Homo-GE2PE download/load via a short Persian synthesis.
    gen = ava.generate("سلام")
    print(
        f"  [OK] Ava-82M ready (device={gen.device}, sample_rate={gen.sample_rate}, "
        f"samples={len(gen.audio)})"
    )


def main() -> None:
    root = setup_local_env(PROJECT_ROOT)
    download_asr_model(root)
    prewarm_ava_tts()
    print("All models downloaded and verified inside project directories.")


if __name__ == "__main__":
    main()
