#!/usr/bin/env python3
"""Download selected (or all) local ASR and TTS models inside project directories."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from persian_voice.env_setup import setup_local_env  # noqa: E402

# Must run before importing huggingface_hub, torch, or ava_tts.
setup_local_env(PROJECT_ROOT)

from persian_voice.services.model_manager import (  # noqa: E402
    ASR_CATALOG,
    download_asr_model,
    download_tts_model,
    is_asr_model_installed,
    is_tts_model_installed,
    recommended_models_for_language,
)
from persian_voice.services.tts_engines import TTS_CATALOG  # noqa: E402


def _print_catalog(root: Path) -> None:
    print("\nAvailable ASR Models:")
    for spec in ASR_CATALOG:
        status = "installed" if is_asr_model_installed(root, spec.id) else "not installed"
        print(
            f"  - {spec.id:<22} [{spec.language.upper()}] {spec.size_label:<10} ({status}) "
            f"| Model Card: {spec.model_card_url}"
        )

    print("\nAvailable TTS Models:")
    for spec in TTS_CATALOG:
        status = "installed" if is_tts_model_installed(root, spec.id) else "not installed"
        langs = "+".join(l.upper() for l in spec.languages)
        print(
            f"  - {spec.id:<22} [{langs:<5}] {spec.size_label:<14} ({status}) "
            f"| Model Card: {spec.model_card_url}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Selective downloader for Live Voice AI ASR & TTS models",
    )
    parser.add_argument(
        "--language",
        choices=("fa", "en", "both"),
        default=None,
        help="Download recommended ASR + TTS models for 'fa', 'en', or 'both'",
    )
    parser.add_argument(
        "--asr",
        nargs="*",
        default=None,
        help=f"ASR model IDs to download ({', '.join(s.id for s in ASR_CATALOG)})",
    )
    parser.add_argument(
        "--tts",
        nargs="*",
        default=None,
        help=f"TTS model IDs to download ({', '.join(s.id for s in TTS_CATALOG)})",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Download all ASR and TTS models",
    )
    parser.add_argument(
        "--no-samples",
        action="store_true",
        help="Skip pre-generating WAV voice preview samples",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all ASR/TTS models, install states, sizes, and HuggingFace Model Card URLs",
    )
    args = parser.parse_args()
    root = setup_local_env(PROJECT_ROOT)

    if args.list:
        _print_catalog(root)
        return

    asr_ids: list[str] = []
    tts_ids: list[str] = []

    if args.all:
        asr_ids = [s.id for s in ASR_CATALOG]
        tts_ids = [s.id for s in TTS_CATALOG]
    else:
        if args.language:
            rec_asr, rec_tts = recommended_models_for_language(args.language)
            asr_ids.extend(rec_asr)
            tts_ids.extend(rec_tts)
        if args.asr:
            for item in args.asr:
                if item not in asr_ids:
                    asr_ids.append(item)
        if args.tts:
            for item in args.tts:
                if item not in tts_ids:
                    tts_ids.append(item)

    if not asr_ids and not tts_ids:
        if sys.stdin.isatty():
            from scripts.setup import main as setup_main

            setup_main()
            return
        _print_catalog(root)
        print("\nSpecify --language fa|en|both, --asr <id>..., --tts <id>..., or --all.")
        return

    for mid in asr_ids:
        download_asr_model(root, mid, progress_cb=lambda msg: print(f"  {msg}"))
        print(f"[OK] ASR ready: {mid}")

    for mid in tts_ids:
        download_tts_model(
            root,
            mid,
            generate_samples=not args.no_samples,
            progress_cb=lambda msg: print(f"  {msg}"),
        )
        print(f"[OK] TTS ready: {mid}")

    print("Selected models downloaded and verified inside project directories.")


if __name__ == "__main__":
    main()
