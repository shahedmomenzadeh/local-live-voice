#!/usr/bin/env python3
"""Interactive setup wizard for language, ASR/TTS models, LLM backend, and Siftdog MCP."""

from __future__ import annotations

import argparse
import getpass
import os
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from persian_voice.env_setup import setup_local_env  # noqa: E402

setup_local_env(PROJECT_ROOT)

from persian_voice.services.model_manager import (  # noqa: E402
    ASR_CATALOG,
    download_asr_model,
    download_tts_model,
    is_asr_model_installed,
    is_tts_model_installed,
    recommended_models_for_language,
)
from persian_voice.services.tts_engines import TTS_CATALOG, default_tts_for_language  # noqa: E402
from persian_voice.settings_store import SettingsStore  # noqa: E402


def _prompt_text(label: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    raw = input(f"{label}{suffix}: ").strip()
    return raw if raw else default


def _prompt_yes_no(label: str, default: bool = True) -> bool:
    hint = "Y/n" if default else "y/N"
    raw = input(f"{label} [{hint}]: ").strip().lower()
    if not raw:
        return default
    return raw in ("y", "yes", "1", "true")


def _prompt_multi_select(
    title: str,
    items: list[tuple[str, str]],
    default_ids: list[str],
) -> list[str]:
    print(f"\n{title}")
    default_indices = [str(i + 1) for i, (mid, _) in enumerate(items) if mid in default_ids]
    for idx, (mid, desc) in enumerate(items, start=1):
        mark = "*" if mid in default_ids else " "
        print(f"  {idx}) [{mark}] {desc}")
    default_str = ",".join(default_indices) if default_indices else "none"
    raw = input(
        f"Enter numbers separated by commas (Enter for [{default_str}], 'all' for all, 'none' to skip): "
    ).strip().lower()
    if not raw:
        return [mid for mid, _ in items if mid in default_ids]
    if raw == "none":
        return []
    if raw == "all":
        return [mid for mid, _ in items]

    selected: list[str] = []
    for part in raw.replace(" ", ",").split(","):
        part = part.strip()
        if not part:
            continue
        if part.isdigit():
            pos = int(part) - 1
            if 0 <= pos < len(items):
                mid = items[pos][0]
                if mid not in selected:
                    selected.append(mid)
        else:
            for mid, _ in items:
                if mid == part and mid not in selected:
                    selected.append(mid)
    return selected


def run_interactive_setup(
    project_root: Path,
    *,
    non_interactive: bool = False,
    language_choice: str = "fa",
    provider_choice: str = "local",
    skip_download: bool = False,
    no_samples: bool = False,
) -> dict[str, Any]:
    """Run CLI setup and persist settings + optionally download chosen models."""
    root = setup_local_env(project_root)
    store = SettingsStore(root)
    raw = store.get_raw()

    if non_interactive:
        lang_mode = language_choice
        rec_asr, rec_tts = recommended_models_for_language(lang_mode)
        asr_ids = rec_asr
        tts_ids = rec_tts
        primary_lang = "en" if lang_mode == "en" else "fa"
        provider = provider_choice
        llm_update: dict[str, Any] = {"provider": provider}
        enable_siftdog = True
        siftdog_url = os.environ.get("SIFTDOG_MCP_URL", "http://127.0.0.1:8000/mcp")
    else:
        print("=" * 68)
        print("  Live Voice AI — First-Time Setup Wizard")
        print("=" * 68)

        print("\n1) Voice Language:")
        print("  1) Persian (FA) — Shenava ASR + Persian TTS")
        print("  2) English (EN) — Niagara ASR + Kokoro TTS")
        print("  3) Both Persian & English")
        lang_raw = _prompt_text("Select option (1/2/3)", "1").lower()
        if lang_raw in ("2", "en", "english"):
            lang_mode = "en"
            primary_lang = "en"
        elif lang_raw in ("3", "both"):
            lang_mode = "both"
            primary_lang = "fa"
        else:
            lang_mode = "fa"
            primary_lang = "fa"

        rec_asr, rec_tts = recommended_models_for_language(lang_mode)

        asr_items = [
            (
                s.id,
                f"{s.name} ({s.language.upper()}, {s.size_label}) "
                f"[{'installed' if is_asr_model_installed(root, s.id) else 'download'}] "
                f"- Card: {s.model_card_url}",
            )
            for s in ASR_CATALOG
        ]
        asr_ids = _prompt_multi_select("2) Select ASR Model(s) to download:", asr_items, rec_asr)

        tts_items = [
            (
                s.id,
                f"{s.name} ({'+'.join(l.upper() for l in s.languages)}, {len(s.voices)} voices, {s.size_label}) "
                f"[{'installed' if is_tts_model_installed(root, s.id) else 'download'}] "
                f"- Card: {s.model_card_url}",
            )
            for s in TTS_CATALOG
        ]
        tts_ids = _prompt_multi_select("3) Select TTS Model(s) to download:", tts_items, rec_tts)

        print("\n4) Select LLM Backend:")
        print("  1) Local OpenAI-compatible Server (Base URL + Model)")
        print("  2) Custom OpenAI-compatible API (Base URL + API Key + Model)")
        print("  3) Antigravity CLI (agy headless)")
        print("  4) Claude Code CLI (claude headless — optional, requires your own install/auth)")
        print("  5) OpenAI Codex CLI (codex headless — optional, requires your own install/auth)")
        p_map = {"1": "local", "2": "custom", "3": "agy", "4": "claude", "5": "codex"}
        p_raw = _prompt_text("Choose backend (1-5)", "1").lower()
        provider = p_map.get(p_raw, p_raw if p_raw in p_map.values() else "local")

        llm_update = {"provider": provider}
        cur_llm = raw.get("llm") or {}
        if provider == "local":
            loc = dict(cur_llm.get("local") or {})
            loc["base_url"] = _prompt_text("Local Server Base URL", str(loc.get("base_url") or "http://127.0.0.1:8080/v1"))
            loc["model"] = _prompt_text("Local Model ID", str(loc.get("model") or "unsloth/gemma-4-E2B-it-GGUF:UD-IQ3_XXS"))
            key = getpass.getpass("API Key (optional, Enter to skip/keep): ").strip()
            if key:
                loc["api_key"] = key
            llm_update["local"] = loc
        elif provider == "custom":
            cust = dict(cur_llm.get("custom") or {})
            cust["base_url"] = _prompt_text("Custom Base URL", str(cust.get("base_url") or "https://api.openai.com/v1"))
            key = getpass.getpass("API Key (leave blank to keep existing): ").strip()
            if key:
                cust["api_key"] = key
            cust["model"] = _prompt_text("Model ID", str(cust.get("model") or "gpt-4o-mini"))
            llm_update["custom"] = cust
        elif provider == "agy":
            agy_cfg = dict(cur_llm.get("agy") or {})
            agy_cfg["model"] = _prompt_text("AGY Model (blank for default)", str(agy_cfg.get("model") or ""))
            agy_cfg["mode"] = _prompt_text("AGY Mode (accept-edits/auto/plan)", str(agy_cfg.get("mode") or "accept-edits"))
            llm_update["agy"] = agy_cfg
        elif provider == "claude":
            cl_cfg = dict(cur_llm.get("claude") or {})
            cl_cfg["model"] = _prompt_text("Claude Model (e.g. sonnet, opus, or blank for default)", str(cl_cfg.get("model") or ""))
            cl_cfg["permission_mode"] = _prompt_text("Permission mode (acceptEdits/default/plan/dontAsk)", str(cl_cfg.get("permission_mode") or "acceptEdits"))
            llm_update["claude"] = cl_cfg
        else:
            cx_cfg = dict(cur_llm.get("codex") or {})
            cx_cfg["model"] = _prompt_text("Codex Model (e.g. gpt-5-codex, or blank for default)", str(cx_cfg.get("model") or ""))
            cx_cfg["sandbox"] = _prompt_text("Sandbox (workspace-write/read-only/danger-full-access)", str(cx_cfg.get("sandbox") or "workspace-write"))
            llm_update["codex"] = cx_cfg

        default_siftdog = os.environ.get("SIFTDOG_MCP_URL", "http://127.0.0.1:8000/mcp")
        enable_siftdog = _prompt_yes_no("\n5) Enable bundled Siftdog web search MCP server?", default=True)
        siftdog_url = _prompt_text("Siftdog MCP URL", default_siftdog) if enable_siftdog else default_siftdog

    # Choose best default TTS for selected language(s)
    tts_by_language = dict(raw.get("tts_by_language") or {})
    for lang_code in ("fa", "en"):
        matching = [
            s for s in TTS_CATALOG if s.id in tts_ids and lang_code in s.languages
        ]
        if matching:
            chosen = matching[0]
            default_voice = next(
                (v.id for v in chosen.voices if lang_code.upper() in v.language.upper()),
                chosen.voices[0].id,
            )
            tts_by_language[lang_code] = {"model": chosen.id, "voice": default_voice}
        elif lang_code not in tts_by_language:
            fb_m, fb_v = default_tts_for_language(lang_code)
            tts_by_language[lang_code] = {"model": fb_m, "voice": fb_v}

    mcp_servers = list(raw.get("mcp_servers") or [])
    siftdog_entry = next((m for m in mcp_servers if m.get("id") == "mcp-siftdog-default"), None)
    if siftdog_entry is None:
        mcp_servers.insert(
            0,
            {
                "id": "mcp-siftdog-default",
                "name": "siftdog",
                "enabled": enable_siftdog,
                "transport": "http",
                "url": siftdog_url,
                "headers": {},
                "command": "",
                "args": [],
                "env": {},
            },
        )
    else:
        siftdog_entry["enabled"] = enable_siftdog
        siftdog_entry["url"] = siftdog_url

    updated = store.update(
        {
            "setup_completed": True,
            "language": primary_lang,
            "tts_by_language": tts_by_language,
            "llm": llm_update,
            "mcp_servers": mcp_servers,
        }
    )

    if not skip_download:
        for aid in asr_ids:
            download_asr_model(root, aid, progress_cb=lambda msg: print(f"  {msg}"))
            print(f"  [OK] ASR installed: {aid}")
        for tid in tts_ids:
            download_tts_model(
                root,
                tid,
                generate_samples=not no_samples,
                progress_cb=lambda msg: print(f"  {msg}"),
            )
            print(f"  [OK] TTS installed: {tid}")

    print(f"\nSetup complete! Settings saved to {store.settings_path}")
    return {"settings": updated, "asr": asr_ids, "tts": tts_ids}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interactive setup wizard for Live Voice AI",
    )
    parser.add_argument("--non-interactive", "--yes", action="store_true", help="Use non-interactive defaults")
    parser.add_argument("--language", choices=("fa", "en", "both"), default="fa", help="Language preset in non-interactive mode")
    parser.add_argument("--provider", choices=("local", "custom", "agy", "claude", "codex"), default="local", help="LLM backend in non-interactive mode")
    parser.add_argument("--skip-download", action="store_true", help="Save configuration without downloading models yet")
    parser.add_argument("--no-samples", action="store_true", help="Skip generating sample WAV previews")
    args = parser.parse_args()

    run_interactive_setup(
        PROJECT_ROOT,
        non_interactive=args.non_interactive,
        language_choice=args.language,
        provider_choice=args.provider,
        skip_download=args.skip_download,
        no_samples=args.no_samples,
    )


if __name__ == "__main__":
    main()
