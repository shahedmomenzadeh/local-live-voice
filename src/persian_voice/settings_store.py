"""Persistent runtime settings and agent memory store (saved under .cache/)."""

from __future__ import annotations

import copy
import json
import os
import re
import threading
import uuid
from pathlib import Path
from typing import Any

from persian_voice.config import PipelineConfig, normalize_language

_MASK_BULLETS = "••••"
_SENSITIVE_KEY_PARTS = ("KEY", "TOKEN", "SECRET", "PASS", "AUTH")


def mask_secret(value: str | None) -> str:
    """Return a masked representation of a secret suitable for UI display."""
    raw = (value or "").strip()
    if not raw or raw == "not-needed":
        return ""
    if len(raw) <= 8:
        return _MASK_BULLETS
    return f"{raw[:3]}{_MASK_BULLETS}{raw[-4:]}"


def _looks_masked(value: str | None) -> bool:
    return bool(value and _MASK_BULLETS in value)


def _is_sensitive_name(name: str) -> bool:
    upper = name.upper()
    return any(part in upper for part in _SENSITIVE_KEY_PARTS)


def _sanitize_kv_dict(raw: Any) -> dict[str, str]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, str] = {}
    for k, v in raw.items():
        key = str(k).strip()
        if not key:
            continue
        out[key] = str(v) if v is not None else ""
    return out


def _normalize_args(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(item) for item in raw if str(item).strip()]
    if isinstance(raw, str):
        return [part for part in raw.split() if part]
    return []


def _normalize_mcp_servers(raw: Any, existing: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return copy.deepcopy(existing or [])

    existing_by_id = {str(item.get("id")): item for item in (existing or []) if item.get("id")}
    normalized: list[dict[str, Any]] = []

    for item in raw:
        if not isinstance(item, dict):
            continue
        sid = str(item.get("id") or "").strip() or f"mcp-{uuid.uuid4().hex[:8]}"
        prev = existing_by_id.get(sid, {})
        transport = str(item.get("transport") or "http").strip().lower()
        if transport not in ("http", "stdio"):
            transport = "http"

        name = re.sub(r"\s+", "-", str(item.get("name") or "server").strip()) or "server"

        headers = _sanitize_kv_dict(item.get("headers"))
        prev_headers = _sanitize_kv_dict(prev.get("headers"))
        for hk, hv in list(headers.items()):
            if _looks_masked(hv) and hk in prev_headers:
                headers[hk] = prev_headers[hk]

        env = _sanitize_kv_dict(item.get("env"))
        prev_env = _sanitize_kv_dict(prev.get("env"))
        for ek, ev in list(env.items()):
            if _looks_masked(ev) and ek in prev_env:
                env[ek] = prev_env[ek]

        normalized.append(
            {
                "id": sid,
                "name": name,
                "enabled": bool(item.get("enabled", True)),
                "transport": transport,
                "url": str(item.get("url") or "").strip(),
                "headers": headers,
                "command": str(item.get("command") or "").strip(),
                "args": _normalize_args(item.get("args")),
                "env": env,
            }
        )

    return normalized


class SettingsStore:
    """Thread-safe persistent store for LLM backend, MCP servers, harness options, and memory."""

    def __init__(self, project_root: Path, settings_path: Path | None = None):
        self._project_root = Path(project_root).resolve()
        self._cache_dir = self._project_root / ".cache"
        self._settings_path = (
            Path(settings_path).resolve()
            if settings_path is not None
            else self._cache_dir / "harness_settings.json"
        )
        self._memory_dir = (
            self._settings_path.parent / "agent-memory"
            if settings_path is not None
            else self._cache_dir / "agent-memory"
        )
        self._lock = threading.Lock()
        self._data: dict[str, Any] = self._load_or_init()

    @property
    def project_root(self) -> Path:
        return self._project_root

    @property
    def settings_path(self) -> Path:
        return self._settings_path

    @property
    def memory_dir(self) -> Path:
        return self._memory_dir

    def _default_data(self) -> dict[str, Any]:
        from persian_voice.services.model_manager import has_any_installed_models

        cfg = PipelineConfig.from_env(reload_dotenv=False)
        siftdog_url = os.environ.get("SIFTDOG_MCP_URL", "http://127.0.0.1:8000/mcp").strip()
        return {
            "setup_completed": has_any_installed_models(self._project_root),
            "language": cfg.language,
            "tts_by_language": {
                "fa": {"model": "ava-82m", "voice": "ava"},
                "en": {"model": "kokoro-82m", "voice": "af_heart"},
            },
            "llm": {
                "provider": "local",
                "local": {
                    "base_url": cfg.llm_base_url,
                    "api_key": "" if cfg.llm_api_key == "not-needed" else cfg.llm_api_key,
                    "model": cfg.llm_model,
                    "temperature": float(cfg.llm_temperature),
                    "max_tokens": int(cfg.llm_max_tokens),
                    "enable_thinking": bool(cfg.llm_enable_thinking),
                    "send_chat_template_kwargs": True,
                },
                "custom": {
                    "base_url": "",
                    "api_key": "",
                    "model": "",
                    "temperature": 0.7,
                    "max_tokens": 1024,
                    "enable_thinking": False,
                    "send_chat_template_kwargs": False,
                },
                "agy": {
                    "model": "",
                    "effort": "",
                    "mode": "accept-edits",
                    "workspace_dir": str(self._project_root),
                    "timeout_secs": 180,
                    "continue_session": True,
                    "dangerously_skip_permissions": False,
                },
                "claude": {
                    "model": "",
                    "permission_mode": "acceptEdits",
                    "max_turns": 10,
                    "workspace_dir": str(self._project_root),
                    "timeout_secs": 180,
                    "continue_session": True,
                    "dangerously_skip_permissions": False,
                },
                "codex": {
                    "model": "",
                    "sandbox": "workspace-write",
                    "workspace_dir": str(self._project_root),
                    "timeout_secs": 180,
                    "continue_session": True,
                    "dangerously_bypass_sandbox": False,
                },
            },
            "mcp_servers": [
                {
                    "id": "mcp-siftdog-default",
                    "name": "siftdog",
                    "enabled": True,
                    "transport": "http",
                    "url": siftdog_url or "http://127.0.0.1:8000/mcp",
                    "headers": {},
                    "command": "",
                    "args": [],
                    "env": {},
                }
            ],
            "harness": {
                "enabled": True,
                "workspace_dir": str(self._project_root),
                "allow_shell": True,
                "require_approval_for_risky": True,
                "memory_enabled": True,
                "spoken_tool_updates": True,
            },
        }

    def _merge_defaults(self, loaded: dict[str, Any]) -> dict[str, Any]:
        base = self._default_data()
        if not isinstance(loaded, dict):
            return base

        if "setup_completed" in loaded and loaded.get("setup_completed") is not None:
            base["setup_completed"] = bool(loaded["setup_completed"])

        if "language" in loaded and loaded.get("language") is not None:
            base["language"] = normalize_language(
                str(loaded.get("language")),
                default=base["language"],
            )

        loaded_tts_by_lang = loaded.get("tts_by_language")
        if isinstance(loaded_tts_by_lang, dict):
            for lang_code in ("fa", "en"):
                entry = loaded_tts_by_lang.get(lang_code)
                if isinstance(entry, dict):
                    model = str(entry.get("model") or "").strip()
                    voice = str(entry.get("voice") or "").strip()
                    if model and voice:
                        base["tts_by_language"][lang_code] = {
                            "model": model,
                            "voice": voice,
                        }

        loaded_llm = loaded.get("llm")
        if isinstance(loaded_llm, dict):
            provider = str(loaded_llm.get("provider") or base["llm"]["provider"]).strip().lower()
            if provider in ("local", "custom", "agy", "claude", "codex"):
                base["llm"]["provider"] = provider

            for profile in ("local", "custom"):
                src = loaded_llm.get(profile)
                if isinstance(src, dict):
                    dst = base["llm"][profile]
                    for key in (
                        "base_url",
                        "api_key",
                        "model",
                        "temperature",
                        "max_tokens",
                        "enable_thinking",
                        "send_chat_template_kwargs",
                    ):
                        if key in src and src[key] is not None:
                            dst[key] = src[key]

            for cli_profile, keys in (
                (
                    "agy",
                    (
                        "model",
                        "effort",
                        "mode",
                        "workspace_dir",
                        "timeout_secs",
                        "continue_session",
                        "dangerously_skip_permissions",
                    ),
                ),
                (
                    "claude",
                    (
                        "model",
                        "permission_mode",
                        "max_turns",
                        "workspace_dir",
                        "timeout_secs",
                        "continue_session",
                        "dangerously_skip_permissions",
                    ),
                ),
                (
                    "codex",
                    (
                        "model",
                        "sandbox",
                        "workspace_dir",
                        "timeout_secs",
                        "continue_session",
                        "dangerously_bypass_sandbox",
                    ),
                ),
            ):
                cli_src = loaded_llm.get(cli_profile)
                if isinstance(cli_src, dict):
                    dst = base["llm"][cli_profile]
                    for key in keys:
                        if key in cli_src and cli_src[key] is not None:
                            dst[key] = cli_src[key]

        if "mcp_servers" in loaded:
            base["mcp_servers"] = _normalize_mcp_servers(loaded["mcp_servers"])

        loaded_harness = loaded.get("harness")
        if isinstance(loaded_harness, dict):
            dst = base["harness"]
            for key in (
                "enabled",
                "workspace_dir",
                "allow_shell",
                "require_approval_for_risky",
                "memory_enabled",
                "spoken_tool_updates",
            ):
                if key in loaded_harness and loaded_harness[key] is not None:
                    dst[key] = loaded_harness[key]

        return base

    def _load_or_init(self) -> dict[str, Any]:
        if self._settings_path.is_file():
            try:
                raw = json.loads(self._settings_path.read_text(encoding="utf-8"))
                return self._merge_defaults(raw)
            except Exception:
                pass
        return self._default_data()

    def _save_locked(self) -> None:
        self._settings_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self._settings_path.with_suffix(".tmp.json")
        tmp_path.write_text(
            json.dumps(self._data, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        try:
            os.chmod(tmp_path, 0o600)
        except OSError:
            pass
        tmp_path.replace(self._settings_path)
        try:
            os.chmod(self._settings_path, 0o600)
        except OSError:
            pass

    def get_raw(self) -> dict[str, Any]:
        """Return a deep copy of settings including unmasked secrets (server-side only)."""
        with self._lock:
            return copy.deepcopy(self._data)

    def to_public_dict(self) -> dict[str, Any]:
        """Return settings safe for UI rendering with secrets masked."""
        with self._lock:
            snap = copy.deepcopy(self._data)

        for profile in ("local", "custom"):
            prof = snap["llm"][profile]
            raw_key = str(prof.pop("api_key", "") or "")
            prof["api_key_set"] = bool(raw_key.strip())
            prof["api_key_masked"] = mask_secret(raw_key)

        for srv in snap["mcp_servers"]:
            headers = srv.get("headers") or {}
            srv["headers"] = {
                k: (mask_secret(v) if _is_sensitive_name(k) else v)
                for k, v in headers.items()
            }
            env = srv.get("env") or {}
            srv["env"] = {
                k: (mask_secret(v) if _is_sensitive_name(k) else v)
                for k, v in env.items()
            }

        return snap

    def _apply_profile_update(self, dst: dict[str, Any], src: dict[str, Any]) -> None:
        if "base_url" in src and src["base_url"] is not None:
            dst["base_url"] = str(src["base_url"]).strip()
        if "model" in src and src["model"] is not None:
            dst["model"] = str(src["model"]).strip()
        if "temperature" in src and src["temperature"] is not None:
            dst["temperature"] = float(src["temperature"])
        if "max_tokens" in src and src["max_tokens"] is not None:
            dst["max_tokens"] = max(16, int(src["max_tokens"]))
        if "enable_thinking" in src and src["enable_thinking"] is not None:
            dst["enable_thinking"] = bool(src["enable_thinking"])
        if "send_chat_template_kwargs" in src and src["send_chat_template_kwargs"] is not None:
            dst["send_chat_template_kwargs"] = bool(src["send_chat_template_kwargs"])

        if src.get("clear_api_key") is True:
            dst["api_key"] = ""
        elif "api_key" in src and src["api_key"] is not None:
            incoming = str(src["api_key"]).strip()
            if incoming and not _looks_masked(incoming):
                dst["api_key"] = incoming

    def get_language(self) -> str:
        """Return the currently persisted language ('fa' or 'en')."""
        with self._lock:
            return normalize_language(self._data.get("language"))

    def get_tts_for_language(self, language: str) -> tuple[str, str]:
        """Return persisted (model, voice) for the specified language."""
        lang = normalize_language(language)
        with self._lock:
            entry = (self._data.get("tts_by_language") or {}).get(lang) or {}
            model = str(entry.get("model") or "").strip()
            voice = str(entry.get("voice") or "").strip()
        if model and voice:
            return model, voice
        return ("kokoro-82m", "af_heart") if lang == "en" else ("ava-82m", "ava")

    def set_tts_for_language(self, language: str, model: str, voice: str) -> None:
        """Persist the preferred (model, voice) for the specified language."""
        lang = normalize_language(language)
        with self._lock:
            tts_map = self._data.setdefault("tts_by_language", {})
            tts_map[lang] = {"model": model, "voice": voice}
            self._save_locked()

    def update(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Merge updates, preserve omitted/masked secrets, persist, and return public view."""
        with self._lock:
            if "setup_completed" in payload and payload["setup_completed"] is not None:
                self._data["setup_completed"] = bool(payload["setup_completed"])

            if "language" in payload and payload["language"] is not None:
                raw_lang = str(payload["language"]).strip().lower()
                if raw_lang in ("fa", "en"):
                    self._data["language"] = raw_lang

            tts_map_in = payload.get("tts_by_language")
            if isinstance(tts_map_in, dict):
                tts_map = self._data.setdefault("tts_by_language", {})
                for lang_code in ("fa", "en"):
                    entry = tts_map_in.get(lang_code)
                    if isinstance(entry, dict):
                        model = str(entry.get("model") or "").strip()
                        voice = str(entry.get("voice") or "").strip()
                        if model and voice:
                            tts_map[lang_code] = {"model": model, "voice": voice}

            llm_in = payload.get("llm")
            if isinstance(llm_in, dict):
                provider = llm_in.get("provider")
                if isinstance(provider, str) and provider.strip().lower() in (
                    "local",
                    "custom",
                    "agy",
                    "claude",
                    "codex",
                ):
                    self._data["llm"]["provider"] = provider.strip().lower()

                for profile in ("local", "custom"):
                    if isinstance(llm_in.get(profile), dict):
                        self._apply_profile_update(self._data["llm"][profile], llm_in[profile])

                agy_in = llm_in.get("agy")
                if isinstance(agy_in, dict):
                    dst = self._data["llm"]["agy"]
                    if "model" in agy_in and agy_in["model"] is not None:
                        dst["model"] = str(agy_in["model"]).strip()
                    if "effort" in agy_in and agy_in["effort"] is not None:
                        dst["effort"] = str(agy_in["effort"]).strip()
                    if "mode" in agy_in and agy_in["mode"] is not None:
                        mode = str(agy_in["mode"]).strip()
                        if mode in ("accept-edits", "auto", "plan"):
                            dst["mode"] = mode
                    if "workspace_dir" in agy_in and agy_in["workspace_dir"] is not None:
                        ws = str(agy_in["workspace_dir"]).strip()
                        dst["workspace_dir"] = ws or str(self._project_root)
                    if "timeout_secs" in agy_in and agy_in["timeout_secs"] is not None:
                        dst["timeout_secs"] = max(15, int(agy_in["timeout_secs"]))
                    if "continue_session" in agy_in and agy_in["continue_session"] is not None:
                        dst["continue_session"] = bool(agy_in["continue_session"])
                    if "dangerously_skip_permissions" in agy_in and agy_in["dangerously_skip_permissions"] is not None:
                        dst["dangerously_skip_permissions"] = bool(agy_in["dangerously_skip_permissions"])

                claude_in = llm_in.get("claude")
                if isinstance(claude_in, dict):
                    dst = self._data["llm"]["claude"]
                    if "model" in claude_in and claude_in["model"] is not None:
                        dst["model"] = str(claude_in["model"]).strip()
                    if "permission_mode" in claude_in and claude_in["permission_mode"] is not None:
                        pmode = str(claude_in["permission_mode"]).strip()
                        if pmode in ("default", "acceptEdits", "plan", "dontAsk", "bypassPermissions"):
                            dst["permission_mode"] = pmode
                    if "max_turns" in claude_in and claude_in["max_turns"] is not None:
                        dst["max_turns"] = max(1, int(claude_in["max_turns"]))
                    if "workspace_dir" in claude_in and claude_in["workspace_dir"] is not None:
                        ws = str(claude_in["workspace_dir"]).strip()
                        dst["workspace_dir"] = ws or str(self._project_root)
                    if "timeout_secs" in claude_in and claude_in["timeout_secs"] is not None:
                        dst["timeout_secs"] = max(15, int(claude_in["timeout_secs"]))
                    if "continue_session" in claude_in and claude_in["continue_session"] is not None:
                        dst["continue_session"] = bool(claude_in["continue_session"])
                    if "dangerously_skip_permissions" in claude_in and claude_in["dangerously_skip_permissions"] is not None:
                        dst["dangerously_skip_permissions"] = bool(claude_in["dangerously_skip_permissions"])

                codex_in = llm_in.get("codex")
                if isinstance(codex_in, dict):
                    dst = self._data["llm"]["codex"]
                    if "model" in codex_in and codex_in["model"] is not None:
                        dst["model"] = str(codex_in["model"]).strip()
                    if "sandbox" in codex_in and codex_in["sandbox"] is not None:
                        sb = str(codex_in["sandbox"]).strip()
                        if sb in ("read-only", "workspace-write", "danger-full-access"):
                            dst["sandbox"] = sb
                    if "workspace_dir" in codex_in and codex_in["workspace_dir"] is not None:
                        ws = str(codex_in["workspace_dir"]).strip()
                        dst["workspace_dir"] = ws or str(self._project_root)
                    if "timeout_secs" in codex_in and codex_in["timeout_secs"] is not None:
                        dst["timeout_secs"] = max(15, int(codex_in["timeout_secs"]))
                    if "continue_session" in codex_in and codex_in["continue_session"] is not None:
                        dst["continue_session"] = bool(codex_in["continue_session"])
                    if "dangerously_bypass_sandbox" in codex_in and codex_in["dangerously_bypass_sandbox"] is not None:
                        dst["dangerously_bypass_sandbox"] = bool(codex_in["dangerously_bypass_sandbox"])

            if "mcp_servers" in payload:
                self._data["mcp_servers"] = _normalize_mcp_servers(
                    payload["mcp_servers"],
                    existing=self._data.get("mcp_servers"),
                )

            harness_in = payload.get("harness")
            if isinstance(harness_in, dict):
                dst = self._data["harness"]
                if "enabled" in harness_in and harness_in["enabled"] is not None:
                    dst["enabled"] = bool(harness_in["enabled"])
                if "workspace_dir" in harness_in and harness_in["workspace_dir"] is not None:
                    ws = str(harness_in["workspace_dir"]).strip()
                    dst["workspace_dir"] = ws or str(self._project_root)
                for flag in (
                    "allow_shell",
                    "require_approval_for_risky",
                    "memory_enabled",
                    "spoken_tool_updates",
                ):
                    if flag in harness_in and harness_in[flag] is not None:
                        dst[flag] = bool(harness_in[flag])

            self._save_locked()

        return self.to_public_dict()

    def _ensure_memory_dir(self) -> None:
        self._memory_dir.mkdir(parents=True, exist_ok=True)
        instr = self._memory_dir / "instructions.md"
        notes = self._memory_dir / "notes.md"
        if not instr.exists():
            instr.write_text("", encoding="utf-8")
        if not notes.exists():
            notes.write_text("", encoding="utf-8")

    def read_memory(self) -> dict[str, str]:
        """Read persistent standing instructions and agent notes."""
        with self._lock:
            self._ensure_memory_dir()
            return {
                "instructions": (self._memory_dir / "instructions.md").read_text(encoding="utf-8"),
                "notes": (self._memory_dir / "notes.md").read_text(encoding="utf-8"),
            }

    def write_memory(
        self,
        *,
        instructions: str | None = None,
        notes: str | None = None,
    ) -> dict[str, str]:
        """Persist updated standing instructions and/or notes."""
        with self._lock:
            self._ensure_memory_dir()
            if instructions is not None:
                (self._memory_dir / "instructions.md").write_text(instructions, encoding="utf-8")
            if notes is not None:
                (self._memory_dir / "notes.md").write_text(notes, encoding="utf-8")
            return {
                "instructions": (self._memory_dir / "instructions.md").read_text(encoding="utf-8"),
                "notes": (self._memory_dir / "notes.md").read_text(encoding="utf-8"),
            }

    def append_note(self, title: str, content: str) -> str:
        """Append a titled note entry to notes.md and return the entry string."""
        clean_title = (title or "Note").strip()
        clean_content = (content or "").strip()
        entry = f"### {clean_title}\n{clean_content}\n"
        with self._lock:
            self._ensure_memory_dir()
            notes_path = self._memory_dir / "notes.md"
            existing = notes_path.read_text(encoding="utf-8").rstrip()
            updated = f"{existing}\n\n{entry}" if existing else entry
            notes_path.write_text(updated, encoding="utf-8")
        return entry


_SHARED_STORE: SettingsStore | None = None
_STORE_LOCK = threading.Lock()


def get_settings_store(project_root: Path | None = None) -> SettingsStore:
    """Return the process-wide SettingsStore singleton."""
    global _SHARED_STORE
    with _STORE_LOCK:
        if _SHARED_STORE is None:
            cfg = PipelineConfig.from_env(project_root, reload_dotenv=False)
            _SHARED_STORE = SettingsStore(cfg.project_root)
        return _SHARED_STORE
