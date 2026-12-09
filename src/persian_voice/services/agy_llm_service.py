"""Headless CLI LLM services (Antigravity `agy`, Claude Code `claude`, OpenAI `codex`) and endpoint/auth checkers."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any

import httpx
from loguru import logger
from pipecat.frames.frames import (
    CancelFrame,
    Frame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.processors.aggregators.llm_context import standard_message_text
from pipecat.processors.frame_processor import FrameDirection
from pipecat.processors.frameworks.rtvi import RTVIServerMessageFrame
from pipecat.services.llm_service import LLMService
from pipecat.services.settings import LLMSettings

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def strip_ansi_and_spinners(text: str) -> str:
    """Clean ANSI escape codes and terminal spinner carriage-return updates."""
    no_ansi = _ANSI_RE.sub("", text or "")
    cleaned_lines: list[str] = []
    for raw_line in no_ansi.splitlines():
        if "\r" in raw_line:
            raw_line = raw_line.split("\r")[-1]
        stripped = raw_line.strip()
        if not stripped or re.match(r"^[⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏]\s+Fetching\b", stripped):
            continue
        cleaned_lines.append(stripped)
    return "\n".join(cleaned_lines)


def _resolve_cli_binary(
    name: str,
    explicit_path: str | None = None,
    fallbacks: tuple[str, ...] = (),
) -> str:
    if explicit_path and os.path.isfile(explicit_path):
        return explicit_path
    found = shutil.which(name)
    if found:
        return found
    for candidate in fallbacks:
        expanded = os.path.expanduser(candidate)
        if os.path.isfile(expanded):
            return expanded
    return ""


def resolve_agy_binary(explicit_path: str | None = None) -> str:
    """Locate the `agy` CLI binary."""
    return _resolve_cli_binary(
        "agy",
        explicit_path,
        ("~/.local/bin/agy", "/root/.local/bin/agy", "/usr/local/bin/agy"),
    )


def resolve_claude_binary(explicit_path: str | None = None) -> str:
    """Locate the `claude` CLI binary (optional external install; never auto-installed)."""
    return _resolve_cli_binary(
        "claude",
        explicit_path,
        ("~/.local/bin/claude", "~/.claude/local/claude", "/usr/local/bin/claude"),
    )


def resolve_codex_binary(explicit_path: str | None = None) -> str:
    """Locate the `codex` CLI binary (optional external install; never auto-installed)."""
    return _resolve_cli_binary(
        "codex",
        explicit_path,
        ("~/.local/bin/codex", "/usr/local/bin/codex"),
    )


async def check_openai_endpoint(
    base_url: str,
    api_key: str = "",
    model: str = "",
    *,
    timeout: float = 8.0,
) -> dict[str, Any]:
    """Verify an OpenAI-compatible API endpoint by querying `/models`."""
    cleaned_url = (base_url or "").strip().rstrip("/")
    if not cleaned_url:
        return {
            "ok": False,
            "status_code": 0,
            "latency_ms": 0.0,
            "models": [],
            "model_found": False,
            "error": "Base URL is required",
        }
    if not cleaned_url.startswith(("http://", "https://")):
        return {
            "ok": False,
            "status_code": 0,
            "latency_ms": 0.0,
            "models": [],
            "model_found": False,
            "error": "Base URL must start with http:// or https://",
        }

    models_url = cleaned_url if cleaned_url.endswith("/models") else f"{cleaned_url}/models"
    headers: dict[str, str] = {}
    if api_key and api_key.strip() and api_key.strip() != "not-needed":
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    t0 = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            resp = await client.get(models_url, headers=headers)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        models: list[str] = []
        try:
            payload = resp.json()
            if isinstance(payload, dict) and isinstance(payload.get("data"), list):
                models = [
                    str(item.get("id"))
                    for item in payload["data"]
                    if isinstance(item, dict) and item.get("id")
                ]
        except Exception:
            payload = None

        ok = 200 <= resp.status_code < 300
        wanted = (model or "").strip()
        wanted_base = wanted.split(":", 1)[0]
        model_found = bool(wanted) and (wanted in models or wanted_base in models)
        err = "" if ok else f"HTTP {resp.status_code}: {resp.text[:240]}"
        return {
            "ok": ok,
            "status_code": resp.status_code,
            "latency_ms": latency_ms,
            "models": models,
            "model_found": model_found,
            "error": err,
        }
    except Exception as exc:
        return {
            "ok": False,
            "status_code": 0,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "models": [],
            "model_found": False,
            "error": str(exc),
        }


async def _run_cli_capture(cmd: list[str], timeout: float) -> tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        return -1, "", f"Timed out after {timeout}s"

    out = strip_ansi_and_spinners((out_b or b"").decode("utf-8", errors="replace"))
    err = strip_ansi_and_spinners((err_b or b"").decode("utf-8", errors="replace"))
    return proc.returncode if proc.returncode is not None else -1, out, err


def is_running_in_container() -> bool:
    """Return True if the server process is executing inside a Docker/OCI container."""
    return (
        os.environ.get("RUNNING_IN_DOCKER", "").strip() == "1"
        or Path("/.dockerenv").exists()
    )


def _container_cli_hint(cli_name: str) -> str:
    return (
        f"Running inside Docker: host CLI '{cli_name}' is outside the container. "
        "Either switch to Local/Custom API URL, or run Siftdog in Docker and start voice-app natively on the host."
    )


async def check_agy_status(*, timeout: float = 18.0) -> dict[str, Any]:
    """Check whether `agy` CLI is installed, authenticated (via quota), and list models/MCPs."""
    in_docker = is_running_in_container()
    binary = resolve_agy_binary()
    if not binary:
        err = (
            _container_cli_hint("agy")
            if in_docker
            else "Antigravity CLI (`agy`) was not found on PATH."
        )
        return {
            "installed": False,
            "authenticated": False,
            "running_in_docker": in_docker,
            "binary_path": "",
            "quota_lines": [],
            "models": [],
            "mcp_servers": [],
            "error": err,
        }

    usage_res, models_res, mcp_res = await asyncio.gather(
        _run_cli_capture([binary, "usage"], timeout=timeout),
        _run_cli_capture([binary, "models"], timeout=timeout),
        _run_cli_capture([binary, "mcp", "list"], timeout=timeout),
    )

    usage_rc, usage_out, usage_err = usage_res
    usage_combined = "\n".join(part for part in (usage_out, usage_err) if part).strip()
    quota_lines = [ln for ln in usage_combined.splitlines() if ln and not ln.startswith("Quota:")]
    authenticated = usage_rc == 0 and (
        "Quota:" in usage_combined or "Limit Remaining" in usage_combined
    )

    models_rc, models_out, models_err = models_res
    models: list[dict[str, str]] = []
    if models_rc == 0:
        for line in models_out.splitlines():
            parts = line.split(None, 1)
            if len(parts) == 2 and parts[0] and not parts[0].startswith(("ERROR", "WARN")):
                models.append({"id": parts[0].strip(), "label": parts[1].strip()})

    _, mcp_out, _ = mcp_res
    mcp_lines = [
        ln
        for ln in mcp_out.splitlines()
        if ln and ln != "No MCP servers configured."
    ]

    error = ""
    if not authenticated:
        error = usage_err or usage_combined or models_err or "Not authenticated with `agy`."

    return {
        "installed": True,
        "authenticated": authenticated,
        "running_in_docker": in_docker,
        "binary_path": binary,
        "quota_lines": quota_lines,
        "models": models,
        "mcp_servers": mcp_lines,
        "error": error,
    }


async def check_claude_status(*, timeout: float = 12.0) -> dict[str, Any]:
    """Check whether `claude` CLI is installed locally and authenticated."""
    in_docker = is_running_in_container()
    binary = resolve_claude_binary()
    if not binary:
        err = (
            _container_cli_hint("claude")
            if in_docker
            else (
                "Claude Code CLI (`claude`) was not found on PATH. "
                "Install it separately if you have a Claude subscription or ANTHROPIC_API_KEY."
            )
        )
        return {
            "installed": False,
            "authenticated": False,
            "running_in_docker": in_docker,
            "binary_path": "",
            "version": "",
            "auth_output": "",
            "error": err,
        }

    ver_res, auth_res = await asyncio.gather(
        _run_cli_capture([binary, "--version"], timeout=timeout),
        _run_cli_capture([binary, "auth", "status"], timeout=timeout),
    )
    _, ver_out, _ = ver_res
    auth_rc, auth_out, auth_err = auth_res
    has_env_key = bool(os.environ.get("ANTHROPIC_API_KEY", "").strip())
    authenticated = (auth_rc == 0) or has_env_key
    combined_auth = "\n".join(p for p in (auth_out, auth_err) if p).strip()
    error = ""
    if not authenticated:
        error = combined_auth or "Claude Code CLI is not authenticated (run `claude auth login`)."

    return {
        "installed": True,
        "authenticated": authenticated,
        "running_in_docker": in_docker,
        "binary_path": binary,
        "version": ver_out.splitlines()[0] if ver_out else "",
        "auth_output": combined_auth or ("ANTHROPIC_API_KEY set" if has_env_key else ""),
        "error": error,
    }


async def check_codex_status(*, timeout: float = 12.0) -> dict[str, Any]:
    """Check whether `codex` CLI is installed locally and authenticated."""
    in_docker = is_running_in_container()
    binary = resolve_codex_binary()
    if not binary:
        err = (
            _container_cli_hint("codex")
            if in_docker
            else (
                "OpenAI Codex CLI (`codex`) was not found on PATH. "
                "Install it separately if you have a Codex/OpenAI subscription or OPENAI_API_KEY."
            )
        )
        return {
            "installed": False,
            "authenticated": False,
            "running_in_docker": in_docker,
            "binary_path": "",
            "version": "",
            "auth_output": "",
            "error": err,
        }

    ver_res, auth_res = await asyncio.gather(
        _run_cli_capture([binary, "--version"], timeout=timeout),
        _run_cli_capture([binary, "login", "status"], timeout=timeout),
    )
    _, ver_out, _ = ver_res
    auth_rc, auth_out, auth_err = auth_res
    has_env_key = bool(os.environ.get("OPENAI_API_KEY", "").strip())
    authenticated = (auth_rc == 0) or has_env_key
    combined_auth = "\n".join(p for p in (auth_out, auth_err) if p).strip()
    error = ""
    if not authenticated:
        error = combined_auth or "Codex CLI is not authenticated (run `codex login`)."

    return {
        "installed": True,
        "authenticated": authenticated,
        "running_in_docker": in_docker,
        "binary_path": binary,
        "version": ver_out.splitlines()[0] if ver_out else "",
        "auth_output": combined_auth or ("OPENAI_API_KEY set" if has_env_key else ""),
        "error": error,
    }


class SubprocessCLILLMService(LLMService):
    """Shared base class for streaming headless CLI-backed LLM harnesses."""

    _provider_label = "CLI"

    def __init__(
        self,
        *,
        workspace_dir: Path | str,
        system_prompt: str,
        model: str = "",
        timeout_secs: float = 180.0,
        continue_session: bool = True,
        binary_path: str = "",
        **kwargs,
    ):
        if "settings" not in kwargs:
            kwargs["settings"] = LLMSettings(
                model=(model or "").strip() or None,
                temperature=None,
                max_tokens=None,
                top_p=None,
                top_k=None,
                frequency_penalty=None,
                presence_penalty=None,
                seed=None,
                filter_incomplete_user_turns=None,
                user_turn_completion_config=None,
            )
        super().__init__(**kwargs)
        self._workspace_dir = str(Path(workspace_dir).resolve())
        self._system_prompt = system_prompt
        self._model = (model or "").strip()
        self._timeout_secs = max(15.0, float(timeout_secs))
        self._continue_session = bool(continue_session)
        self._binary_path = binary_path
        self._session_id: str | None = None
        self._active_proc: asyncio.subprocess.Process | None = None

    @property
    def conversation_id(self) -> str | None:
        return self._session_id

    def reset_conversation(self) -> None:
        """Clear saved session/thread ID so the next turn starts a fresh session."""
        self._session_id = None

    def _build_command(self, user_text: str) -> list[str]:
        raise NotImplementedError

    async def _handle_stream_event(
        self, event: dict[str, Any], state: dict[str, Any]
    ) -> None:
        raise NotImplementedError

    async def _terminate_active_proc(self) -> None:
        proc = self._active_proc
        if proc is None or proc.returncode is not None:
            return
        proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=2.0)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()

    @staticmethod
    def _extract_latest_user_text(messages: list[Any]) -> str:
        for msg in reversed(messages):
            role = msg.get("role") if isinstance(msg, dict) else getattr(msg, "role", None)
            if role == "user":
                return standard_message_text(msg).strip()
        return ""

    async def _emit_text(self, text: str, state: dict[str, Any]) -> None:
        if text:
            state["streamed_any"] = True
            await self.push_frame(LLMTextFrame(text=text))

    async def _emit_tool_activity(
        self, phase: str, tool: str, summary: str
    ) -> None:
        await self.push_frame(
            RTVIServerMessageFrame(
                data={
                    "kind": "tool_activity",
                    "phase": phase,
                    "tool": tool,
                    "summary": summary,
                }
            )
        )

    async def _run_cli_turn(self, user_text: str) -> None:
        cmd = self._build_command(user_text)
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=self._workspace_dir,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        self._active_proc = proc
        state: dict[str, Any] = {"streamed_any": False}

        try:
            assert proc.stdout is not None
            while True:
                raw_line = await asyncio.wait_for(
                    proc.stdout.readline(),
                    timeout=self._timeout_secs + 10.0,
                )
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(event, dict):
                    await self._handle_stream_event(event, state)

            rc = await proc.wait()
            if rc != 0 and not state["streamed_any"]:
                stderr_text = ""
                if proc.stderr:
                    stderr_text = strip_ansi_and_spinners(
                        (await proc.stderr.read()).decode("utf-8", errors="replace")
                    )
                raise RuntimeError(
                    stderr_text or f"{self._provider_label} exited with status {rc}"
                )
        finally:
            self._active_proc = None

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, (InterruptionFrame, CancelFrame)):
            await self._terminate_active_proc()
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, LLMContextFrame):
            user_text = self._extract_latest_user_text(frame.context.get_messages())
            if not user_text:
                return
            await self.push_frame(LLMFullResponseStartFrame())
            await self.start_processing_metrics()
            try:
                await self._run_cli_turn(user_text)
            except Exception as exc:
                logger.exception(f"{self.__class__.__name__} turn failed: {exc}")
                await self.push_error(
                    error_msg=f"{self._provider_label} execution error: {exc}",
                    exception=exc,
                )
            finally:
                await self.stop_processing_metrics()
                await self.push_frame(LLMFullResponseEndFrame())
            return

        await self.push_frame(frame, direction)


class AgyLLMService(SubprocessCLILLMService):
    """LLMService backed by headless `agy -p ... --output-format stream-json`."""

    _provider_label = "AGY"

    def __init__(
        self,
        *,
        workspace_dir: Path | str,
        system_prompt: str,
        model: str = "",
        effort: str = "",
        mode: str = "accept-edits",
        timeout_secs: float = 180.0,
        continue_session: bool = True,
        dangerously_skip_permissions: bool = False,
        binary_path: str | None = None,
        **kwargs,
    ):
        super().__init__(
            workspace_dir=workspace_dir,
            system_prompt=system_prompt,
            model=model,
            timeout_secs=timeout_secs,
            continue_session=continue_session,
            binary_path=binary_path or resolve_agy_binary(),
            **kwargs,
        )
        self._effort = (effort or "").strip()
        self._mode = (mode or "accept-edits").strip()
        self._dangerously_skip_permissions = bool(dangerously_skip_permissions)

    @property
    def _conversation_id(self) -> str | None:
        return self._session_id

    @_conversation_id.setter
    def _conversation_id(self, value: str | None) -> None:
        self._session_id = value

    def _build_command(self, user_text: str) -> list[str]:
        if not self._binary_path:
            raise FileNotFoundError("Antigravity CLI (`agy`) binary not found")

        prompt = user_text.strip()
        if self._session_id is None and self._system_prompt:
            prompt = f"[System Instructions]\n{self._system_prompt}\n\n[User]\n{prompt}"

        cmd: list[str] = [
            self._binary_path,
            "-p",
            prompt,
            "--output-format",
            "stream-json",
            "--disable-slash-commands",
            "--print-timeout",
            f"{int(self._timeout_secs)}s",
        ]
        if self._continue_session and self._session_id:
            cmd.extend(["--conversation", self._session_id])
        if self._model:
            cmd.extend(["--model", self._model])
        if self._effort:
            cmd.extend(["--effort", self._effort])
        if self._mode in ("accept-edits", "auto", "plan"):
            cmd.extend(["--mode", self._mode])
        if self._dangerously_skip_permissions:
            cmd.append("--dangerously-skip-permissions")
        return cmd

    async def _run_agy_turn(self, user_text: str) -> None:
        await self._run_cli_turn(user_text)

    async def _handle_stream_event(
        self, event: dict[str, Any], state: dict[str, Any]
    ) -> None:
        ev_type = event.get("event")
        if ev_type == "init":
            cid = event.get("conversation_id")
            if cid:
                self._session_id = str(cid)
        elif ev_type == "step_update":
            step = event.get("step_update") or {}
            step_type = str(step.get("step_type") or "")
            state_str = str(step.get("state") or "")
            if step_type == "agent_response":
                delta = step.get("text_delta") or ""
                if delta:
                    await self._emit_text(str(delta), state)
            elif step_type not in ("", "user_input", "agent_response"):
                await self._emit_tool_activity(
                    "done" if state_str.upper() == "DONE" else "start",
                    step_type,
                    f"AGY {step_type} ({state_str.lower() or 'running'})",
                )
        elif ev_type == "result":
            res = event.get("result") or {}
            cid = res.get("conversation_id") or event.get("conversation_id")
            if cid:
                self._session_id = str(cid)
            if not state["streamed_any"] and res.get("response"):
                await self._emit_text(str(res["response"]), state)
            await self.push_frame(
                RTVIServerMessageFrame(
                    data={
                        "kind": "agy_usage",
                        "conversation_id": self._session_id,
                        "duration_seconds": res.get("duration_seconds"),
                        "usage": res.get("usage") or {},
                    }
                )
            )


class ClaudeCodeLLMService(SubprocessCLILLMService):
    """LLMService backed by headless `claude -p ... --output-format stream-json`."""

    _provider_label = "Claude Code"

    def __init__(
        self,
        *,
        workspace_dir: Path | str,
        system_prompt: str,
        model: str = "",
        permission_mode: str = "acceptEdits",
        max_turns: int = 10,
        timeout_secs: float = 180.0,
        continue_session: bool = True,
        dangerously_skip_permissions: bool = False,
        binary_path: str | None = None,
        **kwargs,
    ):
        super().__init__(
            workspace_dir=workspace_dir,
            system_prompt=system_prompt,
            model=model,
            timeout_secs=timeout_secs,
            continue_session=continue_session,
            binary_path=binary_path or resolve_claude_binary(),
            **kwargs,
        )
        self._permission_mode = (permission_mode or "acceptEdits").strip()
        self._max_turns = max(1, int(max_turns))
        self._dangerously_skip_permissions = bool(dangerously_skip_permissions)

    def _build_command(self, user_text: str) -> list[str]:
        if not self._binary_path:
            raise FileNotFoundError(
                "Claude Code CLI (`claude`) binary not found. "
                "Install it externally if you have a Claude subscription or ANTHROPIC_API_KEY."
            )

        prompt = user_text.strip()
        cmd: list[str] = [
            self._binary_path,
            "-p",
            prompt,
            "--output-format",
            "stream-json",
            "--verbose",
            "--include-partial-messages",
        ]
        if self._continue_session and self._session_id:
            cmd.extend(["--resume", self._session_id])
        elif self._system_prompt:
            cmd.extend(["--append-system-prompt", self._system_prompt])
        if self._model:
            cmd.extend(["--model", self._model])
        if self._dangerously_skip_permissions:
            cmd.append("--dangerously-skip-permissions")
        elif self._permission_mode in (
            "default",
            "acceptEdits",
            "plan",
            "dontAsk",
            "bypassPermissions",
        ):
            cmd.extend(["--permission-mode", self._permission_mode])
        if self._max_turns > 0:
            cmd.extend(["--max-turns", str(self._max_turns)])
        return cmd

    async def _handle_stream_event(
        self, event: dict[str, Any], state: dict[str, Any]
    ) -> None:
        ev_type = str(event.get("type") or "")
        if ev_type == "system":
            sid = event.get("session_id")
            if sid:
                self._session_id = str(sid)
        elif ev_type == "stream_event":
            inner = event.get("event") or {}
            if inner.get("type") == "content_block_delta":
                delta = inner.get("delta") or {}
                if delta.get("type") == "text_delta" and delta.get("text"):
                    await self._emit_text(str(delta["text"]), state)
        elif ev_type == "assistant":
            msg = event.get("message") or {}
            blocks = msg.get("content") if isinstance(msg, dict) else None
            if isinstance(blocks, list):
                for block in blocks:
                    if not isinstance(block, dict):
                        continue
                    if block.get("type") == "tool_use":
                        tname = str(block.get("name") or "tool")
                        await self._emit_tool_activity("start", tname, f"Claude {tname}")
                    elif block.get("type") == "text" and block.get("text"):
                        state.setdefault("assistant_fallback", []).append(str(block["text"]))
        elif ev_type == "result":
            sid = event.get("session_id")
            if sid:
                self._session_id = str(sid)
            if event.get("is_error"):
                raise RuntimeError(str(event.get("result") or "Claude Code error"))
            if not state["streamed_any"]:
                fallback = event.get("result") or "".join(state.get("assistant_fallback") or [])
                if fallback:
                    await self._emit_text(str(fallback), state)
            dur_ms = event.get("duration_ms")
            await self.push_frame(
                RTVIServerMessageFrame(
                    data={
                        "kind": "cli_usage",
                        "provider": "claude",
                        "session_id": self._session_id,
                        "duration_seconds": (
                            round(float(dur_ms) / 1000.0, 2) if dur_ms is not None else None
                        ),
                        "total_cost_usd": event.get("total_cost_usd"),
                        "usage": event.get("usage") or {},
                    }
                )
            )


class CodexLLMService(SubprocessCLILLMService):
    """LLMService backed by headless `codex exec --json ...`."""

    _provider_label = "Codex"

    def __init__(
        self,
        *,
        workspace_dir: Path | str,
        system_prompt: str,
        model: str = "",
        sandbox: str = "workspace-write",
        timeout_secs: float = 180.0,
        continue_session: bool = True,
        dangerously_bypass_sandbox: bool = False,
        binary_path: str | None = None,
        **kwargs,
    ):
        super().__init__(
            workspace_dir=workspace_dir,
            system_prompt=system_prompt,
            model=model,
            timeout_secs=timeout_secs,
            continue_session=continue_session,
            binary_path=binary_path or resolve_codex_binary(),
            **kwargs,
        )
        self._sandbox = (sandbox or "workspace-write").strip()
        self._dangerously_bypass_sandbox = bool(dangerously_bypass_sandbox)

    def _build_command(self, user_text: str) -> list[str]:
        if not self._binary_path:
            raise FileNotFoundError(
                "OpenAI Codex CLI (`codex`) binary not found. "
                "Install it externally if you have a Codex/OpenAI subscription or OPENAI_API_KEY."
            )

        prompt = user_text.strip()
        resuming = bool(self._continue_session and self._session_id)
        if not resuming and self._system_prompt:
            prompt = f"[System Instructions]\n{self._system_prompt}\n\n[User]\n{prompt}"

        if resuming:
            cmd: list[str] = [
                self._binary_path,
                "exec",
                "resume",
                str(self._session_id),
                "--json",
                "--skip-git-repo-check",
            ]
        else:
            cmd = [
                self._binary_path,
                "exec",
                "--json",
                "--skip-git-repo-check",
            ]
            if not self._dangerously_bypass_sandbox:
                cmd.extend(["-a", "never"])
                if self._sandbox in ("read-only", "workspace-write", "danger-full-access"):
                    cmd.extend(["--sandbox", self._sandbox])

        if self._dangerously_bypass_sandbox:
            cmd.append("--dangerously-bypass-approvals-and-sandbox")
        if self._model:
            cmd.extend(["--model", self._model])

        cmd.append(prompt)
        return cmd

    async def _handle_stream_event(
        self, event: dict[str, Any], state: dict[str, Any]
    ) -> None:
        ev_type = str(event.get("type") or "")
        if ev_type == "thread.started":
            tid = event.get("thread_id")
            if tid:
                self._session_id = str(tid)
        elif ev_type in ("item.started", "item.completed"):
            item = event.get("item") or {}
            itype = str(item.get("type") or "")
            if ev_type == "item.started" and itype in (
                "command_execution",
                "file_change",
                "mcp_tool_call",
                "web_search",
            ):
                label = str(item.get("tool") or item.get("command") or itype)
                await self._emit_tool_activity("start", itype, f"Codex {label[:60]}")
            elif ev_type == "item.completed":
                if itype == "agent_message" and item.get("text"):
                    await self._emit_text(str(item["text"]), state)
                elif itype in (
                    "command_execution",
                    "file_change",
                    "mcp_tool_call",
                    "web_search",
                ):
                    await self._emit_tool_activity("done", itype, f"Codex {itype} completed")
        elif ev_type == "turn.completed":
            await self.push_frame(
                RTVIServerMessageFrame(
                    data={
                        "kind": "cli_usage",
                        "provider": "codex",
                        "session_id": self._session_id,
                        "usage": event.get("usage") or {},
                    }
                )
            )
        elif ev_type in ("turn.failed", "error"):
            err_obj = event.get("error")
            msg = event.get("message") or (
                err_obj.get("message") if isinstance(err_obj, dict) else str(err_obj or "")
            )
            raise RuntimeError(msg or "Codex turn failed")
