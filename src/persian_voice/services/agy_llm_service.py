"""Antigravity CLI (agy) headless LLM service and endpoint/auth connection checkers."""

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


def resolve_agy_binary(explicit_path: str | None = None) -> str:
    """Locate the `agy` CLI binary."""
    if explicit_path and os.path.isfile(explicit_path):
        return explicit_path
    found = shutil.which("agy")
    if found:
        return found
    fallback = "/root/.local/bin/agy"
    if os.path.isfile(fallback):
        return fallback
    return ""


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
        model_found = (
            bool(wanted)
            and (wanted in models or wanted_base in models)
        )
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


async def check_agy_status(*, timeout: float = 18.0) -> dict[str, Any]:
    """Check whether `agy` CLI is installed, authenticated (via quota), and list models/MCPs."""
    binary = resolve_agy_binary()
    if not binary:
        return {
            "installed": False,
            "authenticated": False,
            "binary_path": "",
            "quota_lines": [],
            "models": [],
            "mcp_servers": [],
            "error": "Antigravity CLI (`agy`) was not found on PATH.",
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
        "binary_path": binary,
        "quota_lines": quota_lines,
        "models": models,
        "mcp_servers": mcp_lines,
        "error": error,
    }


class AgyLLMService(LLMService):
    """Pipecat LLMService backed by headless `agy -p ... --output-format stream-json`."""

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
        self._effort = (effort or "").strip()
        self._mode = (mode or "accept-edits").strip()
        self._timeout_secs = max(15.0, float(timeout_secs))
        self._continue_session = bool(continue_session)
        self._dangerously_skip_permissions = bool(dangerously_skip_permissions)
        self._binary_path = binary_path or resolve_agy_binary()
        self._conversation_id: str | None = None
        self._active_proc: asyncio.subprocess.Process | None = None

    @property
    def conversation_id(self) -> str | None:
        return self._conversation_id

    def reset_conversation(self) -> None:
        """Clear saved conversation ID so the next turn starts a fresh `agy` thread."""
        self._conversation_id = None

    def _build_command(self, user_text: str) -> list[str]:
        if not self._binary_path:
            raise FileNotFoundError("Antigravity CLI (`agy`) binary not found")

        prompt = user_text.strip()
        if self._conversation_id is None and self._system_prompt:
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
        if self._continue_session and self._conversation_id:
            cmd.extend(["--conversation", self._conversation_id])
        if self._model:
            cmd.extend(["--model", self._model])
        if self._effort:
            cmd.extend(["--effort", self._effort])
        if self._mode in ("accept-edits", "auto", "plan"):
            cmd.extend(["--mode", self._mode])
        if self._dangerously_skip_permissions:
            cmd.append("--dangerously-skip-permissions")
        return cmd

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

    async def _run_agy_turn(self, user_text: str) -> None:
        cmd = self._build_command(user_text)
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=self._workspace_dir,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        self._active_proc = proc
        streamed_any = False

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

                ev_type = event.get("event")
                if ev_type == "init":
                    cid = event.get("conversation_id")
                    if cid:
                        self._conversation_id = str(cid)
                elif ev_type == "step_update":
                    step = event.get("step_update") or {}
                    step_type = str(step.get("step_type") or "")
                    state = str(step.get("state") or "")
                    if step_type == "agent_response":
                        delta = step.get("text_delta") or ""
                        if delta:
                            streamed_any = True
                            await self.push_frame(LLMTextFrame(text=delta))
                    elif step_type not in ("", "user_input", "agent_response"):
                        await self.push_frame(
                            RTVIServerMessageFrame(
                                data={
                                    "kind": "tool_activity",
                                    "phase": "done" if state.upper() == "DONE" else "start",
                                    "tool": step_type,
                                    "summary": f"AGY {step_type} ({state.lower() or 'running'})",
                                }
                            )
                        )
                elif ev_type == "result":
                    res = event.get("result") or {}
                    cid = res.get("conversation_id") or event.get("conversation_id")
                    if cid:
                        self._conversation_id = str(cid)
                    if not streamed_any and res.get("response"):
                        streamed_any = True
                        await self.push_frame(LLMTextFrame(text=str(res["response"])))
                    await self.push_frame(
                        RTVIServerMessageFrame(
                            data={
                                "kind": "agy_usage",
                                "conversation_id": self._conversation_id,
                                "duration_seconds": res.get("duration_seconds"),
                                "usage": res.get("usage") or {},
                            }
                        )
                    )

            rc = await proc.wait()
            if rc != 0 and not streamed_any:
                stderr_text = ""
                if proc.stderr:
                    stderr_text = strip_ansi_and_spinners(
                        (await proc.stderr.read()).decode("utf-8", errors="replace")
                    )
                raise RuntimeError(stderr_text or f"agy exited with status {rc}")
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
                await self._run_agy_turn(user_text)
            except Exception as exc:
                logger.exception(f"AgyLLMService turn failed: {exc}")
                await self.push_error(error_msg=f"AGY execution error: {exc}", exception=exc)
            finally:
                await self.stop_processing_metrics()
                await self.push_frame(LLMFullResponseEndFrame())
            return

        await self.push_frame(frame, direction)
