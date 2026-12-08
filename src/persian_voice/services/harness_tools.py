"""Agentic workspace tools, safety guards, MCP tool wrapping, and harness prompt builder."""

from __future__ import annotations

import asyncio
import fnmatch
import html as html_lib
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import pipecat.frames.frames as frames
from loguru import logger
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.processors.frameworks.rtvi import RTVIServerMessageFrame
from pipecat.services.llm_service import FunctionCallParams

from persian_voice.config import normalize_language
from persian_voice.services.approval_manager import ApprovalManager
from persian_voice.services.mcp_client import call_mcp_tool, discover_mcp_tools
from persian_voice.settings_store import SettingsStore

_SECRET_DIRS = {".ssh", ".aws", ".gnupg", ".kube"}
_SKIP_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "__pycache__",
        "node_modules",
        ".cache",
        "models",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "dist",
        "build",
    }
)
_MAX_GREP_FILE_BYTES = 512 * 1024
_TTSSpeakFrame = getattr(frames, "TTSSpeakFrame", None)

DENY_CMD_PATTERN = re.compile(
    r"(?:^|[;&|]\s*|&&\s*|\|\|\s*)(?:git\s+(?:reset\s+--hard|rebase)\b|git\s+commit\s+--amend\b)"
    r"|harness_settings\.json|(?<![\w.])\.env(?:\b|\.)|/\.ssh/",
    re.IGNORECASE,
)

RISKY_CMD_PATTERN = re.compile(
    r"(?:^|[;&|]\s*|&&\s*|\|\|\s*)(?:sudo\s+|env\s+)?"
    r"(?:git\s+push|rm\s+-rf|ssh|scp|rsync|gh|docker\s+push|npm\s+publish|vercel|fly|flyctl)\b",
    re.IGNORECASE,
)

_MAX_FILE_CHARS = 16_000
_MAX_CMD_OUTPUT = 12_000
_MAX_WEB_CHARS = 8_000


def is_secret_path(target: Path) -> bool:
    """Return True if path points to sensitive credential files or directories."""
    if any(part.lower() in _SECRET_DIRS for part in target.parts):
        return True
    name = target.name.lower()
    return (
        name == "harness_settings.json"
        or name.startswith(".env")
        or name.endswith((".key", ".pem"))
        or name.startswith(("id_rsa", "id_ed25519"))
    )


def resolve_workspace_path(workspace: Path, raw_path: str) -> Path:
    """Resolve a relative or absolute path strictly inside `workspace` without secrets."""
    ws = workspace.resolve()
    raw = (raw_path or ".").strip()
    candidate = Path(raw)
    target = (candidate if candidate.is_absolute() else ws / candidate).resolve()
    if not target.is_relative_to(ws):
        raise PermissionError(f"Path must stay inside workspace {ws}: {raw_path}")
    if is_secret_path(target):
        raise PermissionError(f"Access to secret/credential path is denied: {target.name}")
    return target


def _html_to_text(raw_html: str) -> str:
    cleaned = re.sub(r"<(script|style|noscript)[^>]*>.*?</\1>", " ", raw_html, flags=re.I | re.S)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = html_lib.unescape(cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated {len(text) - limit} chars]"


async def _emit_ui(params: FunctionCallParams, payload: dict[str, Any]) -> None:
    try:
        await params.llm.push_frame(RTVIServerMessageFrame(data=payload))
    except Exception:
        pass


async def _speak_cue(params: FunctionCallParams, enabled: bool, text: str) -> None:
    if not enabled or _TTSSpeakFrame is None:
        return
    try:
        await params.llm.push_frame(_TTSSpeakFrame(text=text, append_to_context=False))
    except Exception:
        pass


def build_harness_system_prompt(
    base_prompt: str,
    settings: dict[str, Any],
    memory: dict[str, str],
    *,
    is_agy: bool = False,
    language: str = "fa",
) -> str:
    """Build the spoken-voice system prompt augmented with harness capabilities & memory."""
    lang = normalize_language(language or settings.get("language"))
    now_str = datetime.now().astimezone().strftime("%A, %B %d, %Y %H:%M %Z").strip()
    parts = [base_prompt.strip()]
    parts.append(
        f"Current local date and time: {now_str}."
        if lang == "en"
        else f"تاریخ و زمان فعلی: {now_str}"
    )
    harness = settings.get("harness") or {}
    if harness.get("enabled", True):
        ws = harness.get("workspace_dir") or "."
        if lang == "en":
            if is_agy:
                parts.append(
                    f"You have coding, file reading/editing, and terminal command tools inside workspace '{ws}'. "
                    "When responding by voice, explain results or code changes smoothly and concisely in conversational English, and never speak code syntax like backticks or brackets aloud."
                )
            else:
                parts.append(
                    f"You are a live voice assistant equipped with software engineering, web search, and memory tools in workspace '{ws}'. "
                    "Use file and terminal tools for code tasks, MCP or web fetch tools for search, and memory tools for persistent notes. "
                    "If basic search snippets lack exact facts or an extracted page only shows ads or empty text (JavaScript-rendered sites), retry with search_depth='advanced' or extract an alternative static/official source such as weather.gov or Wikipedia. "
                    "Your final response will be spoken aloud, so summarize outcomes clearly in natural conversational English without raw code dumps or backticks."
                )
        elif is_agy:
            parts.append(
                f"تو روی فضای کاری «{ws}» دسترسی ابزارهای کدنویسی، خواندن و ویرایش فایل و دستورهای ترمینال را داری. "
                "هنگام پاسخ صوتی، نتیجه کار یا تغییر کد را خیلی روان، کوتاه و محاوره‌ای به فارسی توضیح بده و هرگز علامت‌های کد یا کاراکترهای فنی مثل بک‌تیک و براکت را با صدای بلند نگو."
            )
        else:
            parts.append(
                f"تو یک دستیار صوتی مجهز به ابزارهای مهندسی نرم‌افزار، جستجو و حافظه در پوشه کاری «{ws}» هستی. "
                "برای کار با کد از ابزارهای فایل و ترمینال، برای جستجوی وب از ابزارهای MCP و دریافت صفحه، و برای یادداشت‌های ماندگار از حافظه استفاده کن. "
                "اگر خلاصه‌های جستجو اطلاعات دقیق نداشتند یا صفحه استخراج‌شده فقط تبلیغ یا متن خالی بود، با عمق پیشرفته (search_depth='advanced') دوباره جستجو کن یا لینک استاتیک/رسمی دیگری مثل weather.gov یا ویکی‌پدیا را بخوان. "
                "پاسخ نهایی برای پخش صوتی است؛ پس نتیجه کار را کوتاه، روان و محاوره‌ای به فارسی بگو و از خواندن نشانه‌های کد، بک‌تیک یا خروجی خام طولانی خودداری کن."
            )

    if harness.get("memory_enabled", True):
        instructions = (memory.get("instructions") or "").strip()
        notes = (memory.get("notes") or "").strip()
        if instructions:
            header = "User standing instructions:" if lang == "en" else "دستورالعمل‌های همیشگی کاربر:"
            parts.append(f"{header}\n{_truncate(instructions, 2000)}")
        if notes:
            header = "Saved notes:" if lang == "en" else "یادداشت‌های ذخیره‌شده قبلی:"
            parts.append(f"{header}\n{_truncate(notes, 2000)}")

    return "\n\n".join(parts)


async def build_harness_tools(
    settings: dict[str, Any],
    store: SettingsStore,
    approval_manager: ApprovalManager,
    *,
    mcp_tools_override: list[dict[str, Any]] | None = None,
) -> list[FunctionSchema]:
    """Build Pipecat FunctionSchema tools for coding, web search/fetch, shell, memory, and MCP."""
    harness = settings.get("harness") or {}
    if not harness.get("enabled", True):
        return []

    lang = normalize_language(settings.get("language"))
    workspace = Path(str(harness.get("workspace_dir") or store.project_root)).resolve()
    allow_shell = bool(harness.get("allow_shell", True))
    require_approval = bool(harness.get("require_approval_for_risky", True))
    memory_enabled = bool(harness.get("memory_enabled", True))
    spoken_cues = bool(harness.get("spoken_tool_updates", True))

    async def _run_with_events(
        params: FunctionCallParams,
        tool_name: str,
        summary: str,
        cue: str | None,
        fn,
    ) -> None:
        t0 = time.perf_counter()
        await _emit_ui(
            params,
            {
                "kind": "tool_activity",
                "phase": "start",
                "tool": tool_name,
                "summary": summary,
            },
        )
        if cue:
            await _speak_cue(params, spoken_cues, cue)

        try:
            result = await fn()
            duration_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            preview = (
                result
                if isinstance(result, str)
                else str(result.get("summary") or result.get("output") or result)[:300]
            )
            await _emit_ui(
                params,
                {
                    "kind": "tool_activity",
                    "phase": "done",
                    "tool": tool_name,
                    "summary": summary,
                    "output_preview": _truncate(str(preview), 300),
                    "duration_ms": duration_ms,
                },
            )
            await params.result_callback(result if isinstance(result, dict) else {"output": result})
        except Exception as exc:
            duration_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            await _emit_ui(
                params,
                {
                    "kind": "tool_activity",
                    "phase": "error",
                    "tool": tool_name,
                    "summary": f"{summary} ({exc})",
                    "output_preview": str(exc)[:300],
                    "duration_ms": duration_ms,
                },
            )
            await params.result_callback({"error": str(exc)})

    def _walk_workspace(base: Path, *, include_dirs: bool) -> list[Path]:
        """Top-down pruned walk inside `workspace` keeping heavy/secret trees untouched."""
        if base.is_file():
            return [] if is_secret_path(base) else [base]
        if not base.is_dir():
            return []
        collected: list[Path] = []
        for root_str, dirs, files in os.walk(base, topdown=True):
            root_path = Path(root_str)
            dirs[:] = sorted(
                d
                for d in dirs
                if d not in _SKIP_DIRS and not is_secret_path(root_path / d)
            )
            if include_dirs:
                for d in dirs:
                    collected.append(root_path / d)
            for fname in sorted(files):
                fp = root_path / fname
                if not is_secret_path(fp):
                    collected.append(fp)
        return collected

    async def _read_file_handler(params: FunctionCallParams) -> None:
        args = params.arguments
        path = str(args.get("path") or "")

        def _sync_read():
            target = resolve_workspace_path(workspace, path)
            if not target.is_file():
                raise FileNotFoundError(f"File not found: {path}")
            lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
            start = max(1, int(args.get("start_line") or 1))
            end = int(args.get("end_line") or len(lines))
            slice_lines = lines[start - 1 : end]
            body = "\n".join(f"{start + i}: {ln}" for i, ln in enumerate(slice_lines))
            return {"path": str(target.relative_to(workspace)), "content": _truncate(body, _MAX_FILE_CHARS)}

        await _run_with_events(
            params,
            "read_file",
            f"Reading {path}",
            None,
            lambda: asyncio.to_thread(_sync_read),
        )

    async def _write_file_handler(params: FunctionCallParams) -> None:
        args = params.arguments
        path = str(args.get("path") or "")
        content = str(args.get("content") or "")

        def _sync_write():
            target = resolve_workspace_path(workspace, path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            return {
                "ok": True,
                "path": str(target.relative_to(workspace)),
                "bytes": len(content.encode("utf-8")),
            }

        await _run_with_events(
            params,
            "write_file",
            f"Writing {path}",
            None,
            lambda: asyncio.to_thread(_sync_write),
        )

    async def _edit_file_handler(params: FunctionCallParams) -> None:
        args = params.arguments
        path = str(args.get("path") or "")
        target_text = str(args.get("target") or "")
        replacement = str(args.get("replacement") or "")

        def _sync_edit():
            target = resolve_workspace_path(workspace, path)
            if not target.is_file():
                raise FileNotFoundError(f"File not found: {path}")
            raw = target.read_text(encoding="utf-8")
            count = raw.count(target_text)
            if count == 0:
                raise ValueError("Target text not found in file")
            if count > 1:
                raise ValueError(f"Target matched {count} times; provide more surrounding context")
            target.write_text(raw.replace(target_text, replacement, 1), encoding="utf-8")
            return {"ok": True, "path": str(target.relative_to(workspace))}

        await _run_with_events(
            params,
            "edit_file",
            f"Editing {path}",
            None,
            lambda: asyncio.to_thread(_sync_edit),
        )

    async def _list_files_handler(params: FunctionCallParams) -> None:
        args = params.arguments
        path = str(args.get("path") or ".")
        pattern = str(args.get("pattern") or "*")

        def _sync_list():
            base = resolve_workspace_path(workspace, path)
            if not base.is_dir():
                raise NotADirectoryError(f"Not a directory: {path}")
            entries: list[str] = []
            for p in _walk_workspace(base, include_dirs=True):
                rel_posix = p.relative_to(workspace).as_posix()
                if pattern != "*" and not (
                    fnmatch.fnmatch(p.name, pattern) or fnmatch.fnmatch(rel_posix, pattern)
                ):
                    continue
                entries.append(rel_posix + ("/" if p.is_dir() else ""))
                if len(entries) >= 150:
                    break
            return {"files": entries, "count": len(entries)}

        await _run_with_events(
            params,
            "list_files",
            f"Listing {path}",
            None,
            lambda: asyncio.to_thread(_sync_list),
        )

    async def _grep_search_handler(params: FunctionCallParams) -> None:
        args = params.arguments
        query = str(args.get("query") or "")
        path = str(args.get("path") or ".")

        def _sync_grep():
            if not query:
                raise ValueError("Search query cannot be empty")
            base = resolve_workspace_path(workspace, path)
            regex = re.compile(query, re.IGNORECASE)
            matches: list[str] = []
            for fp in _walk_workspace(base, include_dirs=False):
                try:
                    if fp.stat().st_size > _MAX_GREP_FILE_BYTES:
                        continue
                    text = fp.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    continue
                rel_posix = fp.relative_to(workspace).as_posix()
                for idx, line in enumerate(text.splitlines(), 1):
                    if regex.search(line):
                        matches.append(f"{rel_posix}:{idx}: {line.strip()[:200]}")
                        if len(matches) >= 60:
                            return {"matches": matches, "truncated": True}
            return {"matches": matches, "truncated": False}

        await _run_with_events(
            params,
            "grep_search",
            f"Searching for {query}",
            None,
            lambda: asyncio.to_thread(_sync_grep),
        )

    async def _web_fetch_handler(params: FunctionCallParams) -> None:
        url = str(params.arguments.get("url") or "").strip()

        async def _work():
            if not url.startswith(("http://", "https://")):
                raise ValueError("URL must start with http:// or https://")
            async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
                resp = await client.get(url)
                resp.raise_for_status()
                ct = (resp.headers.get("content-type") or "").lower()
                text = _html_to_text(resp.text) if "html" in ct else resp.text
                return {"url": str(resp.url), "content": _truncate(text, _MAX_WEB_CHARS)}

        cue_web = "Checking that page now." if lang == "en" else "دارم صفحه رو بررسی می‌کنم."
        await _run_with_events(params, "web_fetch", f"Fetching {url}", cue_web, _work)

    tools: list[FunctionSchema] = [
        FunctionSchema(
            name="read_file",
            description="Read a text file in the project workspace (with optional 1-based line range).",
            properties={
                "path": {"type": "string", "description": "Path relative to workspace root."},
                "start_line": {"type": "integer", "description": "Optional 1-based start line."},
                "end_line": {"type": "integer", "description": "Optional 1-based inclusive end line."},
            },
            required=["path"],
            handler=_read_file_handler,
        ),
        FunctionSchema(
            name="write_file",
            description="Create or overwrite a file inside the project workspace.",
            properties={
                "path": {"type": "string", "description": "Target file path inside workspace."},
                "content": {"type": "string", "description": "Complete UTF-8 file contents."},
            },
            required=["path", "content"],
            handler=_write_file_handler,
        ),
        FunctionSchema(
            name="edit_file",
            description="Replace one exact substring inside an existing workspace file.",
            properties={
                "path": {"type": "string"},
                "target": {"type": "string", "description": "Exact existing snippet to replace."},
                "replacement": {"type": "string", "description": "Replacement snippet."},
            },
            required=["path", "target", "replacement"],
            handler=_edit_file_handler,
        ),
        FunctionSchema(
            name="list_files",
            description="List files and folders inside the workspace matching an optional glob pattern.",
            properties={
                "path": {"type": "string", "description": "Subdirectory path (default '.')."},
                "pattern": {"type": "string", "description": "Optional glob (default '*')."},
            },
            required=[],
            handler=_list_files_handler,
        ),
        FunctionSchema(
            name="grep_search",
            description="Search workspace files for a regex or literal string.",
            properties={
                "query": {"type": "string", "description": "Regex or substring to find."},
                "path": {"type": "string", "description": "Optional directory or file path (default '.')."},
            },
            required=["query"],
            handler=_grep_search_handler,
        ),
        FunctionSchema(
            name="web_fetch",
            description="Fetch and extract readable text from an HTTP/HTTPS URL.",
            properties={"url": {"type": "string"}},
            required=["url"],
            handler=_web_fetch_handler,
        ),
    ]

    if allow_shell:

        async def _run_command_handler(params: FunctionCallParams) -> None:
            command = str(params.arguments.get("command") or "").strip()
            reason = str(params.arguments.get("description") or "").strip()
            timeout = min(300.0, max(5.0, float(params.arguments.get("timeout") or 60.0)))

            async def _work():
                if not command:
                    raise ValueError("Command cannot be empty")
                if DENY_CMD_PATTERN.search(command):
                    raise PermissionError("Command blocked by harness safety policy")

                if require_approval and RISKY_CMD_PATTERN.search(command):
                    async def _notify(record: dict[str, Any]) -> None:
                        await _emit_ui(params, {"kind": "approval_request", "approval": record})

                    approved = await approval_manager.request_approval(
                        "run_command",
                        command,
                        reason or "Risky shell command requires user confirmation",
                        on_notify=_notify,
                    )
                    if not approved:
                        raise PermissionError("User denied or timed out approval for risky command")

                proc = await asyncio.create_subprocess_shell(
                    command,
                    cwd=str(workspace),
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                try:
                    out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
                except asyncio.TimeoutError:
                    proc.kill()
                    await proc.wait()
                    raise TimeoutError(f"Command timed out after {timeout}s")

                out = (out_b or b"").decode("utf-8", errors="replace")
                err = (err_b or b"").decode("utf-8", errors="replace")
                combined = out + (f"\n[stderr]\n{err}" if err.strip() else "")
                return {
                    "exit_code": proc.returncode,
                    "output": _truncate(combined.strip(), _MAX_CMD_OUTPUT),
                }

            cue_cmd = "Running that command now." if lang == "en" else "دارم دستور رو اجرا می‌کنم."
            await _run_with_events(
                params,
                "run_command",
                reason or f"Running: {command[:60]}",
                cue_cmd,
                _work,
            )

        tools.append(
            FunctionSchema(
                name="run_command",
                description="Run a shell command inside the project workspace (tests, git status, scripts).",
                properties={
                    "command": {"type": "string"},
                    "description": {"type": "string", "description": "Short reason for running the command."},
                    "timeout": {"type": "integer", "description": "Optional timeout in seconds (default 60)."},
                },
                required=["command"],
                handler=_run_command_handler,
            )
        )

    if memory_enabled:

        async def _remember_note_handler(params: FunctionCallParams) -> None:
            title = str(params.arguments.get("title") or "Note")
            content = str(params.arguments.get("content") or "")

            def _sync_remember():
                entry = store.append_note(title, content)
                return {"ok": True, "saved": entry}

            await _run_with_events(
                params,
                "remember_note",
                f"Saving memory: {title}",
                None,
                lambda: asyncio.to_thread(_sync_remember),
            )

        async def _recall_memory_handler(params: FunctionCallParams) -> None:
            query = str(params.arguments.get("query") or "").strip().lower()

            def _sync_recall():
                mem = store.read_memory()
                if not query:
                    return mem
                notes_lines = [
                    ln for ln in mem["notes"].splitlines() if query in ln.lower()
                ]
                return {
                    "instructions": mem["instructions"],
                    "matching_notes": "\n".join(notes_lines[:50]) or mem["notes"][:2000],
                }

            await _run_with_events(
                params,
                "recall_memory",
                "Recalling saved memory",
                None,
                lambda: asyncio.to_thread(_sync_recall),
            )

        tools.extend(
            [
                FunctionSchema(
                    name="remember_note",
                    description="Save a persistent note or preference across sessions.",
                    properties={
                        "title": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    required=["title", "content"],
                    handler=_remember_note_handler,
                ),
                FunctionSchema(
                    name="recall_memory",
                    description="Read saved persistent instructions and notes.",
                    properties={"query": {"type": "string", "description": "Optional filter keyword."}},
                    required=[],
                    handler=_recall_memory_handler,
                ),
            ]
        )

    mcp_list = (
        mcp_tools_override
        if mcp_tools_override is not None
        else await discover_mcp_tools(settings.get("mcp_servers") or [])
    )
    for spec in mcp_list:
        schema = spec.get("input_schema") or {}
        props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
        req = [str(r) for r in (schema.get("required") or [])]
        server_cfg = spec["server_cfg"]
        orig_name = spec["orig_name"]
        fn_name = spec["fn_name"]
        server_name = spec["server_name"]

        def _make_mcp_handler(cfg: dict[str, Any], orig: str, fn: str, srv: str):
            async def _handler(params: FunctionCallParams) -> None:
                async def _work():
                    out = await call_mcp_tool(cfg, orig, dict(params.arguments or {}))
                    return {"server": srv, "tool": orig, "output": out}

                cue_mcp = "Searching for that now." if lang == "en" else "دارم جستجو می‌کنم."
                await _run_with_events(
                    params,
                    fn,
                    f"MCP {srv}/{orig}",
                    cue_mcp,
                    _work,
                )

            return _handler

        tools.append(
            FunctionSchema(
                name=fn_name,
                description=str(spec.get("description") or f"MCP tool {orig_name} from {server_name}"),
                properties=props,
                required=req,
                handler=_make_mcp_handler(server_cfg, orig_name, fn_name, server_name),
            )
        )

    logger.debug(f"Built {len(tools)} harness tools (shell={allow_shell}, memory={memory_enabled}, mcp={len(mcp_list)})")
    return tools
