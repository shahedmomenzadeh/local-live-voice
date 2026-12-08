"""Async MCP (Model Context Protocol) client for HTTP and stdio servers."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import time
from typing import Any

import httpx
from loguru import logger

_MAX_MCP_TEXT = 12_000


def sanitize_fn_part(text: str) -> str:
    """Normalize a server or tool name into a valid OpenAI function name segment."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "_", (text or "").strip())
    return cleaned.strip("_") or "tool"


def parse_mcp_response(raw: str) -> dict[str, Any]:
    """Parse either a plain JSON-RPC body or SSE `data:` response."""
    raw = (raw or "").strip()
    if not raw:
        return {}
    if raw.startswith("{"):
        return json.loads(raw)

    last_json: dict[str, Any] | None = None
    for line in raw.splitlines():
        line = line.strip()
        if line.startswith("data:"):
            payload = line[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                parsed = json.loads(payload)
                if isinstance(parsed, dict):
                    last_json = parsed
                    if "id" in parsed or "result" in parsed or "error" in parsed:
                        return parsed
            except json.JSONDecodeError:
                continue
    if last_json is not None:
        return last_json
    raise RuntimeError(f"Unexpected MCP response: {raw[:200]}")


def unwrap_mcp_result(resp: dict[str, Any] | None) -> str:
    """Extract clean text content from an MCP tools/call JSON-RPC response."""
    if not resp:
        return ""
    if resp.get("error"):
        err = resp["error"]
        msg = err.get("message") if isinstance(err, dict) else str(err)
        raise RuntimeError(msg or "MCP tool error")

    result = resp.get("result") or {}
    chunks = [
        str(block.get("text", ""))
        for block in (result.get("content") or [])
        if isinstance(block, dict) and block.get("type") == "text"
    ]
    text = "\n".join(c for c in chunks if c).strip()
    if not text:
        sc = result.get("structuredContent")
        if isinstance(sc, dict):
            if set(sc.keys()) == {"result"} and isinstance(sc.get("result"), str):
                text = sc["result"].strip()
            else:
                text = json.dumps(sc, ensure_ascii=False, indent=2)
        elif result:
            text = json.dumps(result, ensure_ascii=False)

    if len(text) > _MAX_MCP_TEXT:
        return text[:_MAX_MCP_TEXT] + f"\n... [truncated {len(text) - _MAX_MCP_TEXT} chars]"
    return text


async def _http_mcp_post(
    client: httpx.AsyncClient,
    url: str,
    payload: dict[str, Any],
    *,
    session_id: str | None = None,
    extra_headers: dict[str, str] | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    if extra_headers:
        for k, v in extra_headers.items():
            if k and v is not None:
                headers[str(k)] = str(v)
    if session_id:
        headers["Mcp-Session-Id"] = session_id

    resp = await client.post(url, json=payload, headers=headers)
    resp.raise_for_status()
    new_sid = resp.headers.get("Mcp-Session-Id") or resp.headers.get("mcp-session-id") or session_id
    body = resp.text.strip()
    return (parse_mcp_response(body) if body else None), new_sid


async def _http_mcp_exchange(
    server_cfg: dict[str, Any],
    method: str,
    params: dict[str, Any],
    *,
    timeout: float = 20.0,
) -> dict[str, Any] | None:
    url = str(server_cfg.get("url") or server_cfg.get("serverUrl") or "").strip()
    if not url:
        raise ValueError("HTTP MCP server is missing a URL")
    extra_headers = server_cfg.get("headers") if isinstance(server_cfg.get("headers"), dict) else None

    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
        _, sid = await _http_mcp_post(
            client,
            url,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "persian-live-voice", "version": "1.0"},
                },
            },
            extra_headers=extra_headers,
        )
        try:
            await _http_mcp_post(
                client,
                url,
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                session_id=sid,
                extra_headers=extra_headers,
            )
        except Exception:
            # Some minimal MCP servers don't require or accept the notification body.
            pass
        resp, _ = await _http_mcp_post(
            client,
            url,
            {"jsonrpc": "2.0", "id": 2, "method": method, "params": params},
            session_id=sid,
            extra_headers=extra_headers,
        )
        return resp


async def _stdio_mcp_exchange(
    server_cfg: dict[str, Any],
    method: str,
    params: dict[str, Any],
    *,
    timeout: float = 20.0,
) -> dict[str, Any] | None:
    command = str(server_cfg.get("command") or "").strip()
    if not command:
        raise ValueError("Stdio MCP server is missing a command")

    args = [str(a) for a in (server_cfg.get("args") or [])]
    extra_env = {str(k): str(v) for k, v in (server_cfg.get("env") or {}).items() if str(k).strip()}
    env = {**os.environ, **extra_env}

    proc = await asyncio.create_subprocess_exec(
        command,
        *args,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=env,
    )
    try:
        assert proc.stdin and proc.stdout
        requests = [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "persian-live-voice", "version": "1.0"},
                },
            },
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": method, "params": params},
        ]
        for req in requests:
            proc.stdin.write((json.dumps(req) + "\n").encode("utf-8"))
        await proc.stdin.drain()
        proc.stdin.close()

        async def _read_target() -> dict[str, Any] | None:
            assert proc.stdout
            while True:
                raw_line = await proc.stdout.readline()
                if not raw_line:
                    return None
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict) and obj.get("id") == 2:
                    return obj

        result = await asyncio.wait_for(_read_target(), timeout=timeout)
        if result is None:
            stderr_bytes = await asyncio.wait_for(proc.stderr.read(), timeout=2.0) if proc.stderr else b""
            err_msg = stderr_bytes.decode("utf-8", errors="replace").strip()
            if err_msg:
                raise RuntimeError(err_msg[:300])
        return result
    finally:
        if proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()


async def _mcp_exchange(
    server_cfg: dict[str, Any],
    method: str,
    params: dict[str, Any],
    *,
    timeout: float = 20.0,
) -> dict[str, Any] | None:
    transport = str(server_cfg.get("transport") or "http").strip().lower()
    if transport == "stdio" or (not server_cfg.get("url") and server_cfg.get("command")):
        return await _stdio_mcp_exchange(server_cfg, method, params, timeout=timeout)
    return await _http_mcp_exchange(server_cfg, method, params, timeout=timeout)


class MCPClientManager:
    """High-level async helper for testing, discovering, calling, and syncing MCP tools."""

    async def test_server(self, server_cfg: dict[str, Any], *, timeout: float = 12.0) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            resp = await _mcp_exchange(server_cfg, "tools/list", {}, timeout=timeout)
            if resp and resp.get("error"):
                err = resp["error"]
                raise RuntimeError(err.get("message") if isinstance(err, dict) else str(err))
            raw_tools = ((resp or {}).get("result") or {}).get("tools") or []
            tools = [
                {
                    "name": t.get("name", ""),
                    "description": t.get("description", ""),
                    "inputSchema": t.get("inputSchema") or {"type": "object", "properties": {}},
                }
                for t in raw_tools
                if isinstance(t, dict) and t.get("name")
            ]
            return {
                "ok": True,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "tools": tools,
                "error": "",
            }
        except Exception as exc:
            return {
                "ok": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "tools": [],
                "error": str(exc),
            }

    async def discover_tools(
        self,
        servers: list[dict[str, Any]],
        *,
        timeout: float = 10.0,
    ) -> list[dict[str, Any]]:
        discovered: list[dict[str, Any]] = []
        seen_names: set[str] = set()
        for srv in servers:
            if not srv.get("enabled", True):
                continue
            srv_name = str(srv.get("name") or srv.get("id") or "mcp")
            res = await self.test_server(srv, timeout=timeout)
            if not res["ok"]:
                logger.warning(f"MCP discovery skipped for {srv_name}: {res['error']}")
                continue
            for tool in res["tools"]:
                orig_name = tool["name"]
                fn_name = f"mcp__{sanitize_fn_part(srv_name)}__{sanitize_fn_part(orig_name)}"
                if fn_name in seen_names:
                    fn_name = f"{fn_name}_{len(seen_names)}"
                seen_names.add(fn_name)
                schema = tool.get("inputSchema") or {"type": "object", "properties": {}}
                discovered.append(
                    {
                        "fn_name": fn_name,
                        "server_name": srv_name,
                        "orig_name": orig_name,
                        "description": tool.get("description") or f"MCP tool {orig_name} ({srv_name})",
                        "input_schema": schema,
                        "server_cfg": srv,
                    }
                )
        return discovered

    async def call_tool(
        self,
        server_cfg: dict[str, Any],
        orig_name: str,
        arguments: dict[str, Any],
        *,
        timeout: float = 30.0,
    ) -> str:
        resp = await _mcp_exchange(
            server_cfg,
            "tools/call",
            {"name": orig_name, "arguments": arguments or {}},
            timeout=timeout,
        )
        return unwrap_mcp_result(resp)


_SHARED_MCP_MANAGER = MCPClientManager()


async def test_mcp_server(server_cfg: dict[str, Any], timeout: float = 12.0) -> dict[str, Any]:
    return await _SHARED_MCP_MANAGER.test_server(server_cfg, timeout=timeout)


async def discover_mcp_tools(servers: list[dict[str, Any]], timeout: float = 10.0) -> list[dict[str, Any]]:
    return await _SHARED_MCP_MANAGER.discover_tools(servers, timeout=timeout)


async def call_mcp_tool(
    server_cfg: dict[str, Any],
    orig_name: str,
    arguments: dict[str, Any],
    timeout: float = 30.0,
) -> str:
    return await _SHARED_MCP_MANAGER.call_tool(server_cfg, orig_name, arguments, timeout=timeout)


async def sync_mcp_server_to_agy(server_cfg: dict[str, Any], *, timeout: float = 15.0) -> dict[str, Any]:
    """Register an HTTP or stdio MCP server into the local `agy` CLI configuration."""
    binary = shutil.which("agy") or (
        "/root/.local/bin/agy" if os.path.isfile("/root/.local/bin/agy") else ""
    )
    if not binary:
        return {"ok": False, "error": "agy binary not found on PATH"}

    name = sanitize_fn_part(str(server_cfg.get("name") or "mcp-server"))
    transport = str(server_cfg.get("transport") or "http").strip().lower()

    # `agy mcp add` requires all flags BEFORE `<name>`.
    cmd: list[str] = [binary, "mcp", "add"]

    if transport == "stdio":
        command = str(server_cfg.get("command") or "").strip()
        if not command:
            return {"ok": False, "error": "Stdio MCP server missing command"}
        cmd.extend(["--type", "stdio"])
        for k, v in (server_cfg.get("env") or {}).items():
            if str(k).strip():
                cmd.extend(["--env", f"{k}={v}"])
        cmd.append(name)
        cmd.append("--")
        cmd.append(command)
        cmd.extend(str(a) for a in (server_cfg.get("args") or []))
    else:
        url = str(server_cfg.get("url") or "").strip()
        if not url:
            return {"ok": False, "error": "HTTP MCP server missing URL"}
        cmd.extend(["--type", "http"])
        for k, v in (server_cfg.get("headers") or {}).items():
            if str(k).strip():
                cmd.extend(["--header", f"{k}: {v}"])
        cmd.extend([name, url])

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
        return {"ok": False, "error": f"`agy mcp add` timed out after {timeout}s"}

    out = (out_b or b"").decode("utf-8", errors="replace").strip()
    err = (err_b or b"").decode("utf-8", errors="replace").strip()
    ok = proc.returncode == 0
    return {
        "ok": ok,
        "name": name,
        "output": out or err,
        "error": "" if ok else (err or out or f"exit code {proc.returncode}"),
    }
