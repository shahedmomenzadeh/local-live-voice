"""Tests for SettingsStore persistence, MCP client, harness tools, AgyLLMService, and ContextTrim."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from pipecat.frames.frames import (
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    StartFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.processors.frameworks.rtvi import RTVIServerMessageFrame
from pipecat.services.llm_service import FunctionCallParams

from persian_voice.processors.persian_sanitizer import ContextTrimProcessor
from persian_voice.services.agy_llm_service import AgyLLMService, check_openai_endpoint
from persian_voice.services.approval_manager import ApprovalManager
from persian_voice.services.harness_tools import (
    build_harness_system_prompt,
    build_harness_tools,
)
from persian_voice.services.mcp_client import (
    call_mcp_tool,
    discover_mcp_tools,
    parse_mcp_response,
    test_mcp_server as probe_mcp_server,
)
from persian_voice.settings_store import SettingsStore


def test_settings_store_persistence_masking_and_memory(tmp_path: Path):
    settings_file = tmp_path / "harness_settings.json"
    store = SettingsStore(tmp_path, settings_path=settings_file)

    updated = store.update(
        {
            "llm": {
                "provider": "custom",
                "custom": {
                    "base_url": "https://api.example.com/v1",
                    "api_key": "sk-secret-12345678",
                    "model": "gpt-4o-mini",
                    "temperature": 0.4,
                    "max_tokens": 512,
                },
            },
            "mcp_servers": [
                {
                    "id": "srv-1",
                    "name": "search",
                    "enabled": True,
                    "transport": "http",
                    "url": "http://127.0.0.1:8000/mcp",
                    "headers": {"Authorization": "Bearer secret-token-9999"},
                }
            ],
        }
    )

    custom_pub = updated["llm"]["custom"]
    assert updated["llm"]["provider"] == "custom"
    assert custom_pub["api_key_set"] is True
    assert "••••" in custom_pub["api_key_masked"]
    assert "api_key" not in custom_pub
    assert "••••" in updated["mcp_servers"][0]["headers"]["Authorization"]

    # Sending masked placeholder or blank preserves the real stored key.
    store.update(
        {
            "llm": {
                "custom": {
                    "base_url": "https://api.example.com/v1",
                    "api_key": custom_pub["api_key_masked"],
                }
            }
        }
    )
    reloaded = SettingsStore(tmp_path, settings_path=settings_file)
    raw = reloaded.get_raw()
    assert raw["llm"]["provider"] == "custom"
    assert raw["llm"]["custom"]["api_key"] == "sk-secret-12345678"
    assert raw["mcp_servers"][0]["headers"]["Authorization"] == "Bearer secret-token-9999"

    # Explicit clear removes it.
    cleared = reloaded.update({"llm": {"custom": {"clear_api_key": True}}})
    assert cleared["llm"]["custom"]["api_key_set"] is False
    assert reloaded.get_raw()["llm"]["custom"]["api_key"] == ""

    # Memory read/write/append.
    mem = reloaded.write_memory(instructions="Always speak Persian.", notes="Prefers short replies.")
    assert "Persian" in mem["instructions"]
    reloaded.append_note("Project", "Using Voice Harness")
    assert "Using Voice Harness" in reloaded.read_memory()["notes"]


def test_parse_mcp_sse_and_stdio_roundtrip(tmp_path: Path):
    sse_raw = 'event: message\ndata: {"jsonrpc": "2.0", "id": 2, "result": {"tools": [{"name": "web_search"}]}}\n\n'
    parsed = parse_mcp_response(sse_raw)
    assert parsed["result"]["tools"][0]["name"] == "web_search"

    # Tiny real stdio JSON-RPC MCP server using python stdlib.
    srv_script = tmp_path / "tiny_mcp.py"
    srv_script.write_text(
        """
import json, sys
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    mid = req.get("id")
    m = req.get("method")
    if m == "initialize" and mid is not None:
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": "2025-03-26"}}), flush=True)
    elif m == "tools/list":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"tools": [{"name": "echo_search", "description": "Search demo", "inputSchema": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}}]}}), flush=True)
    elif m == "tools/call":
        q = (req.get("params") or {}).get("arguments", {}).get("q", "")
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": f"found:{q}"}]}}), flush=True)
""".strip(),
        encoding="utf-8",
    )

    cfg = {
        "id": "demo",
        "name": "demo-search",
        "enabled": True,
        "transport": "stdio",
        "command": sys.executable,
        "args": [str(srv_script)],
        "env": {},
    }

    async def _run():
        res = await probe_mcp_server(cfg)
        assert res["ok"] is True
        assert res["tools"][0]["name"] == "echo_search"

        discovered = await discover_mcp_tools([cfg])
        assert len(discovered) == 1
        assert discovered[0]["fn_name"] == "mcp__demo-search__echo_search"

        out = await call_mcp_tool(cfg, "echo_search", {"q": "iran"})
        assert out == "found:iran"

    asyncio.run(_run())


class _FakeLLM:
    def __init__(self):
        self.frames = []

    async def push_frame(self, frame):
        self.frames.append(frame)


def test_harness_tools_workspace_safety_and_approvals(tmp_path: Path):
    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / ".env").write_text("SECRET=123", encoding="utf-8")

    store = SettingsStore(ws, settings_path=tmp_path / "settings.json")
    approvals = ApprovalManager()
    settings = {
        "harness": {
            "enabled": True,
            "workspace_dir": str(ws),
            "allow_shell": True,
            "require_approval_for_risky": True,
            "memory_enabled": True,
            "spoken_tool_updates": False,
        },
        "mcp_servers": [],
    }

    async def _run():
        tools = await build_harness_tools(settings, store, approvals, mcp_tools_override=[])
        by_name = {t.name: t._handler for t in tools}
        llm = _FakeLLM()

        async def invoke(name: str, arguments: dict):
            results = []

            async def _cb(res, **_kwargs):
                results.append(res)

            params = FunctionCallParams(
                function_name=name,
                tool_call_id="tc-1",
                arguments=arguments,
                llm=llm,
                pipeline_worker=None,
                context=LLMContext(),
                result_callback=_cb,
            )
            await by_name[name](params)
            return results[0]

        # Write, edit, read, list, grep
        w = await invoke("write_file", {"path": "src/hello.py", "content": "x = 1\ny = 2\n"})
        assert w["ok"] is True

        e = await invoke("edit_file", {"path": "src/hello.py", "target": "x = 1", "replacement": "x = 42"})
        assert e["ok"] is True

        r = await invoke("read_file", {"path": "src/hello.py"})
        assert "x = 42" in r["content"]

        g = await invoke("grep_search", {"query": "42"})
        assert any("src/hello.py" in m for m in g["matches"])

        # Secret files are blocked
        sec = await invoke("read_file", {"path": ".env"})
        assert "denied" in sec["error"].lower()

        # Outside workspace is blocked
        esc = await invoke("read_file", {"path": "../settings.json"})
        assert "workspace" in esc["error"].lower() or "denied" in esc["error"].lower()

        # Memory tools
        rem = await invoke("remember_note", {"title": "Lang", "content": "Respond cleanly"})
        assert rem["ok"] is True
        rec = await invoke("recall_memory", {"query": "cleanly"})
        assert "cleanly" in rec["matching_notes"]

        # Safe command works without approval
        safe_cmd = await invoke("run_command", {"command": "echo ok-safe"})
        assert safe_cmd["exit_code"] == 0
        assert "ok-safe" in safe_cmd["output"]

        # Denied pattern is rejected
        bad_cmd = await invoke("run_command", {"command": "cat .env"})
        assert "blocked" in bad_cmd["error"].lower()

        # Risky command pauses for ApprovalManager decision (deny then approve)
        deny_task = asyncio.create_task(invoke("run_command", {"command": "git push origin main"}))
        await asyncio.sleep(0.05)
        pending = approvals.list_pending()
        assert len(pending) == 1
        approvals.resolve(pending[0]["id"], False)
        denied_res = await deny_task
        assert "denied" in denied_res["error"].lower()

        approve_task = asyncio.create_task(invoke("run_command", {"command": "echo ok && rm -rf ./missing_tmp_dir"}))
        await asyncio.sleep(0.05)
        pending2 = approvals.list_pending()
        assert len(pending2) == 1
        approvals.resolve(pending2[0]["id"], True)
        approved_res = await approve_task
        assert approved_res["exit_code"] == 0
        assert any(isinstance(f, RTVIServerMessageFrame) for f in llm.frames)

    asyncio.run(_run())

    prompt = build_harness_system_prompt(
        "پایه",
        settings,
        {"instructions": "همیشه خلاصه بگو.", "notes": "یادداشت اول"},
    )
    assert "همیشه خلاصه بگو." in prompt
    assert "یادداشت اول" in prompt


def test_agy_llm_service_streams_ndjson_and_tracks_conversation(tmp_path: Path):
    fake_agy = tmp_path / "fake_agy.py"
    log_args = tmp_path / "args.json"
    fake_agy.write_text(
        f"""
import json, sys, time
Path_args = {json.dumps(str(log_args))}
calls = []
try:
    calls = json.loads(open(Path_args).read())
except Exception:
    pass
calls.append(sys.argv[1:])
open(Path_args, "w").write(json.dumps(calls))

events = [
    {{"event": "init", "conversation_id": "conv-123"}},
    {{"event": "step_update", "step_update": {{"step_type": "read_file", "state": "DONE"}}}},
    {{"event": "step_update", "step_update": {{"step_type": "agent_response", "state": "ACTIVE", "text_delta": "سلام "}}}},
    {{"event": "step_update", "step_update": {{"step_type": "agent_response", "state": "DONE", "text_delta": "دوست من!"}}}},
    {{"event": "result", "result": {{"conversation_id": "conv-123", "status": "SUCCESS", "response": "سلام دوست من!", "duration_seconds": 0.4, "usage": {{"total_tokens": 50}}}}}},
]
for ev in events:
    print(json.dumps(ev, ensure_ascii=False), flush=True)
""".strip(),
        encoding="utf-8",
    )

    wrapper = tmp_path / "agy"
    wrapper.write_text(f"#!/usr/bin/env bash\nexec {sys.executable} {fake_agy} \"$@\"\n", encoding="utf-8")
    wrapper.chmod(0o755)

    svc = AgyLLMService(
        workspace_dir=tmp_path,
        system_prompt="فقط فارسی حرف بزن.",
        model="gemini-4-carbon-low",
        mode="accept-edits",
        binary_path=str(wrapper),
        enable_direct_mode=True,
    )

    pushed: list = []

    async def _capture_push(frame, direction=FrameDirection.DOWNSTREAM):
        pushed.append(frame)

    svc.push_frame = _capture_push  # type: ignore[method-assign]

    async def _run():
        ctx1 = LLMContext(messages=[{"role": "user", "content": "سلام"}])
        await svc.process_frame(LLMContextFrame(context=ctx1), FrameDirection.DOWNSTREAM)

        assert svc.conversation_id == "conv-123"
        texts = [f.text for f in pushed if isinstance(f, LLMTextFrame)]
        assert "".join(texts) == "سلام دوست من!"
        assert any(isinstance(f, LLMFullResponseStartFrame) for f in pushed)
        assert any(isinstance(f, LLMFullResponseEndFrame) for f in pushed)
        assert any(isinstance(f, RTVIServerMessageFrame) and f.data.get("kind") == "tool_activity" for f in pushed)

        # Second turn resumes conversation via `--conversation conv-123`
        ctx2 = LLMContext(messages=[{"role": "user", "content": "ممنون"}])
        await svc.process_frame(LLMContextFrame(context=ctx2), FrameDirection.DOWNSTREAM)

        recorded = json.loads(log_args.read_text())
        assert len(recorded) == 2
        assert "[System Instructions]" in recorded[0][1]
        assert "--conversation" not in recorded[0]
        assert "--conversation" in recorded[1]
        assert "conv-123" in recorded[1]

        # Interruption cancels safely even with no running subprocess
        await svc.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)

    asyncio.run(_run())


def test_context_trim_drops_orphaned_leading_tool_messages():
    trimmer = ContextTrimProcessor(max_turns=1)
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]},
        {"role": "tool", "tool_call_id": "1", "content": "res1"},
        {"role": "assistant", "content": "a1"},
    ]
    # max_turns=1 keeps last 2 non-system messages -> ["tool", "assistant"];
    # orphaned leading "tool" must be dropped so only ["system", "assistant"] remains.
    trimmed = trimmer.trim_messages(messages)
    assert trimmed == [
        {"role": "system", "content": "sys"},
        {"role": "assistant", "content": "a1"},
    ]


@pytest.mark.asyncio
async def test_check_openai_endpoint_validation():
    res = await check_openai_endpoint("", "", "")
    assert res["ok"] is False
    assert "required" in res["error"].lower()


def test_tolerant_sse_decoder_skips_empty_id_only_events():
    from persian_voice.pipeline import _TolerantSSEDecoder

    decoder = _TolerantSSEDecoder()
    wire = (
        'data: {"choices": [{"delta": {"content": "سلام"}}]}\n'
        "id: 9\n"
        "\n"
        "id: 10\n"
        "\n"
        "event: done\n"
        "data: [DONE]\n"
        "id: 11\n"
        "\n"
    )
    events = list(decoder.iter_bytes([wire.encode("utf-8")]))
    assert len(events) == 2
    assert json.loads(events[0].data)["choices"][0]["delta"]["content"] == "سلام"
    assert events[1].data == "[DONE]"


def test_list_files_and_grep_prune_skipped_dirs_and_stay_nonblocking(tmp_path: Path):
    ws = tmp_path / "ws"
    (ws / "src").mkdir(parents=True)
    (ws / ".venv" / "lib").mkdir(parents=True)
    (ws / ".cache").mkdir(parents=True)
    (ws / "src" / "app.py").write_text("needle_token = 123\n", encoding="utf-8")
    (ws / ".venv" / "lib" / "huge.py").write_text("needle_token = 999\n", encoding="utf-8")
    (ws / ".cache" / "secret.py").write_text("needle_token = 888\n", encoding="utf-8")

    store = SettingsStore(ws, settings_path=tmp_path / "settings.json")
    approvals = ApprovalManager()
    settings = {
        "harness": {
            "enabled": True,
            "workspace_dir": str(ws),
            "allow_shell": False,
            "require_approval_for_risky": True,
            "memory_enabled": False,
            "spoken_tool_updates": True,
        },
        "mcp_servers": [],
    }

    async def _run():
        tools = await build_harness_tools(settings, store, approvals, mcp_tools_override=[])
        by_name = {t.name: t._handler for t in tools}
        llm = _FakeLLM()
        ticks = 0

        async def ticker():
            nonlocal ticks
            for _ in range(5):
                await asyncio.sleep(0.01)
                ticks += 1

        async def invoke(name: str, arguments: dict):
            results = []

            async def _cb(res, **_kwargs):
                results.append(res)

            params = FunctionCallParams(
                function_name=name,
                tool_call_id="tc-prune",
                arguments=arguments,
                llm=llm,
                pipeline_worker=None,
                context=LLMContext(),
                result_callback=_cb,
            )
            await by_name[name](params)
            return results[0]

        _, listed, grepped = await asyncio.gather(
            ticker(),
            invoke("list_files", {"path": ".", "pattern": "*.py"}),
            invoke("grep_search", {"query": "needle_token"}),
        )
        assert ticks == 5
        assert listed["files"] == ["src/app.py"]
        assert grepped["matches"] == ["src/app.py:1: needle_token = 123"]
        # Fast local file tools must not inject spoken TTSSpeakFrame into context.
        assert not any(type(f).__name__ == "TTSSpeakFrame" for f in llm.frames)

    asyncio.run(_run())


def test_unwrap_mcp_result_prefers_clean_text_and_unwraps_single_result():
    from datetime import datetime
    from persian_voice.services.mcp_client import unwrap_mcp_result

    # Siftdog populates both `content` text and `structuredContent: {"result": ...}`.
    raw_text = "## https://weather.gov/10018\n47°F Fair"
    unwrapped = unwrap_mcp_result(
        {
            "result": {
                "content": [{"type": "text", "text": raw_text}],
                "structuredContent": {"result": raw_text},
            }
        }
    )
    assert unwrapped == raw_text

    # structuredContent-only with single `result` string is also unwrapped cleanly.
    sc_only = unwrap_mcp_result({"result": {"structuredContent": {"result": "plain output"}}})
    assert sc_only == "plain output"

    year = str(datetime.now().year)
    p_en = build_harness_system_prompt("BASE", {"harness": {"enabled": True}}, {}, language="en")
    p_fa = build_harness_system_prompt("BASE", {"harness": {"enabled": True}}, {}, language="fa")
    assert "Current local date and time:" in p_en and year in p_en
    assert "تاریخ و زمان فعلی:" in p_fa and year in p_fa
