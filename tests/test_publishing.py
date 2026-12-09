"""Tests for publishing features: setup wizard, ModelManager, Claude/Codex CLIs, and Siftdog defaults."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient
from pipecat.frames.frames import (
    LLMContextFrame,
    LLMTextFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.processors.frameworks.rtvi import RTVIServerMessageFrame

from persian_voice.config import PipelineConfig
from persian_voice.pipeline import create_llm_service, prepare_session_tools
from persian_voice.server import create_app
from persian_voice.services.agy_llm_service import (
    ClaudeCodeLLMService,
    CodexLLMService,
    check_claude_status,
    check_codex_status,
)
from persian_voice.services.model_manager import (
    ASR_CATALOG,
    ModelManager,
    has_any_installed_models,
    is_asr_model_installed,
    is_tts_model_installed,
)
from persian_voice.services.tts_engines import TTS_CATALOG, TTSRegistry
from persian_voice.settings_store import SettingsStore


class _FakeStreamReader:
    def __init__(self, lines: list[bytes], err: bytes = b""):
        self._lines = list(lines)
        self._err = err

    async def readline(self) -> bytes:
        if self._lines:
            return self._lines.pop(0)
        return b""

    async def read(self) -> bytes:
        return self._err


class _FakeProc:
    def __init__(self, lines: list[bytes], rc: int = 0, err: bytes = b""):
        self.stdout = _FakeStreamReader(lines)
        self.stderr = _FakeStreamReader([], err=err)
        self.returncode: int | None = None
        self._final_rc = rc

    async def wait(self) -> int:
        self.returncode = self._final_rc
        return self._final_rc

    def terminate(self) -> None:
        self.returncode = -15

    def kill(self) -> None:
        self.returncode = -9


def test_catalog_has_model_cards_and_install_detection(tmp_path: Path):
    for spec in ASR_CATALOG:
        assert spec.model_card_url.startswith("https://huggingface.co/")
        assert spec.size_label
        assert is_asr_model_installed(tmp_path, spec.id) is False

    for spec in TTS_CATALOG:
        assert spec.model_card_url.startswith("https://huggingface.co/")
        assert spec.size_label
        assert is_tts_model_installed(tmp_path, spec.id) is False

    assert has_any_installed_models(tmp_path) is False

    # Populate Shenava ASR + Tiny-Ava TTS files
    shenava_dir = tmp_path / "models" / "asr" / "shenava-rizeh-v1.6"
    shenava_dir.mkdir(parents=True)
    for rel in ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"):
        (shenava_dir / rel).write_bytes(b"weights")
    assert is_asr_model_installed(tmp_path, "shenava-rizeh-v1.6") is True

    tiny_ava_onnx = tmp_path / "models" / "tts" / "tiny-ava" / "onnx" / "tiny-ava-v2.onnx"
    tiny_ava_onnx.parent.mkdir(parents=True)
    tiny_ava_onnx.write_bytes(b"onnx")
    assert is_tts_model_installed(tmp_path, "tiny-ava") is True
    assert has_any_installed_models(tmp_path) is True


def test_model_manager_background_download_lifecycle(tmp_path: Path):
    mgr = ModelManager(tmp_path)

    with (
        patch("persian_voice.services.model_manager.download_asr_model") as mock_asr,
        patch("persian_voice.services.model_manager.download_tts_model") as mock_tts,
    ):
        mgr.start_downloads(["shenava-rizeh-v1.6"], ["gooya-v2"], generate_samples=False)
        deadline = time.time() + 5.0
        while time.time() < deadline:
            st = mgr.get_status()
            if not st["any_downloading"]:
                break
            time.sleep(0.05)

    mock_asr.assert_called_once()
    mock_tts.assert_called_once()
    final_status = mgr.get_status()
    assert final_status["any_downloading"] is False
    shenava_state = next(x for x in final_status["asr"] if x["id"] == "shenava-rizeh-v1.6")
    gooya_state = next(x for x in final_status["tts"] if x["id"] == "gooya-v2")
    assert shenava_state["download"]["state"] == "ready"
    assert shenava_state["download"]["percent"] == 100
    assert gooya_state["download"]["state"] == "ready"
    assert gooya_state["download"]["percent"] == 100


def test_settings_store_defaults_siftdog_and_cli_providers(tmp_path: Path):
    store = SettingsStore(tmp_path, settings_path=tmp_path / "settings.json")
    raw = store.get_raw()
    assert raw["setup_completed"] is False
    assert any(
        s["name"] == "siftdog" and s["enabled"] is True for s in raw["mcp_servers"]
    )

    updated = store.update(
        {
            "setup_completed": True,
            "llm": {
                "provider": "claude",
                "claude": {"model": "sonnet", "permission_mode": "plan", "max_turns": 4},
                "codex": {"model": "gpt-5-codex", "sandbox": "read-only"},
            },
        }
    )
    assert updated["setup_completed"] is True
    assert updated["llm"]["provider"] == "claude"
    assert updated["llm"]["claude"]["model"] == "sonnet"
    assert updated["llm"]["codex"]["sandbox"] == "read-only"

    reloaded = SettingsStore(tmp_path, settings_path=tmp_path / "settings.json")
    assert reloaded.get_raw()["llm"]["provider"] == "claude"
    assert reloaded.get_raw()["llm"]["codex"]["model"] == "gpt-5-codex"


def test_claude_and_codex_command_builders(tmp_path: Path):
    claude = ClaudeCodeLLMService(
        workspace_dir=tmp_path,
        system_prompt="Speak briefly.",
        model="sonnet",
        permission_mode="acceptEdits",
        max_turns=6,
        binary_path="/usr/bin/claude",
    )
    cmd1 = claude._build_command("Hello Claude")
    assert cmd1[:4] == ["/usr/bin/claude", "-p", "Hello Claude", "--output-format"]
    assert "--include-partial-messages" in cmd1
    assert "--append-system-prompt" in cmd1
    assert "--model" in cmd1 and "sonnet" in cmd1
    assert "--permission-mode" in cmd1 and "acceptEdits" in cmd1
    assert "--max-turns" in cmd1 and "6" in cmd1

    claude._session_id = "sess-abc"
    cmd2 = claude._build_command("Follow up")
    assert "--resume" in cmd2 and "sess-abc" in cmd2
    assert "--append-system-prompt" not in cmd2

    codex = CodexLLMService(
        workspace_dir=tmp_path,
        system_prompt="Be concise.",
        model="gpt-5-codex",
        sandbox="workspace-write",
        binary_path="/usr/bin/codex",
    )
    cx1 = codex._build_command("Inspect files")
    assert cx1[:3] == ["/usr/bin/codex", "exec", "--json"]
    assert "-a" in cx1 and "never" in cx1
    assert "--sandbox" in cx1 and "workspace-write" in cx1
    assert "--model" in cx1 and "gpt-5-codex" in cx1
    assert "[System Instructions]\nBe concise." in cx1[-1]

    codex._session_id = "thr-123"
    cx2 = codex._build_command("Next question")
    assert cx2[:5] == ["/usr/bin/codex", "exec", "resume", "thr-123", "--json"]
    assert "--sandbox" not in cx2
    assert cx2[-1] == "Next question"


@pytest.mark.asyncio
async def test_claude_and_codex_stream_parsing_and_auth_checks(tmp_path: Path, monkeypatch):
    # Auth check when binaries are missing
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with patch("persian_voice.services.agy_llm_service.resolve_claude_binary", return_value=""):
        res_cl = await check_claude_status()
        assert res_cl["installed"] is False
        assert res_cl["authenticated"] is False

    with patch("persian_voice.services.agy_llm_service.resolve_codex_binary", return_value=""):
        res_cx = await check_codex_status()
        assert res_cx["installed"] is False
        assert res_cx["authenticated"] is False

    # Docker container hint appears clearly when CLI binaries are missing in container
    with (
        patch("persian_voice.services.agy_llm_service.is_running_in_container", return_value=True),
        patch("persian_voice.services.agy_llm_service.resolve_claude_binary", return_value=""),
    ):
        res_docker = await check_claude_status()
        assert res_docker["running_in_docker"] is True
        assert "docker" in res_docker["error"].lower()

    # Claude streaming NDJSON
    claude = ClaudeCodeLLMService(
        workspace_dir=tmp_path,
        system_prompt="Prompt",
        binary_path="/usr/bin/claude",
        enable_direct_mode=True,
    )
    pushed_cl: list = []

    async def _capture_cl(frame, direction=FrameDirection.DOWNSTREAM):
        pushed_cl.append(frame)

    claude.push_frame = _capture_cl  # type: ignore[method-assign]

    fake_cl_proc = _FakeProc(
        [
            json.dumps({"type": "system", "subtype": "init", "session_id": "cl-99"}).encode() + b"\n",
            json.dumps(
                {
                    "type": "stream_event",
                    "event": {
                        "type": "content_block_delta",
                        "delta": {"type": "text_delta", "text": "Hello "},
                    },
                }
            ).encode()
            + b"\n",
            json.dumps(
                {
                    "type": "assistant",
                    "message": {
                        "content": [{"type": "tool_use", "name": "Read", "id": "tu-1"}]
                    },
                }
            ).encode()
            + b"\n",
            json.dumps(
                {
                    "type": "result",
                    "session_id": "cl-99",
                    "duration_ms": 420,
                    "is_error": False,
                    "result": "Hello world",
                }
            ).encode()
            + b"\n",
        ]
    )
    with patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=fake_cl_proc)):
        ctx = LLMContext(messages=[{"role": "user", "content": "Hi"}])
        await claude.process_frame(LLMContextFrame(context=ctx), FrameDirection.DOWNSTREAM)

    assert claude.conversation_id == "cl-99"
    texts = [f.text for f in pushed_cl if isinstance(f, LLMTextFrame)]
    assert texts == ["Hello "]
    rtvi_events = [f.data for f in pushed_cl if isinstance(f, RTVIServerMessageFrame)]
    assert any(d.get("kind") == "tool_activity" and d.get("tool") == "Read" for d in rtvi_events)
    assert any(d.get("kind") == "cli_usage" and d.get("provider") == "claude" for d in rtvi_events)

    # Codex streaming JSONL
    codex = CodexLLMService(
        workspace_dir=tmp_path,
        system_prompt="Prompt",
        binary_path="/usr/bin/codex",
        enable_direct_mode=True,
    )
    pushed_cx: list = []

    async def _capture_cx(frame, direction=FrameDirection.DOWNSTREAM):
        pushed_cx.append(frame)

    codex.push_frame = _capture_cx  # type: ignore[method-assign]
    fake_cx_proc = _FakeProc(
        [
            json.dumps({"type": "thread.started", "thread_id": "cx-42"}).encode() + b"\n",
            json.dumps(
                {
                    "type": "item.started",
                    "item": {"id": "i1", "type": "command_execution", "command": "ls"},
                }
            ).encode()
            + b"\n",
            json.dumps(
                {
                    "type": "item.completed",
                    "item": {"id": "i2", "type": "agent_message", "text": "Done checking!"},
                }
            ).encode()
            + b"\n",
            json.dumps({"type": "turn.completed", "usage": {"output_tokens": 12}}).encode() + b"\n",
        ]
    )
    with patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=fake_cx_proc)):
        ctx = LLMContext(messages=[{"role": "user", "content": "Check repo"}])
        await codex.process_frame(LLMContextFrame(context=ctx), FrameDirection.DOWNSTREAM)

    assert codex.conversation_id == "cx-42"
    cx_texts = [f.text for f in pushed_cx if isinstance(f, LLMTextFrame)]
    assert cx_texts == ["Done checking!"]
    cx_events = [f.data for f in pushed_cx if isinstance(f, RTVIServerMessageFrame)]
    assert any(d.get("kind") == "tool_activity" and d.get("phase") == "start" for d in cx_events)
    assert any(d.get("kind") == "cli_usage" and d.get("provider") == "codex" for d in cx_events)

    # Pipeline factory wiring
    cfg = PipelineConfig.from_env(reload_dotenv=False)
    assert isinstance(
        create_llm_service(cfg, settings={"llm": {"provider": "claude", "claude": {}}}),
        ClaudeCodeLLMService,
    )
    assert isinstance(
        create_llm_service(cfg, settings={"llm": {"provider": "codex", "codex": {}}}),
        CodexLLMService,
    )
    store = SettingsStore(tmp_path, settings_path=tmp_path / "tools.json")
    assert await prepare_session_tools({"llm": {"provider": "claude"}}, store) == []
    assert await prepare_session_tools({"llm": {"provider": "codex"}}, store) == []


def test_publishing_server_endpoints_and_ui_elements(tmp_path: Path):
    store = SettingsStore(tmp_path, settings_path=tmp_path / "settings.json")
    reg = TTSRegistry(project_root=tmp_path)
    mgr = ModelManager(tmp_path)
    app = create_app(settings_store=store, tts_registry=reg, model_manager=mgr)

    with TestClient(app) as client:
        html = client.get("/").text
        for token in (
            'id="setupModal"',
            'data-provider="claude"',
            'data-provider="codex"',
            'data-settings-tab="asr"',
            'data-settings-tab="tts"',
            'id="setupCheckLlmBtn"',
            'id="setupCheckCliBtn"',
            'id="setupDockerCliWarn"',
            'id="asrMissingBanner"',
            'id="voiceDownloadProgressWrap"',
            'id="modelCardLink"',
            'id="voiceDownloadBtn"',
            "Siftdog Search MCP",
        ):
            assert token in html

        css = client.get("/static/styles.css").text
        assert "[hidden]" in css

        status = client.get("/api/models/status").json()
        assert status["setup_completed"] is False
        assert status["has_installed_models"] is False
        assert "running_in_docker" in status
        assert len(status["asr"]) == 2
        assert len(status["tts"]) == 5

        settings_json = client.get("/api/settings").json()
        assert "running_in_docker" in settings_json

        # Uninstalled TTS model cannot be activated until downloaded
        conflict = client.post("/api/tts/select", json={"model": "ava-82m", "voice": "ava"})
        assert conflict.status_code == 409

        # Unknown model rejected cleanly
        bad_dl = client.post("/api/models/download", json={"asr": ["nope"], "tts": []})
        assert bad_dl.status_code == 400

        with (
            patch("persian_voice.services.model_manager.download_asr_model"),
            patch("persian_voice.services.model_manager.download_tts_model"),
        ):
            dl_resp = client.post(
                "/api/models/download",
                json={"asr": ["shenava-rizeh-v1.6"], "tts": ["tiny-ava"]},
            )
            assert dl_resp.status_code == 202

            setup_resp = client.post(
                "/api/setup/complete",
                json={
                    "language": "en",
                    "llm": {"provider": "codex", "codex": {"model": "gpt-5-codex"}},
                    "enable_siftdog": True,
                    "asr_models": ["niagara-84m-batch.en"],
                    "tts_models": ["kokoro-82m"],
                    "generate_samples": False,
                },
            )
            assert setup_resp.status_code == 200
            data = setup_resp.json()
            assert data["settings"]["setup_completed"] is True
            assert data["settings"]["language"] == "en"
            assert data["settings"]["llm"]["provider"] == "codex"
            assert data["models"]["setup_completed"] is True
            deadline = time.time() + 5.0
            while time.time() < deadline and mgr.get_status()["any_downloading"]:
                time.sleep(0.05)

        with patch(
            "persian_voice.server.check_claude_status",
            new=AsyncMock(return_value={"installed": False, "authenticated": False}),
        ):
            cl_resp = client.get("/api/llm/claude/status")
            assert cl_resp.status_code == 200
            assert cl_resp.json()["installed"] is False

        with patch(
            "persian_voice.server.check_codex_status",
            new=AsyncMock(return_value={"installed": True, "authenticated": True}),
        ):
            cx_resp = client.get("/api/llm/codex/status")
            assert cx_resp.status_code == 200
            assert cx_resp.json()["authenticated"] is True


def test_cli_setup_wizard_non_interactive(tmp_path: Path):
    root_dir = Path(__file__).resolve().parents[1]
    if str(root_dir) not in sys.path:
        sys.path.insert(0, str(root_dir))
    from scripts.setup import run_interactive_setup

    result = run_interactive_setup(
        tmp_path,
        non_interactive=True,
        language_choice="both",
        provider_choice="claude",
        skip_download=True,
    )
    assert result["settings"]["setup_completed"] is True
    assert result["settings"]["llm"]["provider"] == "claude"
    assert set(result["asr"]) == {"shenava-rizeh-v1.6", "niagara-84m-batch.en"}
    assert set(result["tts"]) == {"ava-82m", "kokoro-82m"}
