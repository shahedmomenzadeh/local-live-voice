"""Tests for the modern Live Orb web UI, TTS picker API, and FastAPI server routes."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from persian_voice.server import create_app
from persian_voice.settings_store import SettingsStore


def test_web_ui_routes_and_controls(tmp_path: Path):
    app = create_app(settings_store=SettingsStore(tmp_path, settings_path=tmp_path / "settings.json"))
    with TestClient(app) as client:
        for route in ("/", "/client", "/client/"):
            resp = client.get(route)
            assert resp.status_code == 200
            html = resp.text
            for element_id in (
                'id="orbCanvas"',
                'id="textInput"',
                'id="voiceBtn"',
                'id="voiceModal"',
                'id="langToggle"',
                'id="langFaBtn"',
                'id="langEnBtn"',
                'id="settingsBtn"',
                'id="settingsModal"',
                'id="logBtn"',
                'id="connectBtn"',
                'id="muteBtn"',
                'id="disconnectBtn"',
                'id="logDrawer"',
            ):
                assert element_id in html

        css_resp = client.get("/static/styles.css")
        assert css_resp.status_code == 200
        assert "#orbCanvas" in css_resp.text

        js_resp = client.get("/static/app.js")
        assert js_resp.status_code == 200
        assert "OrbRenderer" in js_resp.text
        assert "VoiceClient" in js_resp.text

        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json() == {"status": "ok"}


def test_tts_picker_and_sample_endpoints(tmp_path: Path):
    app = create_app(settings_store=SettingsStore(tmp_path, settings_path=tmp_path / "settings.json"))
    with TestClient(app) as client:
        models_resp = client.get("/api/tts/models")
        assert models_resp.status_code == 200
        payload = models_resp.json()
        assert [m["id"] for m in payload["models"]] == [
            "ava-82m",
            "tiny-ava",
            "tiny-voca-persian",
            "gooya-v2",
            "kokoro-82m",
        ]
        assert payload["language"] in ("fa", "en")

        select_resp = client.post(
            "/api/tts/select",
            json={"model": "tiny-ava", "voice": "voa_man"},
        )
        assert select_resp.status_code == 200
        assert select_resp.json() == {"active_model": "tiny-ava", "active_voice": "voa_man"}

        bad_select = client.post(
            "/api/tts/select",
            json={"model": "unknown", "voice": "nope"},
        )
        assert bad_select.status_code == 400

        sample_resp = client.get("/api/tts/sample?model=tiny-ava&voice=parisa")
        assert sample_resp.status_code == 200
        assert sample_resp.headers["content-type"].startswith("audio/wav")
        assert sample_resp.content[:4] == b"RIFF"

        kokoro_sample = client.get("/api/tts/sample?model=kokoro-82m&voice=af_heart")
        assert kokoro_sample.status_code == 200
        assert kokoro_sample.headers["content-type"].startswith("audio/wav")
        assert kokoro_sample.content[:4] == b"RIFF"

        # Language switching updates active voice and rejects invalid languages.
        en_resp = client.post("/api/language", json={"language": "en"})
        assert en_resp.status_code == 200
        assert en_resp.json() == {
            "language": "en",
            "active_model": "kokoro-82m",
            "active_voice": "af_heart",
        }
        assert client.get("/api/language").json()["language"] == "en"

        bad_lang = client.post("/api/language", json={"language": "fr"})
        assert bad_lang.status_code == 400

        fa_resp = client.post("/api/language", json={"language": "fa"})
        assert fa_resp.status_code == 200
        assert fa_resp.json()["language"] == "fa"

        # Restore default selection
        client.post("/api/tts/select", json={"model": "ava-82m", "voice": "ava"})


def test_harness_settings_and_check_endpoints(tmp_path: Path):
    store = SettingsStore(tmp_path, settings_path=tmp_path / "settings.json")
    app = create_app(settings_store=store)
    with TestClient(app) as client:
        get_resp = client.get("/api/settings")
        assert get_resp.status_code == 200
        assert "settings" in get_resp.json()

        post_resp = client.post(
            "/api/settings",
            json={
                "llm": {
                    "provider": "custom",
                    "custom": {
                        "base_url": "https://api.custom.local/v1",
                        "api_key": "sk-custom-987654321",
                        "model": "custom-model",
                    },
                }
            },
        )
        assert post_resp.status_code == 200
        pub = post_resp.json()["settings"]["llm"]["custom"]
        assert pub["api_key_set"] is True
        assert "••••" in pub["api_key_masked"]
        assert "api_key" not in pub

        with patch(
            "persian_voice.server.check_openai_endpoint",
            new=AsyncMock(
                return_value={
                    "ok": True,
                    "status_code": 200,
                    "latency_ms": 12.3,
                    "models": ["custom-model"],
                    "model_found": True,
                    "error": "",
                }
            ),
        ) as mock_check:
            chk_resp = client.post("/api/llm/check", json={"profile": "custom"})
            assert chk_resp.status_code == 200
            assert chk_resp.json()["ok"] is True
            mock_check.assert_awaited_once()
            assert mock_check.call_args.args[1] == "sk-custom-987654321"

        with patch(
            "persian_voice.server.check_agy_status",
            new=AsyncMock(
                return_value={
                    "installed": True,
                    "authenticated": True,
                    "binary_path": "/root/.local/bin/agy",
                    "quota_lines": ["Gemini Models 67%"],
                    "models": [{"id": "gemini-4-carbon-low", "label": "Gemini 4 Carbon (Low)"}],
                    "mcp_servers": [],
                    "error": "",
                }
            ),
        ):
            agy_resp = client.get("/api/llm/agy/status")
            assert agy_resp.status_code == 200
            assert agy_resp.json()["authenticated"] is True

        mem_resp = client.post("/api/memory", json={"instructions": "Speak briefly."})
        assert mem_resp.status_code == 200
        assert client.get("/api/memory").json()["instructions"] == "Speak briefly."

        missing_apr = client.post("/api/approvals/apr-missing", json={"approved": True})
        assert missing_apr.status_code == 404
