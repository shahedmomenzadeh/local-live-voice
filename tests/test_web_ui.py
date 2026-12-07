"""Tests for the modern Live Orb web UI, TTS picker API, and FastAPI server routes."""

from __future__ import annotations

from fastapi.testclient import TestClient

from persian_voice.server import create_app


def test_web_ui_routes_and_controls():
    app = create_app()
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


def test_tts_picker_and_sample_endpoints():
    app = create_app()
    with TestClient(app) as client:
        models_resp = client.get("/api/tts/models")
        assert models_resp.status_code == 200
        payload = models_resp.json()
        assert [m["id"] for m in payload["models"]] == [
            "ava-82m",
            "tiny-ava",
            "tiny-voca-persian",
            "gooya-v2",
        ]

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

        # Restore default selection
        client.post("/api/tts/select", json={"model": "ava-82m", "voice": "ava"})
