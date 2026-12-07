"""Tests for the modern Live Orb web UI and FastAPI server routes."""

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
