"""FastAPI server serving the modern Live Orb UI, TTS picker API, and WebRTC signaling."""

from __future__ import annotations

import asyncio
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger
from pipecat.runner.types import SmallWebRTCRunnerArguments
from pipecat.transports.smallwebrtc.connection import IceServer, SmallWebRTCConnection
from pipecat.transports.smallwebrtc.request_handler import (
    SmallWebRTCPatchRequest,
    SmallWebRTCRequest,
    SmallWebRTCRequestHandler,
)
from pydantic import BaseModel

from persian_voice.services.tts_engines import get_tts_registry

WEB_DIR = Path(__file__).resolve().parent / "web"


class TTSSelectRequest(BaseModel):
    model: str
    voice: str


def create_app() -> FastAPI:
    """Build the FastAPI app for the Live Orb UI, TTS picker API, and SmallWebRTC signaling."""
    handler = SmallWebRTCRequestHandler(
        ice_servers=[IceServer(urls="stun:stun.l.google.com:19302")]
    )
    active_tasks: set[asyncio.Task[None]] = set()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            for task in list(active_tasks):
                task.cancel()
            if active_tasks:
                await asyncio.gather(*active_tasks, return_exceptions=True)
            await handler.close()

    app = FastAPI(title="Persian Live Voice UI", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/", include_in_schema=False)
    @app.get("/client", include_in_schema=False)
    @app.get("/client/", include_in_schema=False)
    async def index():
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/api/tts/models")
    async def list_tts_models():
        return get_tts_registry().serialize_catalog()

    @app.post("/api/tts/select")
    async def select_tts_voice(payload: TTSSelectRequest):
        registry = get_tts_registry()
        try:
            model_id, voice_id = registry.select(payload.model, payload.voice)
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"active_model": model_id, "active_voice": voice_id}

    @app.get("/api/tts/sample")
    async def get_tts_sample(
        model: str = Query(..., description="TTS model identifier"),
        voice: str = Query(..., description="Voice identifier within the model"),
    ):
        registry = get_tts_registry()
        try:
            wav_path = await asyncio.to_thread(registry.get_or_create_sample_wav, model, voice)
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception(f"Sample generation failed for {model}/{voice}: {exc}")
            raise HTTPException(status_code=500, detail=f"Sample synthesis error: {exc}") from exc
        return FileResponse(wav_path, media_type="audio/wav")

    @app.post("/api/offer")
    async def offer(request: SmallWebRTCRequest):
        from persian_voice.pipeline import bot

        session_id = str(uuid.uuid4())

        async def webrtc_connection_callback(connection: SmallWebRTCConnection):
            runner_args = SmallWebRTCRunnerArguments(
                webrtc_connection=connection,
                body=request.request_data or {},
                session_id=session_id,
            )

            async def _run() -> None:
                try:
                    await bot(runner_args)
                except asyncio.CancelledError:
                    pass
                except Exception as exc:
                    logger.exception(f"Bot session {session_id} failed: {exc}")

            task = asyncio.create_task(_run())
            active_tasks.add(task)
            task.add_done_callback(active_tasks.discard)

        try:
            return await handler.handle_web_request(
                request=request,
                webrtc_connection_callback=webrtc_connection_callback,
            )
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception(f"Failed to handle WebRTC offer: {exc}")
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.patch("/api/offer")
    async def ice_candidate(request: SmallWebRTCPatchRequest):
        await handler.handle_patch_request(request)
        return {"status": "success"}

    return app
