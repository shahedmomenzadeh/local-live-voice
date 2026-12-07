"""FastAPI server serving the modern Live Orb UI, TTS picker API, and WebRTC signaling."""

from __future__ import annotations

import asyncio
import os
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
from pydantic import BaseModel, Field

from persian_voice.config import PipelineConfig, SUPPORTED_LANGUAGES, normalize_language
from persian_voice.services.agy_llm_service import check_agy_status, check_openai_endpoint
from persian_voice.services.approval_manager import get_approval_manager
from persian_voice.services.mcp_client import sync_mcp_server_to_agy, test_mcp_server
from persian_voice.services.tts_engines import (
    default_tts_for_language,
    get_tts_registry,
    voice_matches_language,
)
from persian_voice.settings_store import SettingsStore, get_settings_store

WEB_DIR = Path(__file__).resolve().parent / "web"


class TTSSelectRequest(BaseModel):
    model: str
    voice: str


class LanguageSelectRequest(BaseModel):
    language: str


class LLMCheckRequest(BaseModel):
    profile: str = "custom"
    base_url: str = ""
    api_key: str = ""
    model: str = ""


class MCPTestRequest(BaseModel):
    server_id: str | None = None
    name: str = "mcp"
    transport: str = "http"
    url: str = ""
    headers: dict[str, str] = Field(default_factory=dict)
    command: str = ""
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)


class MemoryUpdateRequest(BaseModel):
    instructions: str | None = None
    notes: str | None = None


class ApprovalDecisionRequest(BaseModel):
    approved: bool


def _resolve_server_secrets(payload: MCPTestRequest, store: SettingsStore) -> dict:
    raw = store.get_raw()
    existing = next(
        (srv for srv in raw.get("mcp_servers", []) if srv.get("id") == payload.server_id),
        {},
    )
    headers = dict(payload.headers)
    prev_headers = existing.get("headers") or {}
    for k, v in list(headers.items()):
        if "••••" in str(v) and k in prev_headers:
            headers[k] = prev_headers[k]

    env = dict(payload.env)
    prev_env = existing.get("env") or {}
    for k, v in list(env.items()):
        if "••••" in str(v) and k in prev_env:
            env[k] = prev_env[k]

    return {
        "id": payload.server_id or "",
        "name": payload.name,
        "transport": payload.transport,
        "url": payload.url,
        "headers": headers,
        "command": payload.command,
        "args": payload.args,
        "env": env,
    }


def create_app(settings_store: SettingsStore | None = None) -> FastAPI:
    """Build the FastAPI app for the Live Orb UI, TTS picker API, Harness API, and SmallWebRTC."""
    store = settings_store or get_settings_store()
    approvals = get_approval_manager()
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

    def _select_language_voice(lang: str) -> tuple[str, str]:
        registry = get_tts_registry()
        model_id, voice_id = store.get_tts_for_language(lang)
        try:
            return registry.select(model_id, voice_id)
        except KeyError:
            fb_model, fb_voice = default_tts_for_language(lang)
            return registry.select(fb_model, fb_voice)

    def _schedule_language_preload(lang: str, model_id: str) -> None:
        if os.environ.get("PYTEST_CURRENT_TEST"):
            return

        async def _warm() -> None:
            try:
                cfg = PipelineConfig.from_env(store.project_root, reload_dotenv=False)
                if lang == "en":
                    from persian_voice.services.niagara_stt import get_shared_niagara_bundle

                    await asyncio.to_thread(get_shared_niagara_bundle, cfg)
                else:
                    from persian_voice.services.shenava_stt import get_shared_recognizer

                    await asyncio.to_thread(get_shared_recognizer, cfg)
            except Exception as exc:
                logger.warning(f"Background ASR preload failed for language={lang}: {exc}")
            try:
                await asyncio.to_thread(get_tts_registry().preload, model_id)
            except Exception as exc:
                logger.warning(f"Background TTS preload failed for {model_id}: {exc}")

        warm_task = asyncio.create_task(_warm())
        active_tasks.add(warm_task)
        warm_task.add_done_callback(active_tasks.discard)

    @app.get("/api/language")
    async def get_language():
        registry = get_tts_registry()
        return {
            "language": store.get_language(),
            "active_model": registry.active_model_id,
            "active_voice": registry.active_voice_id,
        }

    @app.post("/api/language")
    async def select_language(payload: LanguageSelectRequest):
        raw_lang = (payload.language or "").strip().lower()
        if raw_lang not in SUPPORTED_LANGUAGES:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported language {payload.language!r}; expected 'fa' or 'en'.",
            )
        store.update({"language": raw_lang})
        model_id, voice_id = _select_language_voice(raw_lang)
        _schedule_language_preload(raw_lang, model_id)
        return {
            "language": raw_lang,
            "active_model": model_id,
            "active_voice": voice_id,
        }

    @app.get("/api/tts/models")
    async def list_tts_models():
        catalog = get_tts_registry().serialize_catalog()
        catalog["language"] = store.get_language()
        return catalog

    @app.post("/api/tts/select")
    async def select_tts_voice(payload: TTSSelectRequest):
        registry = get_tts_registry()
        try:
            model_id, voice_id = registry.select(payload.model, payload.voice)
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        active_lang = store.get_language()
        if voice_matches_language(model_id, voice_id, active_lang):
            store.set_tts_for_language(active_lang, model_id, voice_id)
        elif voice_matches_language(model_id, voice_id, "en"):
            store.set_tts_for_language("en", model_id, voice_id)
        elif voice_matches_language(model_id, voice_id, "fa"):
            store.set_tts_for_language("fa", model_id, voice_id)

        if not os.environ.get("PYTEST_CURRENT_TEST"):
            async def _warm_tts() -> None:
                try:
                    await asyncio.to_thread(registry.preload, model_id)
                except Exception as exc:
                    logger.warning(f"Background TTS preload failed for {model_id}: {exc}")

            warm_task = asyncio.create_task(_warm_tts())
            active_tasks.add(warm_task)
            warm_task.add_done_callback(active_tasks.discard)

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

    @app.get("/api/settings")
    async def get_settings():
        return {
            "settings": store.to_public_dict(),
            "memory": store.read_memory(),
        }

    @app.post("/api/settings")
    async def update_settings(payload: dict):
        prev_lang = store.get_language()
        updated = store.update(payload or {})
        new_lang = normalize_language(updated.get("language"), default=prev_lang)
        if new_lang != prev_lang:
            model_id, _ = _select_language_voice(new_lang)
            _schedule_language_preload(new_lang, model_id)
        return {"settings": updated}

    @app.post("/api/llm/check")
    async def check_llm(payload: LLMCheckRequest):
        raw = store.get_raw()
        profile_name = payload.profile if payload.profile in ("local", "custom") else "custom"
        saved_prof = (raw.get("llm") or {}).get(profile_name) or {}

        base_url = payload.base_url.strip() or str(saved_prof.get("base_url") or "")
        incoming_key = payload.api_key.strip()
        if not incoming_key or "••••" in incoming_key:
            api_key = str(saved_prof.get("api_key") or "")
        else:
            api_key = incoming_key
        model = payload.model.strip() or str(saved_prof.get("model") or "")
        return await check_openai_endpoint(base_url, api_key, model)

    @app.get("/api/llm/agy/status")
    async def get_agy_status():
        return await check_agy_status()

    @app.post("/api/mcp/test")
    async def api_test_mcp(payload: MCPTestRequest):
        cfg = _resolve_server_secrets(payload, store)
        return await test_mcp_server(cfg)

    @app.post("/api/mcp/sync-agy")
    async def api_sync_mcp_agy(payload: MCPTestRequest):
        cfg = _resolve_server_secrets(payload, store)
        return await sync_mcp_server_to_agy(cfg)

    @app.get("/api/memory")
    async def api_get_memory():
        return store.read_memory()

    @app.post("/api/memory")
    async def api_update_memory(payload: MemoryUpdateRequest):
        return store.write_memory(instructions=payload.instructions, notes=payload.notes)

    @app.get("/api/approvals")
    async def api_list_approvals():
        return {"approvals": approvals.list_pending()}

    @app.post("/api/approvals/{approval_id}")
    async def api_resolve_approval(approval_id: str, payload: ApprovalDecisionRequest):
        record = approvals.resolve(approval_id, payload.approved)
        if record is None:
            raise HTTPException(status_code=404, detail="Approval request not found")
        return {"approval": record}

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
