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
from persian_voice.services.agy_llm_service import (
    check_agy_status,
    check_claude_status,
    check_codex_status,
    check_openai_endpoint,
    is_running_in_container,
)
from persian_voice.services.approval_manager import get_approval_manager
from persian_voice.services.mcp_client import sync_mcp_server_to_agy, test_mcp_server
from persian_voice.services.model_manager import (
    ModelManager,
    asr_model_id_for_language,
    best_installed_tts_for_language,
    get_model_manager,
    is_asr_model_installed,
    is_tts_model_installed,
)
from persian_voice.services.tts_engines import (
    TTS_CATALOG,
    TTSRegistry,
    default_tts_for_language,
    get_tts_registry,
    validate_model_voice,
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


class ModelsDownloadRequest(BaseModel):
    asr: list[str] = Field(default_factory=list)
    tts: list[str] = Field(default_factory=list)
    generate_samples: bool = True


class SetupCompleteRequest(BaseModel):
    language: str = "fa"
    llm: dict = Field(default_factory=dict)
    enable_siftdog: bool = True
    siftdog_url: str = ""
    asr_models: list[str] = Field(default_factory=list)
    tts_models: list[str] = Field(default_factory=list)
    generate_samples: bool = True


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


def create_app(
    settings_store: SettingsStore | None = None,
    *,
    tts_registry: TTSRegistry | None = None,
    model_manager: ModelManager | None = None,
) -> FastAPI:
    """Build the FastAPI app for the Live Orb UI, TTS picker API, Model Manager, and SmallWebRTC."""
    store = settings_store or get_settings_store()
    mgr = model_manager or get_model_manager(store.project_root)
    approvals = get_approval_manager()
    handler = SmallWebRTCRequestHandler(
        ice_servers=[IceServer(urls="stun:stun.l.google.com:19302")]
    )
    active_tasks: set[asyncio.Task[None]] = set()

    def _get_registry() -> TTSRegistry:
        return tts_registry if tts_registry is not None else get_tts_registry()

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

    app = FastAPI(title="Live Voice AI", lifespan=lifespan)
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
        registry = _get_registry()
        model_id, voice_id = store.get_tts_for_language(lang)
        if not is_tts_model_installed(registry.project_root, model_id):
            best = best_installed_tts_for_language(registry.project_root, lang)
            if best is not None:
                model_id, voice_id = best
        try:
            return registry.select(model_id, voice_id)
        except KeyError:
            fb_model, fb_voice = default_tts_for_language(lang)
            return registry.select(fb_model, fb_voice)

    def _schedule_language_preload(lang: str, model_id: str) -> None:
        if os.environ.get("PYTEST_CURRENT_TEST"):
            return
        registry = _get_registry()

        async def _warm() -> None:
            asr_id = asr_model_id_for_language(lang)
            if is_asr_model_installed(store.project_root, asr_id):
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
            if is_tts_model_installed(registry.project_root, model_id):
                try:
                    await asyncio.to_thread(registry.preload, model_id)
                except Exception as exc:
                    logger.warning(f"Background TTS preload failed for {model_id}: {exc}")

        warm_task = asyncio.create_task(_warm())
        active_tasks.add(warm_task)
        warm_task.add_done_callback(active_tasks.discard)

    @app.get("/api/language")
    async def get_language():
        registry = _get_registry()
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

    @app.get("/api/models/status")
    async def get_models_status():
        status = mgr.get_status()
        status["setup_completed"] = bool(store.get_raw().get("setup_completed", False))
        status["language"] = store.get_language()
        status["running_in_docker"] = is_running_in_container()
        return status

    @app.post("/api/models/download", status_code=202)
    async def download_models_api(payload: ModelsDownloadRequest):
        try:
            status = mgr.start_downloads(
                payload.asr,
                payload.tts,
                generate_samples=payload.generate_samples,
            )
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        status["setup_completed"] = bool(store.get_raw().get("setup_completed", False))
        status["language"] = store.get_language()
        status["running_in_docker"] = is_running_in_container()
        return status

    @app.post("/api/setup/complete")
    async def complete_setup(payload: SetupCompleteRequest):
        raw_lang = (payload.language or "fa").strip().lower()
        active_lang = "en" if raw_lang == "en" else "fa"

        raw = store.get_raw()
        tts_map = dict(raw.get("tts_by_language") or {})
        chosen_tts = [str(m).strip() for m in payload.tts_models if str(m).strip()]
        for lang_code in ("fa", "en"):
            match = next(
                (s for s in TTS_CATALOG if s.id in chosen_tts and lang_code in s.languages),
                None,
            )
            if match is not None:
                v = next(
                    (vi.id for vi in match.voices if lang_code.upper() in vi.language.upper()),
                    match.voices[0].id,
                )
                tts_map[lang_code] = {"model": match.id, "voice": v}

        mcp_servers = list(raw.get("mcp_servers") or [])
        default_url = (
            payload.siftdog_url.strip()
            or os.environ.get("SIFTDOG_MCP_URL", "http://127.0.0.1:8000/mcp")
        )
        siftdog_entry = next(
            (m for m in mcp_servers if m.get("id") == "mcp-siftdog-default"),
            None,
        )
        if siftdog_entry is None:
            mcp_servers.insert(
                0,
                {
                    "id": "mcp-siftdog-default",
                    "name": "siftdog",
                    "enabled": bool(payload.enable_siftdog),
                    "transport": "http",
                    "url": default_url,
                    "headers": {},
                    "command": "",
                    "args": [],
                    "env": {},
                },
            )
        else:
            siftdog_entry["enabled"] = bool(payload.enable_siftdog)
            if payload.siftdog_url.strip():
                siftdog_entry["url"] = payload.siftdog_url.strip()

        update_payload: dict = {
            "setup_completed": True,
            "language": active_lang,
            "tts_by_language": tts_map,
            "mcp_servers": mcp_servers,
        }
        if payload.llm:
            update_payload["llm"] = payload.llm

        updated_settings = store.update(update_payload)
        try:
            model_status = mgr.start_downloads(
                payload.asr_models,
                payload.tts_models,
                generate_samples=payload.generate_samples,
            )
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        model_status["setup_completed"] = True
        model_status["language"] = active_lang
        model_status["running_in_docker"] = is_running_in_container()
        return {"settings": updated_settings, "models": model_status}

    @app.get("/api/tts/models")
    async def list_tts_models():
        catalog = _get_registry().serialize_catalog()
        catalog["language"] = store.get_language()
        catalog["setup_completed"] = bool(store.get_raw().get("setup_completed", False))
        return catalog

    @app.post("/api/tts/select")
    async def select_tts_voice(payload: TTSSelectRequest):
        registry = _get_registry()
        try:
            validate_model_voice(payload.model, payload.voice)
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if not is_tts_model_installed(registry.project_root, payload.model):
            raise HTTPException(
                status_code=409,
                detail=f"TTS model '{payload.model}' is not downloaded yet. Download it first.",
            )

        model_id, voice_id = registry.select(payload.model, payload.voice)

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
        registry = _get_registry()
        try:
            wav_path = await asyncio.to_thread(registry.get_or_create_sample_wav, model, voice)
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception(f"Sample generation failed for {model}/{voice}: {exc}")
            raise HTTPException(status_code=500, detail=f"Sample synthesis error: {exc}") from exc
        return FileResponse(wav_path, media_type="audio/wav")

    @app.get("/api/settings")
    async def get_settings():
        return {
            "settings": store.to_public_dict(),
            "memory": store.read_memory(),
            "running_in_docker": is_running_in_container(),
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

    @app.get("/api/llm/claude/status")
    async def get_claude_status():
        return await check_claude_status()

    @app.get("/api/llm/codex/status")
    async def get_codex_status():
        return await check_codex_status()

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

        body = request.request_data if isinstance(request.request_data, dict) else {}
        req_lang = normalize_language(body.get("language") or store.get_language())
        asr_id = asr_model_id_for_language(req_lang)
        registry = _get_registry()
        req_tts = str(body.get("tts_model") or registry.active_model_id)
        if not is_asr_model_installed(store.project_root, asr_id):
            raise HTTPException(
                status_code=409,
                detail=f"ASR model '{asr_id}' is not downloaded yet. Complete Setup or download it in Settings -> Models.",
            )
        if not is_tts_model_installed(registry.project_root, req_tts):
            raise HTTPException(
                status_code=409,
                detail=f"TTS model '{req_tts}' is not downloaded yet. Download it in the Voice picker or Settings -> Models.",
            )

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
