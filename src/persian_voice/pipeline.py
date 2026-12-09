"""Main voice pipeline assembly and SmallWebRTC runner entrypoint."""

from __future__ import annotations

from persian_voice.env_setup import setup_local_env

# Must execute before importing torch, transformers, huggingface_hub, ava_tts, or runtime audio libs.
setup_local_env()

import argparse  # noqa: E402
import uvicorn  # noqa: E402
from ava_tts import Ava  # noqa: E402
from loguru import logger  # noqa: E402
from openai._streaming import ServerSentEvent, SSEDecoder  # noqa: E402
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema  # noqa: E402
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema  # noqa: E402
from pipecat.audio.vad.silero import SileroVADAnalyzer  # noqa: E402
from pipecat.audio.vad.vad_analyzer import VADParams  # noqa: E402
from pipecat.frames.frames import (  # noqa: E402
    BotSpeakingFrame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallsStartedFrame,
    InterimTranscriptionFrame,
    LLMTextFrame,
    TranscriptionFrame,
    UserSpeakingFrame,
    UserStartedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline  # noqa: E402
from pipecat.pipeline.runner import PipelineRunner  # noqa: E402
from pipecat.pipeline.task import PipelineParams, PipelineTask  # noqa: E402
from pipecat.processors.aggregators.llm_context import NOT_GIVEN, LLMContext  # noqa: E402
from pipecat.processors.aggregators.llm_response_universal import (  # noqa: E402
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frameworks.rtvi import RTVIServerMessageFrame  # noqa: E402
from pipecat.runner.types import RunnerArguments, SmallWebRTCRunnerArguments  # noqa: E402
from pipecat.services.llm_service import LLMService  # noqa: E402
from pipecat.services.openai.llm import OpenAILLMService  # noqa: E402
from pipecat.services.tts_service import TTSService  # noqa: E402
from pipecat.transports.base_transport import BaseTransport, TransportParams  # noqa: E402
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport  # noqa: E402
from pipecat.turns.user_start import (  # noqa: E402
    TranscriptionUserTurnStartStrategy,
    VADUserTurnStartStrategy,
)
from pipecat.turns.user_stop import SpeechTimeoutUserTurnStopStrategy  # noqa: E402
from pipecat.turns.user_turn_strategies import UserTurnStrategies  # noqa: E402

from persian_voice.config import (  # noqa: E402
    ENGLISH_SYSTEM_PROMPT,
    PERSIAN_SYSTEM_PROMPT,
    PipelineConfig,
    default_system_prompt,
    normalize_language,
)
from persian_voice.processors.persian_sanitizer import (  # noqa: E402
    ContextTrimProcessor,
    PersianSanitizerProcessor,
)
from persian_voice.services.agy_llm_service import (  # noqa: E402
    AgyLLMService,
    ClaudeCodeLLMService,
    CodexLLMService,
)
from persian_voice.services.approval_manager import get_approval_manager  # noqa: E402
from persian_voice.services.harness_tools import (  # noqa: E402
    build_harness_system_prompt,
    build_harness_tools,
)
from persian_voice.services.model_manager import (  # noqa: E402
    asr_model_id_for_language,
    best_installed_tts_for_language,
    is_asr_model_installed,
    is_tts_model_installed,
)
from persian_voice.services.multi_tts_service import MultiModelTTSService  # noqa: E402
from persian_voice.services.niagara_stt import (  # noqa: E402
    NiagaraSTTService,
    get_shared_niagara_bundle,
)
from persian_voice.services.shenava_stt import (  # noqa: E402
    ShenavaSTTService,
    get_shared_recognizer,
)
from persian_voice.services.tts_engines import (  # noqa: E402
    Ava82MEngine,
    default_tts_for_language,
    get_tts_registry,
    validate_model_voice,
    voice_matches_language,
)
from persian_voice.settings_store import SettingsStore, get_settings_store  # noqa: E402


def get_shared_ava_model(config: PipelineConfig) -> Ava:
    """Return the shared Ava-82M model instance from the singleton registry."""
    registry = get_tts_registry(config)
    engine = registry._engines["ava-82m"]
    assert isinstance(engine, Ava82MEngine)
    return engine._ensure_loaded()


def build_transport_params(config: PipelineConfig) -> TransportParams:
    """Build 16 kHz in / 24 kHz out TransportParams for WebRTC audio."""
    return TransportParams(
        audio_in_enabled=True,
        audio_in_sample_rate=config.asr_sample_rate,
        audio_out_enabled=True,
        audio_out_sample_rate=config.tts_sample_rate,
    )


class _TolerantSSEDecoder(SSEDecoder):
    """Ignore empty-data SSE events (e.g., id-only keepalives or trailing blank lines)."""

    def decode(self, line: str) -> ServerSentEvent | None:
        sse = super().decode(line)
        if sse is not None and not sse.data.strip():
            return None
        return sse


class TolerantOpenAILLMService(OpenAILLMService):
    """OpenAILLMService subclass tolerant of proxies emitting empty-data SSE frames."""

    def create_client(self, *args, **kwargs):
        client = super().create_client(*args, **kwargs)
        client._make_sse_decoder = lambda: _TolerantSSEDecoder()
        return client


CLI_PROVIDERS = ("agy", "claude", "codex")


def create_llm_service(
    config: PipelineConfig,
    *,
    settings: dict | None = None,
    system_prompt: str | None = None,
) -> LLMService:
    """Create the configured LLM service (OpenAI base URL or headless CLI harness)."""
    llm_cfg = (settings or {}).get("llm") or {}
    provider = str(llm_cfg.get("provider") or "local").strip().lower()

    if provider == "agy":
        agy_cfg = llm_cfg.get("agy") or {}
        workspace_dir = str(agy_cfg.get("workspace_dir") or config.project_root)
        return AgyLLMService(
            workspace_dir=workspace_dir,
            system_prompt=system_prompt or config.system_prompt,
            model=str(agy_cfg.get("model") or ""),
            effort=str(agy_cfg.get("effort") or ""),
            mode=str(agy_cfg.get("mode") or "accept-edits"),
            timeout_secs=float(agy_cfg.get("timeout_secs") or 180.0),
            continue_session=bool(agy_cfg.get("continue_session", True)),
            dangerously_skip_permissions=bool(agy_cfg.get("dangerously_skip_permissions", False)),
        )

    if provider == "claude":
        claude_cfg = llm_cfg.get("claude") or {}
        workspace_dir = str(claude_cfg.get("workspace_dir") or config.project_root)
        return ClaudeCodeLLMService(
            workspace_dir=workspace_dir,
            system_prompt=system_prompt or config.system_prompt,
            model=str(claude_cfg.get("model") or ""),
            permission_mode=str(claude_cfg.get("permission_mode") or "acceptEdits"),
            max_turns=int(claude_cfg.get("max_turns") or 10),
            timeout_secs=float(claude_cfg.get("timeout_secs") or 180.0),
            continue_session=bool(claude_cfg.get("continue_session", True)),
            dangerously_skip_permissions=bool(
                claude_cfg.get("dangerously_skip_permissions", False)
            ),
        )

    if provider == "codex":
        codex_cfg = llm_cfg.get("codex") or {}
        workspace_dir = str(codex_cfg.get("workspace_dir") or config.project_root)
        return CodexLLMService(
            workspace_dir=workspace_dir,
            system_prompt=system_prompt or config.system_prompt,
            model=str(codex_cfg.get("model") or ""),
            sandbox=str(codex_cfg.get("sandbox") or "workspace-write"),
            timeout_secs=float(codex_cfg.get("timeout_secs") or 180.0),
            continue_session=bool(codex_cfg.get("continue_session", True)),
            dangerously_bypass_sandbox=bool(
                codex_cfg.get("dangerously_bypass_sandbox", False)
            ),
        )

    if provider == "custom":
        prof = llm_cfg.get("custom") or {}
        base_url = str(prof.get("base_url") or config.llm_base_url).strip() or config.llm_base_url
        api_key = str(prof.get("api_key") or "").strip() or "not-needed"
        model = str(prof.get("model") or config.llm_model).strip() or config.llm_model
        temperature = float(prof.get("temperature") if prof.get("temperature") is not None else config.llm_temperature)
        max_tokens = int(prof.get("max_tokens") if prof.get("max_tokens") is not None else config.llm_max_tokens)
        send_kwargs = bool(prof.get("send_chat_template_kwargs", False))
        enable_thinking = bool(prof.get("enable_thinking", False))
    else:
        prof = llm_cfg.get("local") or {}
        base_url = str(prof.get("base_url") or config.llm_base_url).strip() or config.llm_base_url
        api_key = str(prof.get("api_key") or config.llm_api_key or "not-needed").strip() or "not-needed"
        model = str(prof.get("model") or config.llm_model).strip() or config.llm_model
        temperature = float(prof.get("temperature") if prof.get("temperature") is not None else config.llm_temperature)
        max_tokens = int(prof.get("max_tokens") if prof.get("max_tokens") is not None else config.llm_max_tokens)
        send_kwargs = bool(prof.get("send_chat_template_kwargs", True))
        enable_thinking = bool(prof.get("enable_thinking", config.llm_enable_thinking))

    extra_kwargs = {}
    if send_kwargs:
        extra_kwargs["extra"] = {
            "extra_body": {
                "chat_template_kwargs": {
                    "enable_thinking": enable_thinking,
                }
            }
        }

    return TolerantOpenAILLMService(
        api_key=api_key,
        base_url=base_url,
        function_call_timeout_secs=180.0,
        settings=TolerantOpenAILLMService.Settings(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            **extra_kwargs,
        ),
    )


async def prepare_session_tools(
    settings: dict,
    store: SettingsStore,
) -> list[FunctionSchema]:
    """Build workspace coding, memory, web-fetch, and discovered MCP tools for a session."""
    provider = str((settings.get("llm") or {}).get("provider") or "local").strip().lower()
    if provider in CLI_PROVIDERS:
        # Headless CLI harnesses (`agy`, `claude`, `codex`) manage workspace & MCP tools natively.
        return []
    return await build_harness_tools(settings, store, get_approval_manager())


def _select_registry_for_language(registry, store: SettingsStore, language: str) -> tuple[str, str]:
    model_id, voice_id = store.get_tts_for_language(language)
    try:
        return registry.select(model_id, voice_id)
    except KeyError:
        fb_model, fb_voice = default_tts_for_language(language)
        return registry.select(fb_model, fb_voice)


def create_pipeline_task(
    transport: BaseTransport,
    config: PipelineConfig,
    *,
    stt: ShenavaSTTService | NiagaraSTTService | None = None,
    tts: TTSService | None = None,
    tts_model: str | None = None,
    tts_voice: str | None = None,
    language: str | None = None,
    settings: dict | None = None,
    tools: list[FunctionSchema] | None = None,
    settings_store: SettingsStore | None = None,
) -> PipelineTask:
    """Assemble the bilingual Persian/English voice PipelineTask on a WebRTC transport."""
    store = settings_store or get_settings_store(config.project_root)
    effective_settings = dict(settings if settings is not None else store.get_raw())
    active_language = normalize_language(
        language or effective_settings.get("language") or config.language
    )
    effective_settings["language"] = active_language

    provider = str((effective_settings.get("llm") or {}).get("provider") or "local").strip().lower()
    memory = store.read_memory()
    base_prompt = (
        default_system_prompt(active_language)
        if config.system_prompt in (PERSIAN_SYSTEM_PROMPT, ENGLISH_SYSTEM_PROMPT)
        else config.system_prompt
    )
    full_system_prompt = build_harness_system_prompt(
        base_prompt,
        effective_settings,
        memory,
        is_agy=(provider in CLI_PROVIDERS),
        language=active_language,
    )

    if stt is not None:
        stt_service = stt
    elif active_language == "en":
        en_dir = config.en_asr_model_dir or (
            config.project_root / "models" / "asr" / "niagara-84m-batch.en"
        )
        stt_service = NiagaraSTTService(
            model_dir=en_dir,
            sample_rate=config.asr_sample_rate,
            device=config.asr_device,
            bundle=get_shared_niagara_bundle(config),
        )
    else:
        stt_service = ShenavaSTTService(
            model_dir=config.asr_model_dir,
            sample_rate=config.asr_sample_rate,
            num_threads=config.asr_num_threads,
            decoding_method=config.asr_decoding_method,
            max_active_paths=config.asr_max_active_paths,
            recognizer=get_shared_recognizer(config),
        )

    if tts is not None:
        tts_service = tts
    else:
        registry = get_tts_registry(config)
        if tts_model and tts_voice:
            try:
                validate_model_voice(tts_model, tts_voice)
                registry.select(tts_model, tts_voice)
            except KeyError:
                _select_registry_for_language(registry, store, active_language)
        elif not voice_matches_language(
            registry.active_model_id, registry.active_voice_id, active_language
        ):
            _select_registry_for_language(registry, store, active_language)
        tts_service = MultiModelTTSService(
            registry=registry,
            language=active_language,
            sample_rate=config.tts_sample_rate,
            chunk_ms=config.tts_chunk_ms,
        )

    llm_service = create_llm_service(
        config,
        settings=effective_settings,
        system_prompt=full_system_prompt,
    )

    # Use Silero VAD only for Persian turn-taking (no English semantic turn detector),
    # with barge-in interruptions enabled.
    vad_analyzer = SileroVADAnalyzer(
        params=VADParams(
            confidence=config.vad_confidence,
            start_secs=config.vad_start_secs,
            stop_secs=config.vad_stop_secs,
            min_volume=config.vad_min_volume,
        )
    )
    user_turn_strategies = UserTurnStrategies(
        start=[
            VADUserTurnStartStrategy(enable_interruptions=True),
            TranscriptionUserTurnStartStrategy(enable_interruptions=True),
        ],
        stop=[
            SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=0.0),
        ],
    )

    context_tools = (
        ToolsSchema(standard_tools=tools)
        if tools and provider not in CLI_PROVIDERS
        else NOT_GIVEN
    )
    context = LLMContext(
        messages=[{"role": "system", "content": full_system_prompt}],
        tools=context_tools,
    )
    context_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=vad_analyzer,
            user_turn_strategies=user_turn_strategies,
        ),
    )

    context_trimmer = ContextTrimProcessor(max_turns=config.llm_max_history_turns)
    persian_sanitizer = PersianSanitizerProcessor(
        comma_min_chars=config.sanitizer_comma_min_chars,
        language=active_language,
    )

    pipeline = Pipeline(
        [
            transport.input(),
            stt_service,
            context_aggregator.user(),
            context_trimmer,
            llm_service,
            persian_sanitizer,
            tts_service,
            transport.output(),
            context_aggregator.assistant(),
        ]
    )

    return PipelineTask(
        pipeline,
        params=PipelineParams(
            audio_in_sample_rate=config.asr_sample_rate,
            audio_out_sample_rate=config.tts_sample_rate,
            enable_metrics=True,
        ),
        idle_timeout_secs=600,
        idle_timeout_frames=(
            BotSpeakingFrame,
            InterimTranscriptionFrame,
            TranscriptionFrame,
            UserSpeakingFrame,
            UserStartedSpeakingFrame,
            FunctionCallsStartedFrame,
            FunctionCallInProgressFrame,
            FunctionCallResultFrame,
            LLMTextFrame,
            RTVIServerMessageFrame,
        ),
    )


async def bot(runner_args: RunnerArguments) -> None:
    """WebRTC runner entrypoint invoked per client connection."""
    if not isinstance(runner_args, SmallWebRTCRunnerArguments):
        raise TypeError(
            f"Expected SmallWebRTCRunnerArguments, got {type(runner_args).__name__}. "
            "Launch with `-t webrtc`."
        )

    config = PipelineConfig.from_env()
    store = get_settings_store(config.project_root)
    settings = store.get_raw()
    body = runner_args.body if isinstance(runner_args.body, dict) else {}
    req_lang = normalize_language(
        body.get("language") or settings.get("language") or config.language
    )
    settings["language"] = req_lang
    tools = await prepare_session_tools(settings, store)

    transport = SmallWebRTCTransport(
        webrtc_connection=runner_args.webrtc_connection,
        params=build_transport_params(config),
    )
    task = create_pipeline_task(
        transport,
        config,
        tts_model=body.get("tts_model"),
        tts_voice=body.get("tts_voice"),
        language=req_lang,
        settings=settings,
        tools=tools,
        settings_store=store,
    )

    @transport.event_handler("on_client_connected")
    async def on_client_connected(_transport, _connection):
        logger.info("Client connected to Persian Live Voice AI pipeline")

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(_transport, _connection):
        logger.info("Client disconnected; cancelling pipeline task")
        await task.cancel()

    runner = PipelineRunner(handle_sigint=runner_args.handle_sigint)
    await runner.run(task)


def main() -> None:
    """Preload local ASR/active TTS models once and serve the Live Orb WebRTC UI."""
    from persian_voice.server import create_app

    parser = argparse.ArgumentParser(
        description="Bilingual Persian/English Live Voice AI server"
    )
    parser.add_argument(
        "-l",
        "--language",
        choices=("fa", "en"),
        default=None,
        help="Startup voice language ('fa' or 'en')",
    )
    parser.add_argument("--host", default=None, help="Bind host override")
    parser.add_argument("--port", type=int, default=None, help="Bind port override")
    args, _ = parser.parse_known_args()

    config = PipelineConfig.from_env()
    store = get_settings_store(config.project_root)
    if args.language is not None:
        store.update({"language": args.language})

    active_lang = store.get_language()
    registry = get_tts_registry(config)
    selected_model, _ = _select_registry_for_language(registry, store, active_lang)
    if not is_tts_model_installed(config.project_root, selected_model):
        fallback = best_installed_tts_for_language(config.project_root, active_lang)
        if fallback is not None:
            selected_model, fb_voice = registry.select(fallback[0], fallback[1])
            logger.info(
                f"Configured TTS not installed; using available {selected_model}/{fb_voice}"
            )
    if is_tts_model_installed(config.project_root, selected_model):
        registry.preload(selected_model)
    else:
        logger.warning(
            f"TTS model '{selected_model}' is not downloaded yet; skipping preload until setup completes."
        )

    asr_id = asr_model_id_for_language(active_lang)
    if is_asr_model_installed(config.project_root, asr_id):
        if active_lang == "en":
            get_shared_niagara_bundle(config)
        else:
            get_shared_recognizer(config)
    else:
        logger.warning(
            f"ASR model '{asr_id}' is not downloaded yet; open the web UI to run first-time setup."
        )

    host = args.host or config.host
    port = args.port or config.port
    logger.info(f"Live Voice UI (language={active_lang}) ready -> http://{host}:{port}/")
    uvicorn.run(create_app(), host=host, port=port)


if __name__ == "__main__":
    main()
