"""Main Pipecat pipeline assembly and SmallWebRTC runner entrypoint."""

from __future__ import annotations

from persian_voice.env_setup import setup_local_env

# Must execute before importing torch, transformers, huggingface_hub, ava_tts, or pipecat.
setup_local_env()

import os  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import sherpa_onnx  # noqa: E402
from ava_tts import Ava  # noqa: E402
from loguru import logger  # noqa: E402
from pipecat.audio.vad.silero import SileroVADAnalyzer  # noqa: E402
from pipecat.audio.vad.vad_analyzer import VADParams  # noqa: E402
from pipecat.pipeline.pipeline import Pipeline  # noqa: E402
from pipecat.pipeline.runner import PipelineRunner  # noqa: E402
from pipecat.pipeline.task import PipelineParams, PipelineTask  # noqa: E402
from pipecat.processors.aggregators.llm_context import LLMContext  # noqa: E402
from pipecat.processors.aggregators.llm_response_universal import (  # noqa: E402
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.runner.run import main as pipecat_runner_main  # noqa: E402
from pipecat.runner.types import RunnerArguments, SmallWebRTCRunnerArguments  # noqa: E402
from pipecat.services.openai.llm import OpenAILLMService  # noqa: E402
from pipecat.transports.base_transport import BaseTransport, TransportParams  # noqa: E402
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport  # noqa: E402
from pipecat.turns.user_start import (  # noqa: E402
    TranscriptionUserTurnStartStrategy,
    VADUserTurnStartStrategy,
)
from pipecat.turns.user_stop import SpeechTimeoutUserTurnStopStrategy  # noqa: E402
from pipecat.turns.user_turn_strategies import UserTurnStrategies  # noqa: E402

from persian_voice.config import PipelineConfig  # noqa: E402
from persian_voice.processors.persian_sanitizer import (  # noqa: E402
    ContextTrimProcessor,
    PersianSanitizerProcessor,
)
from persian_voice.services.ava_tts_service import AvaTTSService  # noqa: E402
from persian_voice.services.shenava_stt import ShenavaSTTService  # noqa: E402

_SHARED_RECOGNIZER: sherpa_onnx.OfflineRecognizer | None = None
_SHARED_AVA_MODEL: Ava | None = None


def get_shared_recognizer(config: PipelineConfig) -> sherpa_onnx.OfflineRecognizer:
    """Load the Shenava-Rizeh sherpa-onnx recognizer once and reuse across sessions."""
    global _SHARED_RECOGNIZER
    if _SHARED_RECOGNIZER is None:
        stt = ShenavaSTTService(
            model_dir=config.asr_model_dir,
            sample_rate=config.asr_sample_rate,
            num_threads=config.asr_num_threads,
            decoding_method=config.asr_decoding_method,
            max_active_paths=config.asr_max_active_paths,
        )
        _SHARED_RECOGNIZER = stt._recognizer
    return _SHARED_RECOGNIZER


def get_shared_ava_model(config: PipelineConfig) -> Ava:
    """Load Ava-82M once and reuse the model instance across all utterances and sessions."""
    global _SHARED_AVA_MODEL
    if _SHARED_AVA_MODEL is None:
        cache_dir = Path(os.environ["AVA_CACHE_DIR"])
        cache_dir.mkdir(parents=True, exist_ok=True)
        logger.info(
            f"Preloading singleton Ava-82M ({config.tts_model_id}, device={config.tts_device})"
        )
        _SHARED_AVA_MODEL = Ava.from_pretrained(
            config.tts_model_id,
            device=config.tts_device,
            cache_dir=cache_dir,
        )
    return _SHARED_AVA_MODEL


def build_transport_params(config: PipelineConfig) -> TransportParams:
    """Build 16 kHz in / 24 kHz out TransportParams for WebRTC audio."""
    return TransportParams(
        audio_in_enabled=True,
        audio_in_sample_rate=config.asr_sample_rate,
        audio_out_enabled=True,
        audio_out_sample_rate=config.tts_sample_rate,
    )


def create_llm_service(config: PipelineConfig) -> OpenAILLMService:
    """Create the OpenAI-compatible LLM service configured for low-latency Persian voice."""
    return OpenAILLMService(
        api_key=config.llm_api_key,
        base_url=config.llm_base_url,
        settings=OpenAILLMService.Settings(
            model=config.llm_model,
            temperature=config.llm_temperature,
            max_tokens=config.llm_max_tokens,
            extra={
                "extra_body": {
                    "chat_template_kwargs": {
                        "enable_thinking": config.llm_enable_thinking,
                    }
                }
            },
        ),
    )


def create_pipeline_task(
    transport: BaseTransport,
    config: PipelineConfig,
    *,
    stt: ShenavaSTTService | None = None,
    tts: AvaTTSService | None = None,
) -> PipelineTask:
    """Assemble the Persian voice PipelineTask on top of a Pipecat transport."""
    stt_service = stt or ShenavaSTTService(
        model_dir=config.asr_model_dir,
        sample_rate=config.asr_sample_rate,
        num_threads=config.asr_num_threads,
        decoding_method=config.asr_decoding_method,
        max_active_paths=config.asr_max_active_paths,
        recognizer=get_shared_recognizer(config),
    )

    tts_service = tts or AvaTTSService(
        model_id=config.tts_model_id,
        device=config.tts_device,
        sample_rate=config.tts_sample_rate,
        chunk_ms=config.tts_chunk_ms,
        ava_model=get_shared_ava_model(config),
    )

    llm_service = create_llm_service(config)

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

    context = LLMContext(
        messages=[{"role": "system", "content": config.system_prompt}]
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
        comma_min_chars=config.sanitizer_comma_min_chars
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
    )


async def bot(runner_args: RunnerArguments) -> None:
    """Pipecat runner entrypoint invoked per client connection."""
    if not isinstance(runner_args, SmallWebRTCRunnerArguments):
        raise TypeError(
            f"Expected SmallWebRTCRunnerArguments, got {type(runner_args).__name__}. "
            "Launch with `-t webrtc`."
        )

    config = PipelineConfig.from_env()
    transport = SmallWebRTCTransport(
        webrtc_connection=runner_args.webrtc_connection,
        params=build_transport_params(config),
    )
    task = create_pipeline_task(transport, config)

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
    """Preload local ASR/TTS models once and start the SmallWebRTC runner."""
    config = PipelineConfig.from_env()
    get_shared_recognizer(config)
    get_shared_ava_model(config)

    if len(sys.argv) == 1:
        sys.argv.extend(
            ["-t", "webrtc", "--host", config.host, "--port", str(config.port)]
        )

    pipecat_runner_main()


if __name__ == "__main__":
    main()
