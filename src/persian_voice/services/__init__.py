"""Custom Pipecat STT, TTS, LLM, and agentic harness services."""

from persian_voice.services.agy_llm_service import AgyLLMService, check_agy_status
from persian_voice.services.ava_tts_service import AvaTTSService
from persian_voice.services.multi_tts_service import MultiModelTTSService
from persian_voice.services.niagara_stt import NiagaraSTTService, get_shared_niagara_bundle
from persian_voice.services.shenava_stt import ShenavaSTTService, get_shared_recognizer
from persian_voice.services.tts_engines import (
    TTS_CATALOG,
    Kokoro82MEngine,
    TTSRegistry,
    default_tts_for_language,
    get_tts_registry,
    validate_model_voice,
    voice_matches_language,
)

__all__ = [
    "AgyLLMService",
    "AvaTTSService",
    "Kokoro82MEngine",
    "MultiModelTTSService",
    "NiagaraSTTService",
    "ShenavaSTTService",
    "TTS_CATALOG",
    "TTSRegistry",
    "check_agy_status",
    "default_tts_for_language",
    "get_shared_niagara_bundle",
    "get_shared_recognizer",
    "get_tts_registry",
    "validate_model_voice",
    "voice_matches_language",
]
