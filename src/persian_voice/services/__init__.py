"""Custom Pipecat STT and TTS services for Persian voice pipelines."""

from persian_voice.services.ava_tts_service import AvaTTSService
from persian_voice.services.multi_tts_service import MultiModelTTSService
from persian_voice.services.shenava_stt import ShenavaSTTService, get_shared_recognizer
from persian_voice.services.tts_engines import (
    TTS_CATALOG,
    TTSRegistry,
    get_tts_registry,
    validate_model_voice,
)

__all__ = [
    "AvaTTSService",
    "MultiModelTTSService",
    "ShenavaSTTService",
    "TTS_CATALOG",
    "TTSRegistry",
    "get_shared_recognizer",
    "get_tts_registry",
    "validate_model_voice",
]
