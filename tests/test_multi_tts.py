"""Tests for the 5-model Persian & English TTS catalog, synthesis engines, and live voice switching."""

from __future__ import annotations

import uuid

import pytest
from pipecat.frames.frames import TTSAudioRawFrame, TTSStartedFrame, TTSStoppedFrame

from persian_voice.config import PipelineConfig
from persian_voice.services.multi_tts_service import MultiModelTTSService
from persian_voice.services.tts_engines import TTS_CATALOG, get_tts_registry


def test_tts_catalog_has_five_models_and_expected_voices():
    ids = [spec.id for spec in TTS_CATALOG]
    assert ids == ["ava-82m", "tiny-ava", "tiny-voca-persian", "gooya-v2", "kokoro-82m"]

    by_id = {spec.id: spec for spec in TTS_CATALOG}
    assert [v.id for v in by_id["ava-82m"].voices] == ["ava"]
    assert [v.id for v in by_id["tiny-ava"].voices] == ["parisa", "mana", "voa_man", "en_f2"]
    assert [v.id for v in by_id["tiny-voca-persian"].voices] == ["fa_female", "fa_male"]
    assert [v.id for v in by_id["gooya-v2"].voices] == ["gooya"]
    assert [v.id for v in by_id["kokoro-82m"].voices] == [
        "af_heart",
        "af_bella",
        "af_sky",
        "af_nova",
        "am_adam",
        "am_michael",
        "bf_emma",
        "bm_george",
    ]


@pytest.mark.parametrize(
    ("model_id", "voice_id", "phrase"),
    [
        ("tiny-ava", "parisa", "سلام، من پریسا هستم."),
        ("tiny-ava", "voa_man", "سلام، من آریا هستم."),
        ("tiny-ava", "en_f2", "Hello, how can I help you?"),
        ("tiny-voca-persian", "fa_female", "سلام، وقت بخیر."),
        ("tiny-voca-persian", "fa_male", "سلام، حال شما چطور است؟"),
        ("gooya-v2", "gooya", "سلام، امروز هوا خوب است."),
        ("ava-82m", "ava", "سلام، حالت چطوره؟"),
        ("kokoro-82m", "af_heart", "Hello! I am Heart, ready to help."),
        ("kokoro-82m", "am_adam", "Hi there, this is Adam speaking."),
        ("kokoro-82m", "bf_emma", "Good morning, I am Emma."),
        ("kokoro-82m", "bm_george", "Good afternoon, George here."),
    ],
)
def test_all_tts_models_synthesize_24khz_pcm16(model_id: str, voice_id: str, phrase: str):
    config = PipelineConfig.from_env()
    registry = get_tts_registry(config)
    pcm_bytes, sr = registry.synthesize_pcm16(model_id, voice_id, phrase)
    assert sr == 24000
    assert len(pcm_bytes) > 4800
    assert len(pcm_bytes) % 2 == 0


@pytest.mark.asyncio
async def test_multi_model_tts_service_live_voice_switch():
    config = PipelineConfig.from_env()
    registry = get_tts_registry(config)

    service = MultiModelTTSService(
        registry=registry,
        model_id="tiny-ava",
        voice_id="parisa",
    )
    assert service.active_model_id == "tiny-ava"
    assert service.active_voice_id == "parisa"

    # Switching via registry updates the live service immediately.
    registry.select("tiny-voca-persian", "fa_male")
    assert service.active_model_id == "tiny-voca-persian"
    assert service.active_voice_id == "fa_male"

    frames = [
        f
        async for f in service.run_tts("سلام، خوش اومدین.", context_id=str(uuid.uuid4()))
        if f is not None
    ]
    assert isinstance(frames[0], TTSStartedFrame)
    assert isinstance(frames[-1], TTSStoppedFrame)
    audio_frames = [f for f in frames if isinstance(f, TTSAudioRawFrame)]
    assert len(audio_frames) > 0
    assert audio_frames[0].sample_rate == 24000

    # Restore default selection cleanly.
    registry.select("ava-82m", "ava")
    await service.cleanup()
