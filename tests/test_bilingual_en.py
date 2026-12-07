"""Tests for bilingual English mode: text norm, sanitizer, prompts, Niagara STT + Kokoro roundtrip."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from pipecat.frames.frames import (
    LLMFullResponseEndFrame,
    LLMTextFrame,
    TranscriptionFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import BaseTransport

from persian_voice.config import ENGLISH_SYSTEM_PROMPT, PipelineConfig
from persian_voice.pipeline import create_pipeline_task
from persian_voice.processors.persian_sanitizer import PersianSanitizerProcessor
from persian_voice.services.harness_tools import build_harness_system_prompt
from persian_voice.services.niagara_stt import (
    NiagaraSTTService,
    get_shared_niagara_bundle,
)
from persian_voice.services.tts_engines import get_tts_registry
from persian_voice.settings_store import SettingsStore
from persian_voice.text_norm import normalize_english_text, normalize_text


class _Recorder(FrameProcessor):
    def __init__(self):
        super().__init__(enable_direct_mode=True)
        self.frames = []

    async def process_frame(self, frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        self.frames.append(frame)


def test_normalize_english_text_preserves_ascii_punctuation():
    raw = "**Hello**, friend? Yes; price is 1,200 [link](https://example.com) 😊!"
    cleaned = normalize_english_text(raw)
    assert cleaned == "Hello, friend? Yes; price is 1,200 link!"
    assert "،" not in cleaned
    assert "؟" not in cleaned
    assert "؛" not in cleaned
    assert normalize_text(raw, language="en") == cleaned


@pytest.mark.asyncio
async def test_sanitizer_english_mode_keeps_english_punctuation():
    sanitizer = PersianSanitizerProcessor(
        comma_min_chars=16, language="en", enable_direct_mode=True
    )
    recorder = _Recorder()
    sanitizer.link(recorder)

    for tok in ["Hello, ", "how are you today? ", "I am great!"]:
        await sanitizer.process_frame(LLMTextFrame(text=tok), FrameDirection.DOWNSTREAM)
    await sanitizer.process_frame(LLMFullResponseEndFrame(), FrameDirection.DOWNSTREAM)

    emitted = [f.text for f in recorder.frames if isinstance(f, LLMTextFrame)]
    assert emitted == ["Hello, how are you today?", "I am great!"]


def test_build_harness_system_prompt_english():
    prompt = build_harness_system_prompt(
        ENGLISH_SYSTEM_PROMPT,
        {"language": "en", "harness": {"enabled": True, "workspace_dir": "/tmp/ws", "memory_enabled": True}},
        {"instructions": "Keep replies concise.", "notes": "Uses Python."},
        language="en",
    )
    assert "conversational spoken English" in prompt
    assert "User standing instructions:" in prompt
    assert "Saved notes:" in prompt


@pytest.mark.asyncio
async def test_niagara_stt_roundtrip_with_kokoro_audio():
    config = PipelineConfig.from_env()
    registry = get_tts_registry(config)
    pcm24k, sr = registry.synthesize_pcm16("kokoro-82m", "af_heart", "Hello, how are you today?")
    assert sr == 24000
    assert len(pcm24k) > 4800

    # Downsample 24 kHz int16 -> 16 kHz int16 matching WebRTC/Silero segment rate.
    samples_24k = np.frombuffer(pcm24k, dtype="<i2").astype(np.float32) / 32768.0
    dst_len = max(1, int(round(samples_24k.size * (16000.0 / 24000.0))))
    x_old = np.linspace(0.0, 1.0, num=samples_24k.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=dst_len, endpoint=False)
    samples_16k = np.interp(x_new, x_old, samples_24k)
    pcm16k = (np.clip(samples_16k, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()

    stt = NiagaraSTTService(
        model_dir=config.en_asr_model_dir,
        sample_rate=16000,
        device=config.asr_device,
        bundle=get_shared_niagara_bundle(config),
    )
    frames = [f async for f in stt.run_stt(pcm16k) if f is not None]
    tx_frames = [f for f in frames if isinstance(f, TranscriptionFrame)]
    assert len(tx_frames) == 1
    assert tx_frames[0].language == Language.EN
    assert "hello" in tx_frames[0].text.lower()


def _flatten_processors(root_pipeline) -> list:
    out = []
    for proc in root_pipeline.processors:
        out.append(proc)
        if isinstance(proc, Pipeline):
            out.extend(_flatten_processors(proc))
    return out


def test_create_pipeline_task_wires_english_mode(tmp_path: Path):
    config = PipelineConfig.from_env()
    store = SettingsStore(tmp_path, settings_path=tmp_path / "settings.json")
    store.update({"language": "en"})

    transport = MagicMock(spec=BaseTransport)
    transport.input.return_value = _Recorder()
    transport.output.return_value = _Recorder()

    task = create_pipeline_task(
        transport,
        config,
        language="en",
        settings_store=store,
    )
    procs = _flatten_processors(task.pipeline)
    assert any(isinstance(p, NiagaraSTTService) for p in procs)
    sanitizers = [p for p in procs if isinstance(p, PersianSanitizerProcessor)]
    assert len(sanitizers) == 1
    assert sanitizers[0]._language == "en"
    get_tts_registry(config).select("ava-82m", "ava")
