"""Smoke tests for AvaTTSService (24 kHz) and ShenavaSTTService (16 kHz)."""

from __future__ import annotations

import io
import uuid

import numpy as np
import pytest
import soundfile as sf
from pipecat.frames.frames import (
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.pipeline.task import PipelineTask
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.transports.base_transport import BaseTransport

from persian_voice.config import PipelineConfig
from persian_voice.pipeline import build_transport_params, create_pipeline_task
from persian_voice.services.ava_tts_service import AvaTTSService
from persian_voice.services.shenava_stt import ShenavaSTTService


class _StubTransport(BaseTransport):
    def __init__(self):
        super().__init__()
        self._in = FrameProcessor()
        self._out = FrameProcessor()

    def input(self) -> FrameProcessor:
        return self._in

    def output(self) -> FrameProcessor:
        return self._out


def _resample_linear(samples: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or samples.size == 0:
        return samples
    duration = samples.size / float(src_sr)
    dst_len = max(1, int(round(duration * dst_sr)))
    src_x = np.linspace(0.0, 1.0, num=samples.size, endpoint=False)
    dst_x = np.linspace(0.0, 1.0, num=dst_len, endpoint=False)
    return np.interp(dst_x, src_x, samples).astype(np.float32)


@pytest.mark.asyncio
async def test_ava_tts_and_shenava_stt_roundtrip_smoke():
    config = PipelineConfig.from_env()

    tts = AvaTTSService(
        model_id=config.tts_model_id,
        device=config.tts_device,
        sample_rate=config.tts_sample_rate,
        chunk_ms=config.tts_chunk_ms,
    )

    frames = [
        frame
        async for frame in tts.run_tts("سلام، حالت چطوره؟", context_id=str(uuid.uuid4()))
        if frame is not None
    ]

    assert isinstance(frames[0], TTSStartedFrame)
    assert isinstance(frames[-1], TTSStoppedFrame)

    audio_frames = [f for f in frames if isinstance(f, TTSAudioRawFrame)]
    assert len(audio_frames) > 0
    for af in audio_frames:
        assert af.sample_rate == 24000
        assert af.num_channels == 1
        assert len(af.audio) > 0
        assert len(af.audio) % 2 == 0

    pcm24_bytes = b"".join(af.audio for af in audio_frames)
    samples_24k = np.frombuffer(pcm24_bytes, dtype="<i2").astype(np.float32) / 32768.0
    assert samples_24k.size > 2400

    # Resample 24 kHz TTS output -> 16 kHz WAV & raw PCM16 for ShenavaSTTService.
    samples_16k = _resample_linear(samples_24k, 24000, 16000)
    wav_buf = io.BytesIO()
    sf.write(wav_buf, samples_16k, 16000, format="WAV", subtype="PCM_16")
    wav_bytes = wav_buf.getvalue()
    pcm16_bytes = (np.clip(samples_16k, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()

    stt = ShenavaSTTService(
        model_dir=config.asr_model_dir,
        sample_rate=config.asr_sample_rate,
        num_threads=config.asr_num_threads,
        decoding_method=config.asr_decoding_method,
        max_active_paths=config.asr_max_active_paths,
    )

    wav_frames = [f async for f in stt.run_stt(wav_bytes) if f is not None]
    assert len(wav_frames) == 1
    assert isinstance(wav_frames[0], TranscriptionFrame)
    assert wav_frames[0].text.strip() != ""

    pcm_frames = [f async for f in stt.run_stt(pcm16_bytes) if f is not None]
    assert len(pcm_frames) == 1
    assert isinstance(pcm_frames[0], TranscriptionFrame)
    assert pcm_frames[0].text.strip() != ""

    # Verify full pipeline assembly using the loaded services and Silero VAD.
    tparams = build_transport_params(config)
    assert tparams.audio_in_sample_rate == 16000
    assert tparams.audio_out_sample_rate == 24000
    task = create_pipeline_task(_StubTransport(), config, stt=stt, tts=tts)
    assert isinstance(task, PipelineTask)
