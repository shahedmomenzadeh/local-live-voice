#!/usr/bin/env python3
"""End-to-end live verification: Ava TTS -> Shenava ASR -> Unsloth Gemma 4 -> Sanitizer -> Ava TTS."""

from __future__ import annotations

import asyncio
import sys
import time
import uuid
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from persian_voice.env_setup import setup_local_env  # noqa: E402

setup_local_env(PROJECT_ROOT)

from pipecat.frames.frames import (  # noqa: E402
    EndFrame,
    ErrorFrame,
    Frame,
    LLMContextFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.pipeline.pipeline import Pipeline  # noqa: E402
from pipecat.pipeline.runner import PipelineRunner  # noqa: E402
from pipecat.pipeline.task import PipelineParams, PipelineTask  # noqa: E402
from pipecat.processors.aggregators.llm_context import LLMContext  # noqa: E402
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor  # noqa: E402

from persian_voice.config import PipelineConfig  # noqa: E402
from persian_voice.pipeline import (  # noqa: E402
    create_llm_service,
    get_shared_ava_model,
    get_shared_recognizer,
)
from persian_voice.processors.persian_sanitizer import (  # noqa: E402
    ContextTrimProcessor,
    PersianSanitizerProcessor,
)
from persian_voice.services.ava_tts_service import AvaTTSService  # noqa: E402
from persian_voice.services.shenava_stt import ShenavaSTTService  # noqa: E402


def _resample_linear(samples: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or samples.size == 0:
        return samples
    duration = samples.size / float(src_sr)
    dst_len = max(1, int(round(duration * dst_sr)))
    src_x = np.linspace(0.0, 1.0, num=samples.size, endpoint=False)
    dst_x = np.linspace(0.0, 1.0, num=dst_len, endpoint=False)
    return np.interp(dst_x, src_x, samples).astype(np.float32)


class _FrameCollector(FrameProcessor):
    def __init__(self) -> None:
        super().__init__()
        self.frames: list[Frame] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        self.frames.append(frame)
        await self.push_frame(frame, direction)


async def run_e2e() -> None:
    config = PipelineConfig.from_env(PROJECT_ROOT)
    recognizer = get_shared_recognizer(config)
    ava_model = get_shared_ava_model(config)

    stt = ShenavaSTTService(
        model_dir=config.asr_model_dir,
        sample_rate=config.asr_sample_rate,
        num_threads=config.asr_num_threads,
        decoding_method=config.asr_decoding_method,
        max_active_paths=config.asr_max_active_paths,
        recognizer=recognizer,
    )
    tts = AvaTTSService(
        model_id=config.tts_model_id,
        device=config.tts_device,
        sample_rate=config.tts_sample_rate,
        chunk_ms=config.tts_chunk_ms,
        ava_model=ava_model,
    )

    # 1. Generate synthetic Persian user speech (24 kHz -> 16 kHz PCM16)
    user_prompt_text = "سلام، حالت چطوره؟ یک جمله کوتاه بگو."
    synth_frames = [
        f async for f in tts.run_tts(user_prompt_text, context_id=str(uuid.uuid4())) if f
    ]
    pcm24 = b"".join(f.audio for f in synth_frames if isinstance(f, TTSAudioRawFrame))
    samples_24k = np.frombuffer(pcm24, dtype="<i2").astype(np.float32) / 32768.0
    samples_16k = _resample_linear(samples_24k, 24000, 16000)
    pcm16_bytes = (np.clip(samples_16k, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()

    # 2. Transcribe with ShenavaSTTService
    t_asr0 = time.perf_counter()
    asr_frames = [f async for f in stt.run_stt(pcm16_bytes) if isinstance(f, TranscriptionFrame)]
    asr_elapsed = time.perf_counter() - t_asr0
    assert asr_frames, "ShenavaSTTService produced no TranscriptionFrame"
    transcript = asr_frames[0].text.strip()
    assert transcript, "ShenavaSTTService returned empty transcript"
    print(f"[ASR] ({asr_elapsed:.2f}s) Transcript: {transcript}")

    # 3. Run ContextTrimProcessor -> OpenAILLMService -> PersianSanitizerProcessor -> AvaTTSService
    llm = create_llm_service(config)
    trimmer = ContextTrimProcessor(max_turns=config.llm_max_history_turns)
    sanitizer = PersianSanitizerProcessor(comma_min_chars=config.sanitizer_comma_min_chars)
    collector = _FrameCollector()

    pipeline = Pipeline([trimmer, llm, sanitizer, tts, collector])
    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            audio_in_sample_rate=config.asr_sample_rate,
            audio_out_sample_rate=config.tts_sample_rate,
            enable_metrics=True,
        ),
    )

    context = LLMContext(
        messages=[
            {"role": "system", "content": config.system_prompt},
            {"role": "user", "content": transcript},
        ]
    )

    t_pipe0 = time.perf_counter()
    await task.queue_frames([LLMContextFrame(context=context), EndFrame()])
    runner = PipelineRunner(handle_sigint=False)
    await runner.run(task)
    pipe_elapsed = time.perf_counter() - t_pipe0

    errors = [f for f in collector.frames if isinstance(f, ErrorFrame)]
    assert not errors, f"Pipeline emitted ErrorFrame(s): {errors}"

    tts_texts = [f.text for f in collector.frames if isinstance(f, TTSTextFrame)]
    audio_frames = [f for f in collector.frames if isinstance(f, TTSAudioRawFrame)]
    started = [f for f in collector.frames if isinstance(f, TTSStartedFrame)]
    stopped = [f for f in collector.frames if isinstance(f, TTSStoppedFrame)]

    assert started, "Missing TTSStartedFrame"
    assert stopped, "Missing TTSStoppedFrame"
    assert audio_frames, "Missing TTSAudioRawFrame audio output"

    out_pcm = b"".join(f.audio for f in audio_frames)
    out_secs = (len(out_pcm) / 2) / float(config.tts_sample_rate)
    reply_text = " ".join(t.strip() for t in tts_texts if t.strip())
    assert reply_text, "Sanitized LLM reply was empty"
    assert out_secs > 0.2, f"Output audio too short: {out_secs:.3f}s"

    print(f"[LLM+Sanitizer+TTS] ({pipe_elapsed:.2f}s) Reply: {reply_text}")
    print(
        f"[Audio Out] chunks={len(audio_frames)}, bytes={len(out_pcm)}, "
        f"sample_rate={audio_frames[0].sample_rate} Hz, duration={out_secs:.2f}s"
    )
    print("E2E_VERIFICATION_OK")


def main() -> None:
    asyncio.run(run_e2e())


if __name__ == "__main__":
    main()
