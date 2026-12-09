"""Custom TTSService backed by xmanii/Ava-82M (24 kHz Persian Kokoro)."""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Literal

import numpy as np
from ava_tts import Ava
from loguru import logger
from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.services.tts_service import TTSService, TextAggregationMode
from pipecat.transcriptions.language import Language
from pipecat.utils.tracing.service_decorators import traced_tts

from persian_voice.env_setup import setup_local_env
from persian_voice.text_norm import replace_persian_numbers


class AvaTTSService(TTSService):
    """24 kHz Persian speech synthesis using a singleton xmanii/Ava-82M instance."""

    def __init__(
        self,
        *,
        model_id: str = "xmanii/Ava-82M",
        device: Literal["auto", "cpu", "mps", "cuda"] | str = "auto",
        cache_dir: Path | str | None = None,
        sample_rate: int = 24000,
        chunk_ms: int = 100,
        speed: float = 1.0,
        ava_model: Ava | None = None,
        **kwargs,
    ):
        setup_local_env()
        super().__init__(
            # PersianSanitizerProcessor handles clause/sentence chunking upstream.
            text_aggregation_mode=TextAggregationMode.TOKEN,
            push_start_frame=True,
            push_stop_frames=True,
            sample_rate=sample_rate,
            **kwargs,
        )
        self._target_sample_rate = sample_rate
        self._speed = speed
        # Enforce an even byte count for 16-bit mono PCM chunks.
        samples_per_chunk = max(1, int(sample_rate * (chunk_ms / 1000.0)))
        self._chunk_bytes = samples_per_chunk * 2

        resolved_cache = Path(cache_dir) if cache_dir else Path(os.environ["AVA_CACHE_DIR"])
        resolved_cache.mkdir(parents=True, exist_ok=True)

        if ava_model is not None:
            self._ava = ava_model
        else:
            logger.info(f"Loading Ava-82M ({model_id}, device={device}, cache={resolved_cache})")
            self._ava = Ava.from_pretrained(
                model_id,
                device=device,
                cache_dir=resolved_cache,
            )

    def can_generate_metrics(self) -> bool:
        return True

    def language_to_service_language(self, language: Language) -> str | None:
        return "fa"

    def _synthesize_sync(self, text: str) -> tuple[bytes, int]:
        generation = self._ava.generate(text, speed=self._speed)
        audio = np.asarray(generation.audio, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            return b"", int(generation.sample_rate)
        audio = np.clip(audio, -1.0, 1.0)
        pcm16 = (audio * 32767.0).astype("<i2")
        return pcm16.tobytes(), int(generation.sample_rate)

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        """Synthesize a Persian text clause into 24 kHz mono PCM16 audio frames."""
        clean_text = replace_persian_numbers(text.strip()).strip()
        if not clean_text:
            return

        # When called inside a running audio pipeline, TTSService opens/closes
        # the audio context with TTSStartedFrame/TTSStoppedFrame across the turn.
        # When invoked directly (e.g. smoke tests), emit the full frame sequence.
        standalone = not self.audio_context_available(context_id)

        try:
            await self.start_tts_usage_metrics(clean_text)
            pcm_bytes, sr = await asyncio.to_thread(self._synthesize_sync, clean_text)
            await self.stop_ttfb_metrics()

            if not pcm_bytes:
                return

            if standalone:
                yield TTSStartedFrame(context_id=context_id)

            for offset in range(0, len(pcm_bytes), self._chunk_bytes):
                yield TTSAudioRawFrame(
                    audio=pcm_bytes[offset : offset + self._chunk_bytes],
                    sample_rate=sr,
                    num_channels=1,
                    context_id=context_id,
                )

            if standalone:
                yield TTSStoppedFrame(context_id=context_id)
        except Exception as exc:
            logger.error(f"AvaTTSService synthesis failed for {clean_text!r}: {exc}")
            yield ErrorFrame(error=f"AvaTTSService error: {exc}")
        finally:
            await self.stop_ttfb_metrics()
