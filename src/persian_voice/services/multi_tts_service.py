"""TTSService routing synthesis to the selected Persian or English TTS engine."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator

from loguru import logger
from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService, TextAggregationMode
from pipecat.transcriptions.language import Language
from pipecat.utils.tracing.service_decorators import traced_tts

from persian_voice.config import normalize_language
from persian_voice.services.tts_engines import (
    SAMPLE_RATE,
    TTSRegistry,
    validate_model_voice,
)
from persian_voice.text_norm import replace_persian_numbers


class MultiModelTTSService(TTSService):
    """Switchable 24 kHz Persian/English TTSService backed by TTSRegistry."""

    def __init__(
        self,
        *,
        registry: TTSRegistry,
        model_id: str | None = None,
        voice_id: str | None = None,
        language: str = "fa",
        sample_rate: int = SAMPLE_RATE,
        chunk_ms: int = 100,
        **kwargs,
    ):
        chosen_model = model_id or registry.active_model_id
        chosen_voice = voice_id or registry.active_voice_id
        validate_model_voice(chosen_model, chosen_voice)
        norm_lang = normalize_language(language)

        super().__init__(
            text_aggregation_mode=TextAggregationMode.TOKEN,
            push_start_frame=True,
            push_stop_frames=True,
            sample_rate=sample_rate,
            settings=TTSSettings(model=chosen_model, voice=chosen_voice, language=norm_lang),
            **kwargs,
        )
        self._registry = registry
        self._model_id = chosen_model
        self._voice_id = chosen_voice
        self._language = norm_lang
        samples_per_chunk = max(1, int(sample_rate * (chunk_ms / 1000.0)))
        self._chunk_bytes = samples_per_chunk * 2
        self._registry.register_listener(self)

    @property
    def active_model_id(self) -> str:
        return self._model_id

    @property
    def active_voice_id(self) -> str:
        return self._voice_id

    def set_voice(self, model_id: str, voice_id: str) -> None:
        """Switch model and speaker voice dynamically for subsequent utterances."""
        validate_model_voice(model_id, voice_id)
        self._model_id = model_id
        self._voice_id = voice_id

    def can_generate_metrics(self) -> bool:
        return True

    def language_to_service_language(self, language: Language) -> str | None:
        if language == Language.EN:
            return "en"
        return "fa"

    async def cleanup(self) -> None:
        self._registry.unregister_listener(self)
        await super().cleanup()

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        """Synthesize a Persian text clause using the currently selected engine & voice."""
        clean_text = text.strip()
        if not clean_text:
            return
        if self._language == "fa":
            clean_text = replace_persian_numbers(clean_text).strip()
            if not clean_text:
                return

        standalone = not self.audio_context_available(context_id)

        try:
            await self.start_tts_usage_metrics(clean_text)
            pcm_bytes, sr = await asyncio.to_thread(
                self._registry.synthesize_pcm16,
                self._model_id,
                self._voice_id,
                clean_text,
            )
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
            logger.error(
                f"MultiModelTTSService failed ({self._model_id}/{self._voice_id}) "
                f"for {clean_text!r}: {exc}"
            )
            yield ErrorFrame(error=f"TTS error: {exc}")
        finally:
            await self.stop_ttfb_metrics()
