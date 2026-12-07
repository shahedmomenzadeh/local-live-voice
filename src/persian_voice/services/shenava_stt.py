"""Custom Pipecat STTService backed by Shenava-Rizeh v1.6 (sherpa-onnx CPU)."""

from __future__ import annotations

import asyncio
import io
import threading
from collections.abc import AsyncGenerator
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf
from loguru import logger
from pipecat.frames.frames import ErrorFrame, Frame, TranscriptionFrame
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.transcriptions.language import Language
from pipecat.utils.time import time_now_iso8601


class ShenavaSTTService(SegmentedSTTService):
    """Offline transducer Persian/English ASR using sherpa-onnx on CPU."""

    def __init__(
        self,
        *,
        model_dir: Path | str,
        sample_rate: int = 16000,
        num_threads: int = 2,
        decoding_method: str = "modified_beam_search",
        max_active_paths: int = 4,
        recognizer: sherpa_onnx.OfflineRecognizer | None = None,
        **kwargs,
    ):
        super().__init__(
            sample_rate=sample_rate,
            settings=STTSettings(model="shenava-rizeh-v1.6", language="fa"),
            ttfs_p99_latency=kwargs.pop("ttfs_p99_latency", 0.25),
            **kwargs,
        )
        self._model_dir = Path(model_dir)
        self._target_sample_rate = sample_rate

        if recognizer is not None:
            self._recognizer = recognizer
            return

        encoder = self._model_dir / "encoder.int8.onnx"
        decoder = self._model_dir / "decoder.int8.onnx"
        joiner = self._model_dir / "joiner.int8.onnx"
        tokens = self._model_dir / "tokens.txt"

        missing = [str(p) for p in (encoder, decoder, joiner, tokens) if not p.exists()]
        if missing:
            raise FileNotFoundError(
                f"Missing Shenava-Rizeh ASR artifacts: {missing}. "
                "Run `uv run python scripts/download_models.py` first."
            )

        logger.info(
            f"Loading Shenava-Rizeh sherpa-onnx recognizer from {self._model_dir} "
            f"(threads={num_threads}, decoding={decoding_method})"
        )
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(encoder),
            decoder=str(decoder),
            joiner=str(joiner),
            tokens=str(tokens),
            num_threads=num_threads,
            sample_rate=sample_rate,
            decoding_method=decoding_method,
            max_active_paths=max_active_paths,
            provider="cpu",
        )

    @property
    def wants_wav_segments(self) -> bool:
        """Receive raw 16-bit PCM segments directly instead of WAV containers."""
        return False

    @property
    def segment_sample_rate(self) -> int:
        """Receive speech segments resampled to the recognizer's 16 kHz rate."""
        return self._target_sample_rate

    def can_generate_metrics(self) -> bool:
        return True

    @staticmethod
    def _decode_audio(audio: bytes, default_sample_rate: int) -> tuple[np.ndarray, int]:
        """Decode either a RIFF WAV buffer or raw int16 PCM bytes into mono float32."""
        if audio[:4] == b"RIFF":
            samples, sr = sf.read(io.BytesIO(audio), dtype="float32", always_2d=False)
            samples = np.asarray(samples, dtype=np.float32)
            if samples.ndim > 1:
                samples = samples.mean(axis=1)
            return np.ascontiguousarray(samples, dtype=np.float32), int(sr)

        usable_len = len(audio) - (len(audio) % 2)
        if usable_len <= 0:
            return np.empty(0, dtype=np.float32), default_sample_rate
        pcm16 = np.frombuffer(audio[:usable_len], dtype="<i2")
        samples = (pcm16.astype(np.float32) / 32768.0).clip(-1.0, 1.0)
        return np.ascontiguousarray(samples, dtype=np.float32), default_sample_rate

    def _transcribe_sync(self, samples: np.ndarray, sample_rate: int) -> str:
        if samples.size == 0:
            return ""
        stream = self._recognizer.create_stream()
        stream.accept_waveform(sample_rate, samples)
        self._recognizer.decode_stream(stream)
        return stream.result.text.strip()

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        """Transcribe a segmented speech utterance into a TranscriptionFrame."""
        if not audio:
            return

        try:
            await self.start_processing_metrics()
            samples, sr = self._decode_audio(audio, self._target_sample_rate)
            if samples.size == 0:
                return
            text = await asyncio.to_thread(self._transcribe_sync, samples, sr)
        except Exception as exc:
            logger.error(f"ShenavaSTTService transcription failed: {exc}")
            yield ErrorFrame(error=f"ShenavaSTTService error: {exc}")
            return
        finally:
            await self.stop_processing_metrics()

        if text:
            user_id = getattr(self, "_user_id", "") or "user"
            yield TranscriptionFrame(
                text=text,
                user_id=user_id,
                timestamp=time_now_iso8601(),
                language=Language.FA,
                finalized=True,
            )


_SHARED_RECOGNIZER: sherpa_onnx.OfflineRecognizer | None = None
_RECOGNIZER_LOCK = threading.Lock()


def get_shared_recognizer(config) -> sherpa_onnx.OfflineRecognizer:
    """Load the Shenava-Rizeh sherpa-onnx recognizer once and reuse across sessions."""
    global _SHARED_RECOGNIZER
    if _SHARED_RECOGNIZER is None:
        with _RECOGNIZER_LOCK:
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
