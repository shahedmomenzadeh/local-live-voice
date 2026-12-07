"""Custom Pipecat STTService backed by abr-ai/niagara-84m-batch.en in-process on GPU/CPU."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from loguru import logger
from pipecat.frames.frames import ErrorFrame, Frame, TranscriptionFrame
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.transcriptions.language import Language
from pipecat.utils.time import time_now_iso8601

from persian_voice.services.shenava_stt import ShenavaSTTService

NIAGARA_SAMPLE_RATE = 16000

_REQUIRED_ARTIFACTS = (
    "config.json",
    "config.py",
    "feature_extraction.py",
    "model.py",
    "sentencepiece_1024.model",
    "tokenization.py",
    "tokenizer_config.json",
)


def _resolve_asr_device(device: str) -> str:
    req = (device or "auto").strip().lower()
    if req == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if req == "cuda" and not torch.cuda.is_available():
        logger.warning("ASR_DEVICE=cuda requested but CUDA unavailable; using CPU.")
        return "cpu"
    return req


def _resample_linear_1d(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate or samples.size == 0:
        return samples
    dst_len = max(1, int(round(samples.shape[0] * (dst_rate / float(src_rate)))))
    x_old = np.linspace(0.0, 1.0, num=samples.shape[0], endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=dst_len, endpoint=False)
    return np.interp(x_new, x_old, samples).astype(np.float32)


@dataclass
class NiagaraASRBundle:
    """Thread-safe in-process Niagara-84M-batch.en bundle with pre-warmed CUDA/CPU .pt2 graph."""

    model_dir: Path
    feature_extractor: object
    model: object
    tokenizer: object
    device: str
    lock: threading.Lock = field(default_factory=threading.Lock)

    @classmethod
    def from_dir(cls, model_dir: Path | str, *, device: str = "auto") -> "NiagaraASRBundle":
        path = Path(model_dir).resolve()
        missing = [name for name in _REQUIRED_ARTIFACTS if not (path / name).exists()]
        if missing:
            raise FileNotFoundError(
                f"Missing Niagara ASR artifacts in {path}: {missing}. "
                "Run `uv run python scripts/download_models.py` first."
            )

        resolved_device = _resolve_asr_device(device)
        expected_pt2 = path / f"niagara-84m-batch.en-{resolved_device}.pt2"
        if not expected_pt2.exists():
            cpu_pt2 = path / "niagara-84m-batch.en-cpu.pt2"
            if resolved_device == "cuda" and cpu_pt2.exists():
                logger.warning(f"Missing {expected_pt2.name}; falling back to CPU Niagara graph.")
                resolved_device = "cpu"
            else:
                raise FileNotFoundError(
                    f"Missing Niagara exported graph: {expected_pt2}. "
                    "Run `uv run python scripts/download_models.py` first."
                )

        from transformers import AutoFeatureExtractor, AutoModel, AutoTokenizer

        logger.info(
            f"Loading Niagara-84M-batch.en from {path} (device={resolved_device}, torch={torch.__version__})"
        )
        feature_extractor = AutoFeatureExtractor.from_pretrained(
            str(path), trust_remote_code=True, local_files_only=True
        )
        model = AutoModel.from_pretrained(
            str(path), trust_remote_code=True, local_files_only=True
        )
        tokenizer = AutoTokenizer.from_pretrained(
            str(path), trust_remote_code=True, local_files_only=True
        )

        bundle = cls(
            model_dir=path,
            feature_extractor=feature_extractor,
            model=model,
            tokenizer=tokenizer,
            device=resolved_device,
        )
        bundle._move_and_warm(resolved_device)
        return bundle

    def _move_and_warm(self, target_device: str) -> None:
        self.model.to(target_device)
        self.feature_extractor.to(target_device)
        try:
            self._run_forward(np.zeros(4000, dtype=np.float32))
            self.device = target_device
        except Exception as exc:
            cpu_pt2 = self.model_dir / "niagara-84m-batch.en-cpu.pt2"
            if target_device == "cuda" and cpu_pt2.exists():
                logger.warning(
                    f"Niagara CUDA graph warmup failed ({exc}); falling back to CPU graph."
                )
                self.model.to("cpu")
                self.feature_extractor.to("cpu")
                self._run_forward(np.zeros(4000, dtype=np.float32))
                self.device = "cpu"
            else:
                raise

    def _run_forward(self, audio_16k: np.ndarray) -> str:
        with torch.inference_mode():
            inputs = self.feature_extractor(audio_16k, sampling_rate=NIAGARA_SAMPLE_RATE)
            outputs = self.model(**inputs)
            decoded = self.tokenizer.decode_from_logits(
                outputs.logits, outputs.attention_mask
            )
            text = decoded[0] if decoded else ""
            return str(text).strip()

    def transcribe(self, samples: np.ndarray, sample_rate: int = NIAGARA_SAMPLE_RATE) -> str:
        """Transcribe a mono float32 waveform into lowercase English text."""
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return ""
        if sample_rate != NIAGARA_SAMPLE_RATE:
            arr = _resample_linear_1d(arr, sample_rate, NIAGARA_SAMPLE_RATE)
        with self.lock:
            return self._run_forward(arr)

    def close(self) -> None:
        """No-op cleanup hook for API compatibility."""
        return None


class NiagaraSTTService(SegmentedSTTService):
    """Offline English SSM ASR backed by abr-ai/niagara-84m-batch.en."""

    def __init__(
        self,
        *,
        model_dir: Path | str,
        sample_rate: int = NIAGARA_SAMPLE_RATE,
        device: str = "auto",
        bundle: NiagaraASRBundle | None = None,
        **kwargs,
    ):
        super().__init__(
            sample_rate=sample_rate,
            settings=STTSettings(model="niagara-84m-batch.en", language="en"),
            ttfs_p99_latency=kwargs.pop("ttfs_p99_latency", 0.15),
            **kwargs,
        )
        self._model_dir = Path(model_dir)
        self._target_sample_rate = sample_rate
        self._bundle = bundle or NiagaraASRBundle.from_dir(self._model_dir, device=device)

    @property
    def wants_wav_segments(self) -> bool:
        """Receive raw 16-bit PCM segments directly instead of WAV containers."""
        return False

    @property
    def segment_sample_rate(self) -> int:
        """Receive speech segments resampled to 16 kHz."""
        return self._target_sample_rate

    def can_generate_metrics(self) -> bool:
        return True

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        """Transcribe a segmented English speech utterance into a TranscriptionFrame."""
        if not audio:
            return

        try:
            await self.start_processing_metrics()
            samples, sr = ShenavaSTTService._decode_audio(audio, self._target_sample_rate)
            if samples.size == 0:
                return
            text = await asyncio.to_thread(self._bundle.transcribe, samples, sr)
        except Exception as exc:
            logger.error(f"NiagaraSTTService transcription failed: {exc}")
            yield ErrorFrame(error=f"NiagaraSTTService error: {exc}")
            return
        finally:
            await self.stop_processing_metrics()

        if text:
            user_id = getattr(self, "_user_id", "") or "user"
            yield TranscriptionFrame(
                text=text,
                user_id=user_id,
                timestamp=time_now_iso8601(),
                language=Language.EN,
                finalized=True,
            )


_SHARED_NIAGARA_BUNDLE: NiagaraASRBundle | None = None
_NIAGARA_LOCK = threading.Lock()


def get_shared_niagara_bundle(config) -> NiagaraASRBundle:
    """Load Niagara-84M-batch.en once and reuse across English voice sessions."""
    global _SHARED_NIAGARA_BUNDLE
    if _SHARED_NIAGARA_BUNDLE is None:
        with _NIAGARA_LOCK:
            if _SHARED_NIAGARA_BUNDLE is None:
                model_dir = getattr(config, "en_asr_model_dir", None) or (
                    Path(config.project_root) / "models" / "asr" / "niagara-84m-batch.en"
                )
                device = getattr(config, "asr_device", "auto")
                _SHARED_NIAGARA_BUNDLE = NiagaraASRBundle.from_dir(
                    model_dir, device=device
                )
    return _SHARED_NIAGARA_BUNDLE
