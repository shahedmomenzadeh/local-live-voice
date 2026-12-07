"""Custom Pipecat STTService backed by abr-ai/niagara-84m-batch.en via isolated worker."""

from __future__ import annotations

import asyncio
import atexit
import base64
import json
import os
import subprocess
import sys
import threading
from collections.abc import AsyncGenerator
from pathlib import Path

import numpy as np
from loguru import logger
from pipecat.frames.frames import ErrorFrame, Frame, TranscriptionFrame
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.transcriptions.language import Language
from pipecat.utils.time import time_now_iso8601

from persian_voice.env_setup import find_project_root, setup_local_env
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
    "niagara-84m-batch.en-cpu.pt2",
)


def _resample_linear_1d(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate or samples.size == 0:
        return samples
    dst_len = max(1, int(round(samples.shape[0] * (dst_rate / float(src_rate)))))
    x_old = np.linspace(0.0, 1.0, num=samples.shape[0], endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=dst_len, endpoint=False)
    return np.interp(x_new, x_old, samples).astype(np.float32)


def _find_worker_python(model_dir: Path) -> Path:
    candidates: list[Path] = []
    for base in (find_project_root(), *model_dir.resolve().parents):
        cand = base / ".cache" / "niagara-venv" / "bin" / "python"
        if cand.exists():
            return cand
        candidates.append(cand)
    return Path(sys.executable)


class NiagaraASRBundle:
    """Thread-safe client to a persistent Niagara-84M worker running in `.cache/niagara-venv`."""

    def __init__(
        self,
        *,
        model_dir: Path,
        device: str = "cpu",
        python_bin: Path | None = None,
    ):
        self.model_dir = Path(model_dir).resolve()
        self.requested_device = (device or "cpu").strip().lower()
        self.python_bin = python_bin or _find_worker_python(self.model_dir)
        self.worker_script = Path(__file__).resolve().with_name("niagara_worker.py")
        self.lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self.device = "cpu"
        self._start_worker()
        atexit.register(self.close)

    @classmethod
    def from_dir(cls, model_dir: Path | str, *, device: str = "auto") -> "NiagaraASRBundle":
        path = Path(model_dir).resolve()
        missing = [name for name in _REQUIRED_ARTIFACTS if not (path / name).exists()]
        if missing:
            raise FileNotFoundError(
                f"Missing Niagara ASR artifacts in {path}: {missing}. "
                "Run `uv run python scripts/download_models.py` first."
            )
        worker_dev = "cpu" if (device or "auto").strip().lower() in ("auto", "cpu") else device
        return cls(model_dir=path, device=worker_dev)

    def _build_worker_env(self) -> dict[str, str]:
        root = find_project_root()
        setup_local_env(root, load_dotenv_file=False)
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        return env

    def _start_worker(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return

        logger.info(
            f"Starting Niagara ASR worker ({self.python_bin} -> {self.model_dir}, device={self.requested_device})"
        )
        proc = subprocess.Popen(
            [
                str(self.python_bin),
                "-u",
                str(self.worker_script),
                str(self.model_dir),
                self.requested_device,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=self._build_worker_env(),
        )
        self._proc = proc
        assert proc.stdout is not None
        ready_line = proc.stdout.readline().strip()
        if not ready_line:
            stderr_tail = (proc.stderr.read() if proc.stderr else "").strip()
            self.close()
            raise RuntimeError(
                f"Niagara worker exited before reporting ready. stderr: {stderr_tail}"
            )
        try:
            info = json.loads(ready_line)
        except json.JSONDecodeError as exc:
            stderr_tail = (proc.stderr.read() if proc.stderr else "").strip()
            self.close()
            raise RuntimeError(
                f"Invalid Niagara worker handshake {ready_line!r}: {stderr_tail}"
            ) from exc

        if not info.get("ready"):
            err = info.get("error") or "unknown startup error"
            self.close()
            raise RuntimeError(f"Niagara worker failed to initialize: {err}")

        self.device = str(info.get("device") or self.requested_device)
        logger.info(
            f"Niagara ASR worker ready (device={self.device}, torch={info.get('torch_version')})"
        )

    def close(self) -> None:
        """Terminate the persistent Niagara worker subprocess."""
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
        except Exception:
            pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)

    def _send_request(self, pcm_b64: str) -> str:
        proc = self._proc
        if proc is None or proc.poll() is not None or proc.stdin is None or proc.stdout is None:
            raise RuntimeError("Niagara worker is not running")
        payload = json.dumps({"pcm_b64": pcm_b64, "sample_rate": NIAGARA_SAMPLE_RATE})
        proc.stdin.write(payload + "\n")
        proc.stdin.flush()
        resp_line = proc.stdout.readline().strip()
        if not resp_line:
            stderr_tail = (proc.stderr.read() if proc.stderr else "").strip()
            raise RuntimeError(f"Niagara worker closed stdout unexpectedly: {stderr_tail}")
        resp = json.loads(resp_line)
        if "error" in resp:
            raise RuntimeError(str(resp["error"]))
        return str(resp.get("text") or "").strip()

    def transcribe(self, samples: np.ndarray, sample_rate: int = NIAGARA_SAMPLE_RATE) -> str:
        """Transcribe a mono float32 waveform into lowercase English text."""
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return ""
        if sample_rate != NIAGARA_SAMPLE_RATE:
            arr = _resample_linear_1d(arr, sample_rate, NIAGARA_SAMPLE_RATE)
        pcm_b64 = base64.b64encode(np.ascontiguousarray(arr, dtype="<f4").tobytes()).decode("ascii")

        with self.lock:
            try:
                if self._proc is None or self._proc.poll() is not None:
                    self._start_worker()
                return self._send_request(pcm_b64)
            except Exception as first_exc:
                logger.warning(f"Niagara worker request failed ({first_exc}); restarting once.")
                self.close()
                self._start_worker()
                return self._send_request(pcm_b64)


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
