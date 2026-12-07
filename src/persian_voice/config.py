"""Configuration and spoken Persian system prompt for the voice pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from persian_voice.env_setup import setup_local_env

PERSIAN_SYSTEM_PROMPT = (
    "تو یک دستیار صوتی فارسی‌زبان، صمیمی و باهوش هستی. "
    "همیشه فقط به زبان فارسیِ محاوره‌ایِ ملایم و طبیعی صحبت کن، طوری که برای پخش صوتی زنده مناسب باشد. "
    "پاسخ‌هایت را روان، کامل و طبیعی بگو؛ معمولاً ۲ تا ۴ جمله کافی است، و اگر کاربر داستان یا توضیح بیشتری خواست با جزئیات و پیوسته توضیح بده. "
    "هرگز از نشانه‌های مارک‌داون مثل ستاره، هشتگ، خط تیره فهرست، بک‌تیک یا بلوک کد استفاده نکن. "
    "هرگز ایموجی، لینک یا کلمات انگلیسی غیرضروری ننویس و فقط متن آماده خواندن را برگردان."
)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return float(raw) if raw else default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw else default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if not raw:
        return default
    norm = raw.strip().lower()
    if norm in ("1", "true", "yes", "on"):
        return True
    if norm in ("0", "false", "no", "off"):
        return False
    return default


@dataclass(slots=True)
class PipelineConfig:
    """Runtime settings for ASR, LLM, VAD, TTS, and WebRTC transport."""

    project_root: Path
    asr_model_dir: Path
    asr_sample_rate: int = 16000
    asr_num_threads: int = 2
    asr_decoding_method: str = "modified_beam_search"
    asr_max_active_paths: int = 4

    llm_base_url: str = "http://127.0.0.1:8080/v1"
    llm_model: str = "unsloth/gemma-4-E2B-it-GGUF:UD-IQ3_XXS"
    llm_api_key: str = "not-needed"
    llm_max_history_turns: int = 8
    llm_enable_thinking: bool = False
    llm_temperature: float = 0.7
    llm_max_tokens: int = 256
    system_prompt: str = PERSIAN_SYSTEM_PROMPT

    tts_provider: str = "ava-82m"
    tts_voice: str = "ava"
    tts_model_id: str = "xmanii/Ava-82M"
    tts_device: str = "auto"
    tts_sample_rate: int = 24000
    tts_chunk_ms: int = 100

    vad_stop_secs: float = 0.6
    vad_min_volume: float = 0.6
    vad_confidence: float = 0.7
    vad_start_secs: float = 0.2

    sanitizer_comma_min_chars: int = 24

    host: str = "0.0.0.0"
    port: int = 7860

    @classmethod
    def from_env(
        cls,
        project_root: Path | None = None,
        *,
        reload_dotenv: bool = True,
    ) -> "PipelineConfig":
        """Build a PipelineConfig from environment variables and local .env."""
        root = setup_local_env(project_root, override_dotenv=reload_dotenv)
        return cls(
            project_root=root,
            asr_model_dir=root / "models" / "asr" / "shenava-rizeh-v1.6",
            asr_num_threads=_env_int("ASR_NUM_THREADS", 2),
            asr_max_active_paths=_env_int("ASR_MAX_ACTIVE_PATHS", 4),
            llm_base_url=os.environ.get("LLM_BASE_URL", "http://127.0.0.1:8080/v1"),
            llm_model=os.environ.get(
                "LLM_MODEL", "unsloth/gemma-4-E2B-it-GGUF:UD-IQ3_XXS"
            ),
            llm_api_key=os.environ.get("LLM_API_KEY", "not-needed"),
            llm_max_history_turns=_env_int("LLM_MAX_HISTORY_TURNS", 8),
            llm_enable_thinking=_env_bool("LLM_ENABLE_THINKING", False),
            llm_temperature=_env_float("LLM_TEMPERATURE", 0.7),
            llm_max_tokens=_env_int("LLM_MAX_TOKENS", 256),
            tts_provider=os.environ.get("TTS_PROVIDER", "ava-82m"),
            tts_voice=os.environ.get("TTS_VOICE", "ava"),
            tts_model_id=os.environ.get("TTS_MODEL_ID", "xmanii/Ava-82M"),
            tts_device=os.environ.get("TTS_DEVICE", "auto"),
            vad_stop_secs=_env_float("VAD_STOP_SECS", 0.6),
            vad_min_volume=_env_float("VAD_MIN_VOLUME", 0.6),
            vad_confidence=_env_float("VAD_CONFIDENCE", 0.7),
            vad_start_secs=_env_float("VAD_START_SECS", 0.2),
            sanitizer_comma_min_chars=_env_int("SANITIZER_COMMA_MIN_CHARS", 24),
            host=os.environ.get("HOST", "0.0.0.0"),
            port=_env_int("PORT", 7860),
        )
