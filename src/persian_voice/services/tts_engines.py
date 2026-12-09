"""Unified multi-model Persian & English TTS catalog, lazy engines, and sample cache."""

from __future__ import annotations

import os
import re
import sys
import threading
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from loguru import logger

from persian_voice.env_setup import setup_local_env

setup_local_env()

SAMPLE_RATE = 24000
PERSIAN_SAMPLE_TEXT = "سلام! من دستیار صوتی فارسی شما هستم. چطور می‌تونم کمکتون کنم؟"
ENGLISH_SAMPLE_TEXT = "Hello! I am Maya, your live voice assistant. How can I help you today?"

_TINY_VOCA_G2P_REV = "3f6994c82e52628fe948102a7009d281fc9aa99d"


@dataclass(frozen=True, slots=True)
class VoiceInfo:
    """Metadata for an individual speaker voice within a TTS model."""

    id: str
    name: str
    gender: str
    language: str
    description: str
    accent_color: str
    sample_text: str


@dataclass(frozen=True, slots=True)
class TTSModelSpec:
    """Metadata for a supported TTS model."""

    id: str
    name: str
    short_name: str
    description: str
    params_label: str
    voices: tuple[VoiceInfo, ...]
    languages: tuple[str, ...] = ("fa",)
    repo_id: str = ""
    model_card_url: str = ""
    size_label: str = ""


TTS_CATALOG: tuple[TTSModelSpec, ...] = (
    TTSModelSpec(
        id="ava-82m",
        name="Ava 82M",
        short_name="Ava 82M",
        description="High-expressiveness Persian Kokoro 82M with Homo-GE2PE",
        params_label="82M · GPU/CPU",
        repo_id="xmanii/Ava-82M",
        model_card_url="https://huggingface.co/xmanii/Ava-82M",
        size_label="~350 MB",
        voices=(
            VoiceInfo(
                id="ava",
                name="Ava",
                gender="Female",
                language="FA",
                description="Warm expressive Persian voice",
                accent_color="#38bdf8",
                sample_text=PERSIAN_SAMPLE_TEXT,
            ),
        ),
    ),
    TTSModelSpec(
        id="tiny-ava",
        name="Tiny-Ava v2",
        short_name="Tiny-Ava v2",
        description="Ultra-fast bilingual Persian + English ONNX synthesizer",
        params_label="8.2M · ONNX",
        languages=("fa", "en"),
        repo_id="mehdi-hf/tiny-ava",
        model_card_url="https://huggingface.co/mehdi-hf/tiny-ava",
        size_label="~90 MB (+G2P)",
        voices=(
            VoiceInfo(
                id="parisa",
                name="Parisa",
                gender="Female",
                language="FA+EN",
                description="Crisp bilingual Persian & English",
                accent_color="#60a5fa",
                sample_text=PERSIAN_SAMPLE_TEXT,
            ),
            VoiceInfo(
                id="mana",
                name="Mana",
                gender="Female",
                language="FA+EN",
                description="Natural studio human voice",
                accent_color="#818cf8",
                sample_text=PERSIAN_SAMPLE_TEXT,
            ),
            VoiceInfo(
                id="voa_man",
                name="Aria",
                gender="Male",
                language="FA",
                description="Clear Persian male voice",
                accent_color="#0ea5e9",
                sample_text=PERSIAN_SAMPLE_TEXT,
            ),
            VoiceInfo(
                id="en_f2",
                name="Maya",
                gender="Female",
                language="EN",
                description="Natural English female voice",
                accent_color="#a78bfa",
                sample_text=ENGLISH_SAMPLE_TEXT,
            ),
        ),
    ),
    TTSModelSpec(
        id="tiny-voca-persian",
        name="Tiny-Voca Persian",
        short_name="Tiny-Voca",
        description="Lightweight multi-speaker Persian model with male & female voices",
        params_label="4.5M · PyTorch",
        repo_id="oddadmix/tiny-voca-persian",
        model_card_url="https://huggingface.co/oddadmix/tiny-voca-persian",
        size_label="~80 MB (+G2P)",
        voices=(
            VoiceInfo(
                id="fa_female",
                name="Sara",
                gender="Female",
                language="FA",
                description="Fast lightweight Persian female",
                accent_color="#22d3ee",
                sample_text=PERSIAN_SAMPLE_TEXT,
            ),
            VoiceInfo(
                id="fa_male",
                name="Reza",
                gender="Male",
                language="FA",
                description="Fast lightweight Persian male",
                accent_color="#3b82f6",
                sample_text=PERSIAN_SAMPLE_TEXT,
            ),
        ),
    ),
    TTSModelSpec(
        id="gooya-v2",
        name="Gooya v2",
        short_name="Gooya v2",
        description="Contextual GrainSpeech + HiFi-GAN vocoder trained for Persian",
        params_label="9.4M · HiFi-GAN",
        repo_id="Reza2kn/Gooya-RizehPizeh-v2-exp",
        model_card_url="https://huggingface.co/Reza2kn/Gooya-RizehPizeh-v2-exp",
        size_label="~120 MB",
        voices=(
            VoiceInfo(
                id="gooya",
                name="Gooya",
                gender="Female",
                language="FA",
                description="Smooth contextual HiFi-GAN voice",
                accent_color="#2dd4bf",
                sample_text=PERSIAN_SAMPLE_TEXT,
            ),
        ),
    ),
    TTSModelSpec(
        id="kokoro-82m",
        name="Kokoro 82M",
        short_name="Kokoro 82M",
        description="Expressive 82M English neural TTS with US & British voices",
        params_label="82M · EN US/UK",
        languages=("en",),
        repo_id="hexgrad/Kokoro-82M",
        model_card_url="https://huggingface.co/hexgrad/Kokoro-82M",
        size_label="~330 MB",
        voices=(
            VoiceInfo(
                id="af_heart",
                name="Heart",
                gender="Female",
                language="EN-US",
                description="Warm, expressive American female",
                accent_color="#38bdf8",
                sample_text="Hello! I am Heart, your live English voice assistant. How can I help you today?",
            ),
            VoiceInfo(
                id="af_bella",
                name="Bella",
                gender="Female",
                language="EN-US",
                description="Clear, friendly American female",
                accent_color="#60a5fa",
                sample_text="Hi there! I'm Bella. Ask me anything and let's get started.",
            ),
            VoiceInfo(
                id="af_sky",
                name="Sky",
                gender="Female",
                language="EN-US",
                description="Bright, airy American female",
                accent_color="#22d3ee",
                sample_text="Hello! This is Sky. I'm ready whenever you are.",
            ),
            VoiceInfo(
                id="af_nova",
                name="Nova",
                gender="Female",
                language="EN-US",
                description="Smooth, confident American female",
                accent_color="#818cf8",
                sample_text="Hey! I'm Nova, ready to help you think, code, and explore.",
            ),
            VoiceInfo(
                id="am_adam",
                name="Adam",
                gender="Male",
                language="EN-US",
                description="Deep, balanced American male",
                accent_color="#3b82f6",
                sample_text="Hello! I'm Adam, your voice assistant. What are we working on today?",
            ),
            VoiceInfo(
                id="am_michael",
                name="Michael",
                gender="Male",
                language="EN-US",
                description="Natural, conversational American male",
                accent_color="#0ea5e9",
                sample_text="Hi, I'm Michael. Feel free to speak naturally and interrupt anytime.",
            ),
            VoiceInfo(
                id="bf_emma",
                name="Emma",
                gender="Female",
                language="EN-GB",
                description="Crisp, warm British female",
                accent_color="#a78bfa",
                sample_text="Hello! I'm Emma, your British English voice assistant. How may I assist you?",
            ),
            VoiceInfo(
                id="bm_george",
                name="George",
                gender="Male",
                language="EN-GB",
                description="Classic, articulate British male",
                accent_color="#2dd4bf",
                sample_text="Good day! I'm George. Let me know what you'd like to discuss or build.",
            ),
        ),
    ),
)

_MODEL_INDEX: dict[str, TTSModelSpec] = {spec.id: spec for spec in TTS_CATALOG}


def validate_model_voice(model_id: str, voice_id: str) -> tuple[TTSModelSpec, VoiceInfo]:
    """Validate and resolve a (model_id, voice_id) pair against TTS_CATALOG."""
    spec = _MODEL_INDEX.get(model_id)
    if spec is None:
        raise KeyError(f"Unknown TTS model: {model_id!r}")
    for voice in spec.voices:
        if voice.id == voice_id:
            return spec, voice
    raise KeyError(f"Unknown voice {voice_id!r} for TTS model {model_id!r}")


def default_tts_for_language(language: str) -> tuple[str, str]:
    """Return the default (model_id, voice_id) pair for 'fa' or 'en'."""
    if (language or "").strip().lower() == "en":
        return "kokoro-82m", "af_heart"
    return "ava-82m", "ava"


def voice_matches_language(model_id: str, voice_id: str, language: str) -> bool:
    """Return True if the (model_id, voice_id) supports the target language ('fa' or 'en')."""
    try:
        _, voice = validate_model_voice(model_id, voice_id)
    except KeyError:
        return False
    tag = (voice.language or "").upper()
    target = "EN" if (language or "").strip().lower() == "en" else "FA"
    return target in tag


def _resolve_torch_device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _load_persian_g2p_tiny(device: str, revision: str | None = None):
    """Load mehdi-hf/persian-g2p-tiny offline with transformers 4.51 compat.

    `mehdi-hf/persian-g2p-tiny` was saved with transformers 5.x (`tie_word_embeddings=true`,
    `scale_decoder_outputs=false`) while storing separate `shared.weight` and `lm_head.weight`
    tensors. Under transformers 4.51 (pinned by ava-tts), loading with `tie_word_embeddings=True`
    overwrites `lm_head.weight` with `shared.weight` and scales decoder outputs by `d_model**-0.5`.
    """
    from transformers import ByT5Tokenizer, T5ForConditionalGeneration

    kwargs: dict = {"local_files_only": True}
    if revision is not None:
        kwargs["revision"] = revision

    try:
        tok = ByT5Tokenizer.from_pretrained(
            "mehdi-hf/persian-g2p-tiny",
            extra_special_tokens={},
            **kwargs,
        )
    except Exception:
        tok = ByT5Tokenizer()

    model = T5ForConditionalGeneration.from_pretrained(
        "mehdi-hf/persian-g2p-tiny",
        tie_word_embeddings=False,
        **kwargs,
    )
    model.encoder.embed_tokens.weight = model.shared.weight
    model.decoder.embed_tokens.weight = model.shared.weight
    model = model.eval().to(device)
    return tok, model


class _TTSEngine(Protocol):
    def synthesize(self, text: str, voice_id: str) -> tuple[np.ndarray, int]: ...


class Ava82MEngine:
    """xmanii/Ava-82M (24 kHz Persian Kokoro)."""

    def __init__(self, model_id: str = "xmanii/Ava-82M", device: str = "auto", speed: float = 1.0):
        self._model_id = model_id
        self._device = device
        self._speed = speed
        self._lock = threading.Lock()
        self._ava = None

    def _ensure_loaded(self):
        if self._ava is None:
            with self._lock:
                if self._ava is None:
                    from ava_tts import Ava

                    cache_dir = Path(os.environ["AVA_CACHE_DIR"])
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    logger.info(
                        f"Loading Ava-82M ({self._model_id}, device={self._device}, cache={cache_dir})"
                    )
                    self._ava = Ava.from_pretrained(
                        self._model_id,
                        device=self._device,
                        cache_dir=cache_dir,
                    )
        return self._ava

    def synthesize(self, text: str, voice_id: str) -> tuple[np.ndarray, int]:
        ava = self._ensure_loaded()
        try:
            gen = ava.generate(text, speed=self._speed)
        except ValueError:
            return np.empty(0, dtype=np.float32), SAMPLE_RATE
        audio = np.asarray(gen.audio, dtype=np.float32).reshape(-1)
        return audio, int(gen.sample_rate)


class TinyAvaEngine:
    """mehdi-hf/tiny-ava v2 ONNX engine with bilingual Persian + English frontend."""

    _SYMBOLS = [
        "<pad>", "<bos>", "<eos>", "<sp>", "<unk>",
        ",", ".", "?", "!", ";", ":", '"', "'", "(", ")", "—", "…",
        "p", "b", "t", "d", "k", "ɡ", "f", "v", "θ", "ð", "s", "z", "ʃ", "ʒ", "h",
        "m", "n", "ŋ", "l", "ɹ", "j", "w", "tʃ", "dʒ", "ɾ", "ʔ", "q", "x", "r",
        "ə", "ɐ", "ɚ", "ᵻ", "ɪ", "i", "iː", "ɛ", "æ", "ʌ", "ɑː", "ɔ", "ɔː", "ʊ", "uː", "ɜː",
        "eɪ", "aɪ", "ɔɪ", "oʊ", "aʊ", "iə", "oː",
        "ɑːɹ", "ɔːɹ", "oːɹ", "ɪɹ", "ɛɹ", "ʊɹ", "aɪɚ", "aɪə", "əl", "n̩",
        "a", "e", "o", "u", "ɑ",
    ]
    _SYMBOL_TO_ID = {sym: idx for idx, sym in enumerate(_SYMBOLS)}
    _PUNCTUATION = frozenset(_SYMBOLS[5:17])
    _PHONE_SET = frozenset(_SYMBOLS[17:])
    _VOWELS = frozenset(_SYMBOLS[46:])
    _VOICES = ("parisa", "voa_man", "mana", "en_f2")
    _REPR1_TO_IPA = {
        "a": "a", "A": "ɑ", "e": "e", "o": "o", "i": "i", "u": "u",
        "p": "p", "b": "b", "t": "t", "d": "d", "k": "k", "g": "ɡ",
        "q": "q", "?": "ʔ", "f": "f", "v": "v", "s": "s", "z": "z",
        "S": "ʃ", "Z": "ʒ", ";": "ʒ", "x": "x", "h": "h",
        "C": "tʃ", "j": "dʒ", "m": "m", "n": "n", "l": "l", "r": "r", "y": "j",
    }
    _CHAR_MAP = str.maketrans(
        {
            "\u064a": "\u06cc", "\u0649": "\u06cc", "\u0643": "\u06a9", "\u0629": "\u0647",
            "\u06c0": "\u0647", "\u0623": "\u0627", "\u0625": "\u0627", "\u0671": "\u0627",
            "\u0640": "", "\u200b": "", "\u200d": "", "\ufeff": "", "\u00a0": " ",
            "،": ",", "؟": "?", "؛": ";", "«": '"', "»": '"',
            "‘": "'", "’": "'", "“": '"', "”": '"', "–": "—", "―": "—",
        }
    )
    _EN_LETTERS = {
        "a": "ˈeɪ", "b": "b ˈiː", "c": "s ˈiː", "d": "d ˈiː", "e": "ˈiː",
        "f": "ˈɛ f", "g": "dʒ ˈiː", "h": "ˈeɪ tʃ", "i": "ˈaɪ", "j": "dʒ ˈeɪ",
        "k": "k ˈeɪ", "l": "ˈɛ l", "m": "ˈɛ m", "n": "ˈɛ n", "o": "ˈoʊ",
        "p": "p ˈiː", "q": "k j ˈuː", "r": "ˈɑːɹ", "s": "ˈɛ s", "t": "t ˈiː",
        "u": "j ˈuː", "v": "v ˈiː", "w": "d ˈʌ b əl j uː", "x": "ˈɛ k s",
        "y": "w ˈaɪ", "z": "z ˈiː",
    }

    def __init__(self, model_dir: Path, device: str = "auto", speed: float = 1.0):
        self._model_dir = Path(model_dir)
        self._device = device
        self._speed = speed
        self._lock = threading.Lock()
        self._sess = None
        self._g2p_tok = None
        self._g2p_model = None
        self._g2p_device = "cpu"

    def _ensure_loaded(self) -> None:
        if self._sess is not None:
            return
        with self._lock:
            if self._sess is not None:
                return
            import onnxruntime as ort

            onnx_path = self._model_dir / "onnx" / "tiny-ava-v2.onnx"
            if not onnx_path.exists():
                raise FileNotFoundError(
                    f"Missing Tiny-Ava ONNX model at {onnx_path}. "
                    "Run `uv run python scripts/download_models.py` first."
                )

            logger.info(f"Loading Tiny-Ava v2 ONNX from {onnx_path}")
            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

            g2p_device = _resolve_torch_device(self._device)
            g2p_tok, g2p_model = _load_persian_g2p_tiny(g2p_device)

            self._g2p_device = g2p_device
            self._g2p_tok = g2p_tok
            self._g2p_model = g2p_model
            self._sess = sess

    @classmethod
    def _normalize(cls, text: str) -> str:
        s = text.translate(cls._CHAR_MAP)
        s = re.sub(r"[\u064b-\u064d\u0652-\u065f\u0670]", "", s)
        s = re.sub(r"\.{3,}", "…", s)
        s = re.sub(r"-{2,}|\s-\s", "—", s)
        s = re.sub(r"\u200c+", "\u200c", s)
        s = re.sub(r"\s+\u200c|\u200c\s+", " ", s)
        s = re.sub(r"\s+", " ", s).strip()
        if s and s[-1] not in ".!؟?…،,;؛:":
            s += "."
        return s

    @classmethod
    def _split_punct_chunks(cls, text: str) -> list[tuple[bool, str]]:
        pieces: list[tuple[bool, str]] = []
        start = 0
        for i, ch in enumerate(text):
            if ch not in cls._PUNCTUATION:
                continue
            prev = text[i - 1] if i > 0 else ""
            nxt = text[i + 1] if i + 1 < len(text) else ""
            if ch == "'" and prev.isalnum() and nxt.isalnum():
                continue
            if ch in ".,:" and prev.isdigit() and nxt.isdigit():
                continue
            seg = text[start:i].strip()
            if seg:
                pieces.append((False, seg))
            pieces.append((True, ch))
            start = i + 1
        tail = text[start:].strip()
        if tail:
            pieces.append((False, tail))
        return pieces

    @staticmethod
    def _split_lang_spans(piece: str) -> list[tuple[str, str]]:
        has_fa = bool(re.search(r"[\u0600-\u06FF]", piece))
        has_en = bool(re.search(r"[A-Za-z]", piece))
        if has_fa and not has_en:
            return [("fa", piece)]
        if has_en and not has_fa:
            return [("en", piece)]
        if not has_fa and not has_en:
            return [("fa", piece)]
        spans: list[tuple[str, str]] = []
        cur: str | None = None
        buf: list[str] = []
        for tok in piece.split():
            if re.search(r"[\u0600-\u06FF]", tok):
                lang = "fa"
            elif re.search(r"[A-Za-z]", tok):
                lang = "en"
            else:
                lang = cur or "fa"
            if cur and lang != cur:
                spans.append((cur, " ".join(buf)))
                buf = []
            cur = lang
            buf.append(tok)
        if buf and cur:
            spans.append((cur, " ".join(buf)))
        return spans

    def _run_fa_g2p(self, span: str) -> str:
        import torch

        enc = self._g2p_tok(
            [span], padding=True, truncation=True, max_length=512, return_tensors="pt"
        ).to(self._g2p_device)
        with torch.inference_mode():
            gen = self._g2p_model.generate(
                enc["input_ids"],
                attention_mask=enc["attention_mask"],
                num_beams=4,
                max_new_tokens=384,
            )
        return " ".join(self._g2p_tok.decode(gen[0], skip_special_tokens=True).split())

    @classmethod
    def _repr1_to_words(cls, repr1: str) -> list[list[tuple[str, int]]]:
        words: list[list[tuple[str, int]]] = []
        for raw_w in repr1.strip().split():
            if not raw_w:
                continue
            m = re.match(r"^(.*?)-(ye|e)$", raw_w)
            stem = m.group(1).replace("-", "") if m and m.group(1) else raw_w.replace("-", "")
            ez = m.group(2) if m and m.group(1) else ""
            if len(stem) >= 2 and stem[0] == "?" and stem[1] in "aAeoiu":
                stem = stem[1:]
            phones: list[list] = []
            i = 0
            while i < len(stem):
                if i + 1 < len(stem) and stem[i] == "z" and stem[i + 1] == "h":
                    phones.append(["ʒ", 0])
                    i += 2
                    continue
                ipa = cls._REPR1_TO_IPA.get(stem[i])
                if ipa:
                    phones.append([ipa, 0])
                i += 1
            for idx in range(len(phones) - 1, -1, -1):
                if phones[idx][0] in cls._VOWELS:
                    phones[idx][1] = 1
                    break
            for ch in ez:
                ipa = cls._REPR1_TO_IPA.get(ch)
                if ipa:
                    phones.append([ipa, 2 if ipa in cls._VOWELS else 0])
            if phones:
                words.append([(p, s) for p, s in phones])
        return words

    @classmethod
    def _english_to_words(cls, span: str) -> list[list[tuple[str, int]]]:
        spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", span)
        words: list[list[tuple[str, int]]] = []
        for m in re.finditer(r"[A-Za-z]+(?:'[A-Za-z]+)?", spaced):
            w = m.group(0)
            low = w.lower()
            if len(w) >= 2 and len(w) <= 4 and w.isupper() and not re.search(r"[AEIOU]", w):
                ipa_tokens = " ".join(cls._EN_LETTERS.get(c, "") for c in low).split()
            else:
                ipa_tokens = cls._en_rule_fallback(low)
            units: list[tuple[str, int]] = []
            for raw_u in ipa_tokens:
                lvl = 0
                u = raw_u
                if u.startswith("ˈ"):
                    lvl = 1
                    u = u[1:]
                elif u.startswith("ˌ"):
                    lvl = 2
                    u = u[1:]
                if u in cls._PHONE_SET:
                    units.append((u, lvl))
            if units:
                words.append(units)
        return words

    @staticmethod
    def _en_rule_fallback(word: str) -> list[str]:
        single = {
            "a": "æ", "b": "b", "c": "k", "d": "d", "e": "ɛ", "f": "f", "g": "ɡ",
            "h": "h", "i": "ɪ", "j": "dʒ", "k": "k", "l": "l", "m": "m", "n": "n",
            "o": "ɑː", "p": "p", "q": "k", "r": "ɹ", "s": "s", "t": "t", "u": "ʌ",
            "v": "v", "w": "w", "x": "k s", "y": "j", "z": "z",
        }
        out: list[str] = []
        i = 0
        while i < len(word):
            r = word[i:]
            if r.startswith("tion"):
                out.extend(["ʃ", "ə", "n"]); i += 4
            elif r.startswith("ch"):
                out.append("tʃ"); i += 2
            elif r.startswith("sh"):
                out.append("ʃ"); i += 2
            elif r.startswith("th"):
                out.append("θ"); i += 2
            elif r.startswith("ph"):
                out.append("f"); i += 2
            elif r.startswith("ng"):
                out.append("ŋ"); i += 2
            elif r.startswith("ee") or r.startswith("ea"):
                out.append("iː"); i += 2
            elif r.startswith("oo"):
                out.append("uː"); i += 2
            elif r.startswith("ou") or r.startswith("ow"):
                out.append("aʊ"); i += 2
            elif r.startswith("ai") or r.startswith("ay"):
                out.append("eɪ"); i += 2
            elif r.startswith("ck"):
                out.append("k"); i += 2
            else:
                mapped = single.get(word[i])
                if mapped:
                    out.extend(mapped.split())
                i += 1
        return out

    def _phonemize(self, text: str) -> tuple[np.ndarray, np.ndarray] | None:
        norm = self._normalize(text)
        if not norm:
            return None
        syms = ["<bos>"]
        stress = [0]
        for is_punct, val in self._split_punct_chunks(norm):
            if is_punct:
                if syms[-1] != val and val in self._SYMBOL_TO_ID:
                    syms.append(val)
                    stress.append(0)
                continue
            for lang, span in self._split_lang_spans(val):
                words = (
                    self._repr1_to_words(self._run_fa_g2p(span))
                    if lang == "fa"
                    else self._english_to_words(span)
                )
                for word_phones in words:
                    prev = syms[-1]
                    if prev in self._PHONE_SET or prev == "<unk>":
                        syms.append("<sp>")
                        stress.append(0)
                    for ph, lvl in word_phones:
                        if ph in self._PHONE_SET:
                            syms.append(ph)
                            stress.append(lvl)
                        else:
                            syms.append("<unk>")
                            stress.append(0)
        syms.append("<eos>")
        stress.append(0)
        if not any(s in self._PHONE_SET for s in syms):
            return None
        ids = np.array([[self._SYMBOL_TO_ID[s] for s in syms]], dtype=np.int64)
        st = np.array([stress], dtype=np.int64)
        return ids, st

    def synthesize(self, text: str, voice_id: str) -> tuple[np.ndarray, int]:
        self._ensure_loaded()
        encoded = self._phonemize(text)
        if encoded is None:
            return np.empty(0, dtype=np.float32), SAMPLE_RATE
        ids, stress = encoded
        voice_idx = self._VOICES.index(voice_id) if voice_id in self._VOICES else 0
        outputs = self._sess.run(
            None,
            {
                "tokens": ids,
                "stress": stress,
                "voice": np.array([voice_idx], dtype=np.int64),
                "speed": np.array([self._speed], dtype=np.float32),
                "pitch_shift": np.array([0.0], dtype=np.float32),
                "pitch_range": np.array([1.05], dtype=np.float32),
            },
        )
        wave_arr = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
        if wave_arr.size:
            peak = float(np.max(np.abs(wave_arr)))
            if peak > 0.99:
                wave_arr = wave_arr * (0.99 / peak)
        return wave_arr, SAMPLE_RATE


class TinyVocaPersianEngine:
    """oddadmix/tiny-voca-persian (24 kHz Persian male/female)."""

    def __init__(self, model_dir: Path, device: str = "auto", speed: float = 1.0):
        self._model_dir = Path(model_dir)
        self._device = device
        self._speed = speed
        self._lock = threading.Lock()
        self._model = None
        self._speak_text = None
        self._nothing_cls = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            os.environ.setdefault("TV_FA_G2P_REVISION", _TINY_VOCA_G2P_REV)
            code_dir = str(self._model_dir / "code")
            if code_dir not in sys.path:
                sys.path.insert(0, code_dir)

            ckpt = self._model_dir / "tiny-voca-persian.pt"
            if not ckpt.exists():
                raise FileNotFoundError(
                    f"Missing tiny-voca-persian checkpoint at {ckpt}. "
                    "Run `uv run python scripts/download_models.py` first."
                )

            from tiny_voca import text as tv_text
            from tiny_voca.infer import load_model, speak_text
            from tiny_voca.text import NothingToPronounce

            torch_device = _resolve_torch_device(self._device)
            os.environ.setdefault("TV_FA_G2P_DEVICE", torch_device)
            if tv_text._g2p is None:
                g2p_tok, g2p_model = _load_persian_g2p_tiny(
                    torch_device, revision=_TINY_VOCA_G2P_REV
                )
                tv_text._g2p = (g2p_tok, g2p_model, torch_device)

            logger.info(f"Loading Tiny-Voca Persian from {ckpt} (device={torch_device})")
            model = load_model(ckpt, device=torch_device)
            self._speak_text = speak_text
            self._nothing_cls = NothingToPronounce
            self._model = model

    def synthesize(self, text: str, voice_id: str) -> tuple[np.ndarray, int]:
        self._ensure_loaded()
        try:
            wave_tensor, _ = self._speak_text(self._model, text, voice_id, speed=self._speed)
        except Exception as exc:
            if self._nothing_cls and isinstance(exc, self._nothing_cls):
                return np.empty(0, dtype=np.float32), SAMPLE_RATE
            raise
        audio = wave_tensor.detach().cpu().numpy().astype(np.float32).reshape(-1)
        return audio, SAMPLE_RATE


class GooyaV2Engine:
    """Reza2kn/Gooya-RizehPizeh-v2-exp (24 kHz Persian GrainSpeech + HiFi-GAN)."""

    def __init__(self, model_dir: Path, device: str = "auto", num_threads: int = 4):
        self._model_dir = Path(model_dir)
        self._device = device
        self._num_threads = num_threads
        self._lock = threading.Lock()
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            pkg_dir = str(self._model_dir)
            if pkg_dir not in sys.path:
                sys.path.insert(0, pkg_dir)
            if not (self._model_dir / "gooya_config.json").exists():
                raise FileNotFoundError(
                    f"Missing Gooya v2 files in {self._model_dir}. "
                    "Run `uv run python scripts/download_models.py` first."
                )
            from gooya_tts import GooyaTTS

            torch_device = _resolve_torch_device(self._device)
            logger.info(f"Loading Gooya v2 from {self._model_dir} (device={torch_device})")
            self._model = GooyaTTS(
                self._model_dir, device=torch_device, num_threads=self._num_threads
            )

    def synthesize(self, text: str, voice_id: str) -> tuple[np.ndarray, int]:
        self._ensure_loaded()
        try:
            wave_arr = self._model.synthesize(text)
        except ValueError:
            return np.empty(0, dtype=np.float32), SAMPLE_RATE
        audio = np.asarray(wave_arr, dtype=np.float32).reshape(-1)
        return audio, int(self._model.sample_rate)


class Kokoro82MEngine:
    """hexgrad/Kokoro-82M (24 kHz US/UK English neural TTS loaded from local files)."""

    def __init__(self, model_dir: Path, device: str = "auto", speed: float = 1.0):
        self._model_dir = Path(model_dir)
        self._device = device
        self._speed = speed
        self._lock = threading.Lock()
        self._synth_lock = threading.Lock()
        self._kmodel = None
        self._pipelines: dict[str, object] = {}

    def _ensure_loaded(self) -> None:
        if self._kmodel is not None:
            return
        with self._lock:
            if self._kmodel is not None:
                return
            cfg_path = self._model_dir / "config.json"
            pth_path = self._model_dir / "kokoro-v1_0.pth"
            if not cfg_path.exists() or not pth_path.exists():
                raise FileNotFoundError(
                    f"Missing Kokoro-82M files in {self._model_dir}. "
                    "Run `uv run python scripts/download_models.py` first."
                )
            from kokoro import KModel

            torch_device = _resolve_torch_device(self._device)
            logger.info(f"Loading Kokoro-82M from {self._model_dir} (device={torch_device})")
            self._kmodel = (
                KModel(
                    repo_id="hexgrad/Kokoro-82M",
                    config=str(cfg_path),
                    model=str(pth_path),
                )
                .to(torch_device)
                .eval()
            )

    def _get_pipeline(self, lang_code: str):
        self._ensure_loaded()
        if lang_code not in self._pipelines:
            with self._lock:
                if lang_code not in self._pipelines:
                    from kokoro import KPipeline

                    self._pipelines[lang_code] = KPipeline(
                        lang_code=lang_code,
                        repo_id="hexgrad/Kokoro-82M",
                        model=self._kmodel,
                    )
        return self._pipelines[lang_code]

    def synthesize(self, text: str, voice_id: str) -> tuple[np.ndarray, int]:
        voice_path = self._model_dir / "voices" / f"{voice_id}.pt"
        if not voice_path.exists():
            raise FileNotFoundError(
                f"Missing Kokoro voice pack {voice_path}. "
                "Run `uv run python scripts/download_models.py` first."
            )
        lang_code = "b" if voice_id.startswith("b") else "a"
        pipe = self._get_pipeline(lang_code)

        chunks: list[np.ndarray] = []
        with self._synth_lock:
            for result in pipe(text, voice=str(voice_path), speed=self._speed):
                audio_tensor = getattr(result, "audio", None)
                if audio_tensor is None:
                    continue
                if hasattr(audio_tensor, "detach"):
                    arr = audio_tensor.detach().cpu().numpy().astype(np.float32).reshape(-1)
                else:
                    arr = np.asarray(audio_tensor, dtype=np.float32).reshape(-1)
                if arr.size:
                    chunks.append(arr)

        if not chunks:
            return np.empty(0, dtype=np.float32), SAMPLE_RATE
        merged = np.concatenate(chunks)
        peak = float(np.max(np.abs(merged)))
        if peak > 0.99:
            merged = merged * (0.99 / peak)
        return merged, SAMPLE_RATE


class TTSRegistry:
    """Manages all 4 TTS engines, active selection, live switching, and sample WAVs."""

    def __init__(
        self,
        *,
        project_root: Path,
        ava_model_id: str = "xmanii/Ava-82M",
        tts_device: str = "auto",
        default_model: str = "ava-82m",
        default_voice: str = "ava",
    ):
        self._project_root = Path(project_root)
        self._samples_dir = self._project_root / ".cache" / "voice-samples"
        self._samples_dir.mkdir(parents=True, exist_ok=True)

        self._engines: dict[str, _TTSEngine] = {
            "ava-82m": Ava82MEngine(model_id=ava_model_id, device=tts_device),
            "tiny-ava": TinyAvaEngine(
                model_dir=self._project_root / "models" / "tts" / "tiny-ava",
                device=tts_device,
            ),
            "tiny-voca-persian": TinyVocaPersianEngine(
                model_dir=self._project_root / "models" / "tts" / "tiny-voca-persian",
                device=tts_device,
            ),
            "gooya-v2": GooyaV2Engine(
                model_dir=self._project_root / "models" / "tts" / "gooya-v2",
                device=tts_device,
            ),
            "kokoro-82m": Kokoro82MEngine(
                model_dir=self._project_root / "models" / "tts" / "kokoro-82m",
                device=tts_device,
            ),
        }

        try:
            validate_model_voice(default_model, default_voice)
            self._active_model_id = default_model
            self._active_voice_id = default_voice
        except KeyError:
            self._active_model_id = "ava-82m"
            self._active_voice_id = "ava"

        self._lock = threading.Lock()
        self._listeners: set = set()

    @property
    def project_root(self) -> Path:
        return self._project_root

    @property
    def active_model_id(self) -> str:
        with self._lock:
            return self._active_model_id

    @property
    def active_voice_id(self) -> str:
        with self._lock:
            return self._active_voice_id

    def register_listener(self, service) -> None:
        with self._lock:
            self._listeners.add(service)

    def unregister_listener(self, service) -> None:
        with self._lock:
            self._listeners.discard(service)

    def select(self, model_id: str, voice_id: str) -> tuple[str, str]:
        """Validate and activate a model + voice across future and live sessions."""
        spec, voice = validate_model_voice(model_id, voice_id)
        with self._lock:
            self._active_model_id = spec.id
            self._active_voice_id = voice.id
            listeners = list(self._listeners)
        for svc in listeners:
            svc.set_voice(spec.id, voice.id)
        logger.info(f"Active TTS switched to {spec.id}/{voice.id} ({voice.name})")
        return spec.id, voice.id

    def preload(self, model_id: str | None = None) -> None:
        """Eagerly load the specified (or active) TTS engine into memory."""
        target = model_id or self.active_model_id
        engine = self._engines.get(target)
        if engine is not None and hasattr(engine, "_ensure_loaded"):
            engine._ensure_loaded()

    def synthesize_pcm16(
        self, model_id: str, voice_id: str, text: str
    ) -> tuple[bytes, int]:
        """Synthesize text into little-endian 16-bit mono PCM bytes."""
        validate_model_voice(model_id, voice_id)
        engine = self._engines[model_id]
        audio, sr = engine.synthesize(text, voice_id)
        if audio.size == 0:
            return b"", sr
        clipped = np.clip(audio, -1.0, 1.0)
        pcm16 = (clipped * 32767.0).astype("<i2")
        return pcm16.tobytes(), sr

    def get_or_create_sample_wav(self, model_id: str, voice_id: str) -> Path:
        """Return cached 24 kHz WAV sample path for (model_id, voice_id), generating if missing."""
        spec, voice = validate_model_voice(model_id, voice_id)
        wav_path = self._samples_dir / f"{spec.id}__{voice.id}.wav"
        if wav_path.exists() and wav_path.stat().st_size > 44:
            return wav_path

        pcm_bytes, sr = self.synthesize_pcm16(spec.id, voice.id, voice.sample_text)
        if not pcm_bytes:
            raise RuntimeError(f"Sample synthesis produced empty audio for {spec.id}/{voice.id}")

        tmp_path = wav_path.with_suffix(".tmp.wav")
        with wave.open(str(tmp_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm_bytes)
        tmp_path.replace(wav_path)
        return wav_path

    def serialize_catalog(self) -> dict:
        """Serialize the full TTS catalog, installation state, and model card links for the UI."""
        from persian_voice.services.model_manager import (
            get_model_manager,
            is_tts_model_installed,
        )

        mgr = get_model_manager(self._project_root)
        with self._lock:
            active_model = self._active_model_id
            active_voice = self._active_voice_id
        return {
            "active_model": active_model,
            "active_voice": active_voice,
            "models": [
                {
                    "id": spec.id,
                    "name": spec.name,
                    "short_name": spec.short_name,
                    "description": spec.description,
                    "params_label": spec.params_label,
                    "languages": list(spec.languages),
                    "repo_id": spec.repo_id,
                    "model_card_url": spec.model_card_url,
                    "size_label": spec.size_label,
                    "installed": is_tts_model_installed(self._project_root, spec.id),
                    "download": mgr.get_item_status("tts", spec.id),
                    "voices": [
                        {
                            "id": v.id,
                            "name": v.name,
                            "gender": v.gender,
                            "language": v.language,
                            "description": v.description,
                            "accent_color": v.accent_color,
                            "sample_url": f"/api/tts/sample?model={spec.id}&voice={v.id}",
                        }
                        for v in spec.voices
                    ],
                }
                for spec in TTS_CATALOG
            ],
        }


_SHARED_REGISTRY: TTSRegistry | None = None
_REGISTRY_LOCK = threading.Lock()


def get_tts_registry(config=None) -> TTSRegistry:
    """Return the process-wide singleton TTSRegistry."""
    global _SHARED_REGISTRY
    if _SHARED_REGISTRY is None:
        with _REGISTRY_LOCK:
            if _SHARED_REGISTRY is None:
                if config is None:
                    from persian_voice.config import PipelineConfig

                    config = PipelineConfig.from_env()
                _SHARED_REGISTRY = TTSRegistry(
                    project_root=config.project_root,
                    ava_model_id=config.tts_model_id,
                    tts_device=config.tts_device,
                    default_model=config.tts_provider,
                    default_voice=config.tts_voice,
                )
    return _SHARED_REGISTRY
