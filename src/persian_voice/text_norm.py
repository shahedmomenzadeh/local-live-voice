"""Persian & English text normalization and Markdown/artifact stripping for TTS."""

from __future__ import annotations

import re

# Arabic-to-Persian character translation table.
# Note: valid Persian characters (ئ، آ، ژ، گ، چ، پ) and ZWNJ (\u200c) are preserved.
_ARABIC_TO_PERSIAN_MAP = str.maketrans(
    {
        "\u064a": "\u06cc",  # ي -> ی
        "\u0649": "\u06cc",  # ى -> ی
        "\u0643": "\u06a9",  # ك -> ک
        "\u0629": "\u0647",  # ة -> ه
    }
)

# Zero-width non-printing characters to strip (never include \u200c ZWNJ!).
_ZERO_WIDTH_JUNK_RE = re.compile(r"[\u200b\ufeff\u200e\u200f\u00ad\u2060]")

# Collapse 2+ consecutive ZWNJs into a single ZWNJ.
_DUPLICATE_ZWNJ_RE = re.compile(r"\u200c{2,}")

# Strip ZWNJ only when dangling at edges or next to whitespace.
_DANGLING_ZWNJ_RE = re.compile(r"(?:^\u200c+|\u200c+$|(?<=\s)\u200c+|\u200c+(?=\s))")

# Markdown and artifact patterns.
_FENCED_CODE_RE = re.compile(r"```[\s\S]*?```")
_UNCLOSED_FENCE_RE = re.compile(r"```[^\n]*\n?")
_INLINE_CODE_RE = re.compile(r"`([^`]*)`")
_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_MD_HEADING_RE = re.compile(r"(?m)^\s{0,3}#{1,6}\s*")
_MD_BLOCKQUOTE_RE = re.compile(r"(?m)^\s{0,3}>\s?")
_MD_LIST_PREFIX_RE = re.compile(r"(?m)^\s*[-*•+]\s+")
_MD_EMPHASIS_RE = re.compile(r"(\*\*|__|~~|\*|_)")

# Emoji, dingbats, symbols, variation selectors, and ZWJ sequences.
_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U0001F1E6-\U0001F1FF"
    "\U00002600-\U000027BF"
    "\U00002300-\U000023FF"
    "\U00002B00-\U00002BFF"
    "\ufe0e\ufe0f\u200d\u20e3"
    "]+",
    flags=re.UNICODE,
)

# Latin punctuation -> Persian equivalents (avoid turning decimal/thousands commas into Persian comma).
_LATIN_COMMA_RE = re.compile(r"(?<!\d),(?!\d)")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.!؟?،؛])")
_SPACE_BEFORE_EN_PUNCT_RE = re.compile(r"\s+([.,!?;:])")

_MULTISPACE_RE = re.compile(r"\s+")


def _strip_markdown_and_emojis(text: str) -> str:
    cleaned = text
    cleaned = _FENCED_CODE_RE.sub(" ", cleaned)
    cleaned = _UNCLOSED_FENCE_RE.sub(" ", cleaned)
    cleaned = _INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = _MD_IMAGE_RE.sub(" ", cleaned)
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _MD_HEADING_RE.sub("", cleaned)
    cleaned = _MD_BLOCKQUOTE_RE.sub("", cleaned)
    cleaned = _MD_LIST_PREFIX_RE.sub("", cleaned)
    cleaned = _MD_EMPHASIS_RE.sub("", cleaned)
    cleaned = _EMOJI_RE.sub(" ", cleaned)
    return cleaned


def normalize_persian_text(text: str) -> str:
    """Normalize Persian text and strip Markdown, URLs, emojis, and junk characters.

    Preserves ZWNJ (``\\u200c``) between word parts so Ava-82M's Homo-GE2PE
    frontend keeps accurate word boundaries and ezafe pronunciation.
    """
    if not text:
        return ""

    # 1-2. Strip Markdown code blocks, links, URLs, formatting syntax, and emojis.
    cleaned = _strip_markdown_and_emojis(text)

    # 3. Map Arabic letters to standard Persian.
    cleaned = cleaned.translate(_ARABIC_TO_PERSIAN_MAP)

    # 4. Strip zero-width junk while preserving and normalizing ZWNJ (\u200c).
    cleaned = _ZERO_WIDTH_JUNK_RE.sub("", cleaned)
    cleaned = _DUPLICATE_ZWNJ_RE.sub("\u200c", cleaned)

    # 5. Convert Latin punctuation to Persian punctuation.
    cleaned = cleaned.replace("?", "؟").replace(";", "؛")
    cleaned = _LATIN_COMMA_RE.sub("،", cleaned)

    # 6. Normalize whitespace, remove dangling ZWNJs, and tighten punctuation spacing.
    cleaned = _MULTISPACE_RE.sub(" ", cleaned).strip()
    cleaned = _DANGLING_ZWNJ_RE.sub("", cleaned)
    cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
    cleaned = _MULTISPACE_RE.sub(" ", cleaned).strip()

    return cleaned


def normalize_english_text(text: str) -> str:
    """Normalize spoken English text while keeping standard ASCII punctuation intact."""
    if not text:
        return ""

    cleaned = _strip_markdown_and_emojis(text)
    cleaned = _ZERO_WIDTH_JUNK_RE.sub("", cleaned)
    cleaned = _MULTISPACE_RE.sub(" ", cleaned).strip()
    cleaned = _SPACE_BEFORE_EN_PUNCT_RE.sub(r"\1", cleaned)
    cleaned = _MULTISPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def normalize_text(text: str, language: str = "fa") -> str:
    """Normalize LLM text for TTS according to the active language ('fa' or 'en')."""
    if (language or "").strip().lower() == "en":
        return normalize_english_text(text)
    return normalize_persian_text(text)
