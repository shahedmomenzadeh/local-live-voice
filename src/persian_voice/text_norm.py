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

MAX_PERSIAN_NUMBER = 999_999_999

_DIGIT_TO_ASCII_MAP = str.maketrans(
    "۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩",
    "01234567890123456789",
)

_ONES = ("", "یک", "دو", "سه", "چهار", "پنج", "شش", "هفت", "هشت", "نه")
_TEENS = ("ده", "یازده", "دوازده", "سیزده", "چهارده", "پانزده", "شانزده", "هفده", "هجده", "نوزده")
_TENS = ("", "", "بیست", "سی", "چهل", "پنجاه", "شصت", "هفتاد", "هشتاد", "نود")
_HUNDREDS = ("", "صد", "دویست", "سیصد", "چهارصد", "پانصد", "ششصد", "هفتصد", "هشتصد", "نهصد")

_D = r"[0-9\u06f0-\u06f9\u0660-\u0669]"
_NUMBER_EXPR_RE = re.compile(
    rf"(?<![A-Za-z0-9\u06f0-\u06f9\u0660-\u0669])"
    rf"(?P<lead_pct>[%٪]\s*)?"
    rf"(?P<sign>(?<![0-9\u06f0-\u06f9\u0660-\u0669A-Za-z])[−-])?"
    rf"(?P<int>(?:{_D}{{1,3}}(?:[,٬]{_D}{{3}})+|{_D}+))"
    rf"(?:(?P<dec_sep>[.٫])(?P<frac>{_D}+))?"
    rf"(?P<trail_pct>\s*[%٪])?"
    rf"(?![A-Za-z0-9\u06f0-\u06f9\u0660-\u0669]|[.٫][0-9\u06f0-\u06f9\u0660-\u0669])"
)
_WORD_CHAR_RE = re.compile(r"[\u0600-\u06ff\w]")


def _three_digits_to_persian(chunk: int) -> str:
    if chunk <= 0 or chunk >= 1000:
        return ""
    hundreds, rem = divmod(chunk, 100)
    parts: list[str] = []
    if hundreds:
        parts.append(_HUNDREDS[hundreds])
    if 10 <= rem <= 19:
        parts.append(_TEENS[rem - 10])
    else:
        tens, ones = divmod(rem, 10)
        if tens:
            parts.append(_TENS[tens])
        if ones:
            parts.append(_ONES[ones])
    return " و ".join(parts)


def persian_number_to_words(n: int) -> str:
    """Convert an integer up to 9 digits (-999,999,999..999,999,999) into Persian words."""
    if not isinstance(n, int) or isinstance(n, bool):
        n = int(n)
    if abs(n) > MAX_PERSIAN_NUMBER:
        raise ValueError(f"Number out of 9-digit range: {n}")
    if n == 0:
        return "صفر"
    if n < 0:
        return f"منفی {persian_number_to_words(-n)}"

    millions, rem = divmod(n, 1_000_000)
    thousands, units = divmod(rem, 1_000)
    parts: list[str] = []
    if millions:
        parts.append(f"{_three_digits_to_persian(millions)} میلیون")
    if thousands:
        if thousands == 1 and not millions:
            parts.append("هزار")
        else:
            parts.append(f"{_three_digits_to_persian(thousands)} هزار")
    if units:
        parts.append(_three_digits_to_persian(units))
    return " و ".join(parts)


def replace_persian_numbers(text: str) -> str:
    """Replace numeric expressions up to 9 digits with Persian words for natural TTS."""
    if not text:
        return ""

    def _convert(match: re.Match[str]) -> str:
        raw_full = match.group(0)
        clean_int = re.sub(r"[,٬]", "", match.group("int")).translate(_DIGIT_TO_ASCII_MAP)
        clean_frac = (match.group("frac") or "").translate(_DIGIT_TO_ASCII_MAP)

        if len(clean_int) > 9 or len(clean_frac) > 9:
            return raw_full

        int_words = persian_number_to_words(int(clean_int))
        if clean_frac:
            leading_zeros = len(clean_frac) - len(clean_frac.lstrip("0"))
            frac_tail = clean_frac.lstrip("0")
            frac_parts = ["صفر"] * leading_zeros
            if frac_tail:
                frac_parts.append(persian_number_to_words(int(frac_tail)))
            num_words = f"{int_words} ممیز {' '.join(frac_parts)}"
        else:
            num_words = int_words

        if match.group("sign"):
            num_words = f"منفی {num_words}"
        if match.group("lead_pct") or match.group("trail_pct"):
            num_words = f"{num_words} درصد"

        prefix = ""
        if match.start() > 0 and _WORD_CHAR_RE.match(text[match.start() - 1]):
            prefix = " "
        suffix = ""
        if match.end() < len(text) and _WORD_CHAR_RE.match(text[match.end()]):
            suffix = " "
        return f"{prefix}{num_words}{suffix}"

    replaced = _NUMBER_EXPR_RE.sub(_convert, text)
    return _MULTISPACE_RE.sub(" ", replaced)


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


def normalize_persian_text(text: str, *, convert_numbers: bool = True) -> str:
    """Normalize Persian text and strip Markdown, URLs, emojis, and junk characters.

    Preserves ZWNJ (``\\u200c``) between word parts so Ava-82M's Homo-GE2PE
    frontend keeps accurate word boundaries and ezafe pronunciation, and optionally
    expands numbers (up to 9 digits) into Persian words before TTS synthesis.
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

    # 5. Convert numeric values (up to 9 digits) into Persian words before punctuation pass.
    if convert_numbers:
        cleaned = replace_persian_numbers(cleaned)

    # 6. Convert Latin punctuation to Persian punctuation.
    cleaned = cleaned.replace("?", "؟").replace(";", "؛")
    cleaned = _LATIN_COMMA_RE.sub("،", cleaned)

    # 7. Normalize whitespace, remove dangling ZWNJs, and tighten punctuation spacing.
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
