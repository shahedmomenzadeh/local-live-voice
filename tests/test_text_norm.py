"""Tests for Persian text normalization and Markdown/emoji stripping."""

from __future__ import annotations

from persian_voice.text_norm import normalize_persian_text


def test_arabic_to_persian_characters():
    raw = "علي كتاب خوبي دارد و مدرسة زيباست"
    normalized = normalize_persian_text(raw)
    assert "ي" not in normalized
    assert "ك" not in normalized
    assert "ة" not in normalized
    assert normalized == "علی کتاب خوبی دارد و مدرسه زیباست"


def test_preserves_zwnj_and_collapses_duplicates():
    raw = "من می\u200cخواهم خانه\u200c\u200cها را ببینم\u200b\ufeff"
    normalized = normalize_persian_text(raw)
    assert "می\u200cخواهم" in normalized
    assert "خانه\u200cها" in normalized
    assert "\u200c\u200c" not in normalized
    assert "\u200b" not in normalized
    assert "\ufeff" not in normalized


def test_strips_markdown_urls_and_emojis():
    raw = (
        "# سلام دوست من!\n"
        "- این **متن _مهم_** است 😊🚀\n"
        "- این هم `کد` و [لینک](https://example.com) و https://test.ir\n"
        "```python\nprint('hello')\n```"
    )
    normalized = normalize_persian_text(raw)
    assert "#" not in normalized
    assert "*" not in normalized
    assert "_" not in normalized
    assert "`" not in normalized
    assert "https://" not in normalized
    assert "example.com" not in normalized
    assert "print" not in normalized
    assert "😊" not in normalized
    assert "🚀" not in normalized
    assert "سلام دوست من!" in normalized
    assert "این متن مهم است" in normalized
    assert "این هم کد و لینک و" in normalized


def test_converts_latin_punctuation_preserving_decimal_commas():
    raw = "سلام, حالت چطوره؟ خوبی; قیمت 1,200 است?"
    normalized = normalize_persian_text(raw)
    assert normalized == "سلام، حالت چطوره؟ خوبی؛ قیمت 1,200 است؟"
