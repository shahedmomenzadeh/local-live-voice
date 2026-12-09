"""Tests for Persian text normalization and Markdown/emoji stripping."""

from __future__ import annotations

import pytest

from persian_voice.text_norm import (
    normalize_persian_text,
    normalize_text,
    persian_number_to_words,
    replace_persian_numbers,
)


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
    no_num = normalize_persian_text(raw, convert_numbers=False)
    assert no_num == "سلام، حالت چطوره؟ خوبی؛ قیمت 1,200 است؟"
    converted = normalize_persian_text(raw)
    assert converted == "سلام، حالت چطوره؟ خوبی؛ قیمت هزار و دویست است؟"


def test_persian_number_to_words_up_to_9_digits():
    assert persian_number_to_words(0) == "صفر"
    assert persian_number_to_words(7) == "هفت"
    assert persian_number_to_words(10) == "ده"
    assert persian_number_to_words(19) == "نوزده"
    assert persian_number_to_words(45) == "چهل و پنج"
    assert persian_number_to_words(100) == "صد"
    assert persian_number_to_words(123) == "صد و بیست و سه"
    assert persian_number_to_words(1000) == "هزار"
    assert persian_number_to_words(1200) == "هزار و دویست"
    assert persian_number_to_words(1405) == "هزار و چهارصد و پنج"
    assert persian_number_to_words(2026) == "دو هزار و بیست و شش"
    assert persian_number_to_words(1_000_000) == "یک میلیون"
    assert persian_number_to_words(1_001_000) == "یک میلیون و یک هزار"
    assert (
        persian_number_to_words(123_456_789)
        == "صد و بیست و سه میلیون و چهارصد و پنجاه و شش هزار و هفتصد و هشتاد و نه"
    )
    assert (
        persian_number_to_words(999_999_999)
        == "نهصد و نود و نه میلیون و نهصد و نود و نه هزار و نهصد و نود و نه"
    )
    assert persian_number_to_words(-42) == "منفی چهل و دو"

    with pytest.raises(ValueError):
        persian_number_to_words(1_000_000_000)


def test_replace_persian_numbers_and_normalization_edge_cases():
    # Persian & Arabic-Indic digits + thousands separators
    assert normalize_persian_text("عدد ۱۲۳ و ٤٥٦ و ۱٬۲۳۴٬۵۶۷.") == (
        "عدد صد و بیست و سه و چهارصد و پنجاه و شش و "
        "یک میلیون و دویست و سی و چهار هزار و پانصد و شصت و هفت."
    )
    # Decimals including leading zeros
    assert normalize_persian_text("عدد پی 3.14 و خطا 0.05 و دما ۳٫۵ است.") == (
        "عدد پی سه ممیز چهارده و خطا صفر ممیز صفر پنج و دما سه ممیز پنج است."
    )
    # Percentages and negatives vs numeric ranges
    assert replace_persian_numbers("رشد 50% یا ۵۰٪") == "رشد پنجاه درصد یا پنجاه درصد"
    assert replace_persian_numbers("دما -12 درجه") == "دما منفی دوازده درجه"
    assert replace_persian_numbers("بین 10-20 روز") == "بین ده-بیست روز"
    # Glued Persian unit gets cleanly spaced
    assert normalize_persian_text("قیمت 50تومان و ساعت12 شد.") == "قیمت پنجاه تومان و ساعت دوازده شد."
    # 10+ digit phone numbers and Latin identifiers are preserved untouched
    assert normalize_persian_text("شماره 09123456789 و مدل Ava-82M و v2.") == (
        "شماره 09123456789 و مدل Ava-82M و v2."
    )
    # English normalization keeps ASCII numbers untouched
    assert normalize_text("Price is 123 dollars.", "en") == "Price is 123 dollars."
