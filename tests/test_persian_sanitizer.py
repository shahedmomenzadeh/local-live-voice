"""Tests for PersianSanitizerProcessor and ContextTrimProcessor."""

from __future__ import annotations

import pytest
from pipecat.frames.frames import (
    CancelFrame,
    Frame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMTextFrame,
    TextFrame,
    TranscriptionFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from persian_voice.processors.persian_sanitizer import (
    ContextTrimProcessor,
    PersianSanitizerProcessor,
)


class _RecordingProcessor(FrameProcessor):
    """Test helper that records all frames pushed downstream."""

    def __init__(self):
        super().__init__(enable_direct_mode=True)
        self.frames: list[Frame] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        self.frames.append(frame)


def _wire(processor: FrameProcessor) -> _RecordingProcessor:
    recorder = _RecordingProcessor()
    processor.link(recorder)
    return recorder


@pytest.mark.asyncio
async def test_sanitizer_splits_immediately_on_sentence_endings():
    sanitizer = PersianSanitizerProcessor(comma_min_chars=24, enable_direct_mode=True)
    recorder = _wire(sanitizer)

    for tok in ["سلام ", "دوست من؟ ", "خوبي!"]:
        await sanitizer.process_frame(LLMTextFrame(text=tok), FrameDirection.DOWNSTREAM)

    emitted_texts = [f.text for f in recorder.frames if isinstance(f, LLMTextFrame)]
    assert emitted_texts == ["سلام دوست من؟", "خوبی!"]
    assert sanitizer.buffer == ""


@pytest.mark.asyncio
async def test_sanitizer_delays_comma_split_until_threshold():
    sanitizer = PersianSanitizerProcessor(comma_min_chars=24, enable_direct_mode=True)
    recorder = _wire(sanitizer)

    # Short clause before comma (< 24 chars) should remain buffered.
    await sanitizer.process_frame(LLMTextFrame(text="سلام، "), FrameDirection.DOWNSTREAM)
    assert [f for f in recorder.frames if isinstance(f, LLMTextFrame)] == []

    # Second clause pushes total length past 24 chars and ends with comma.
    await sanitizer.process_frame(
        LLMTextFrame(text="امروز هوا خیلی خوب و عالیه، "),
        FrameDirection.DOWNSTREAM,
    )
    emitted = [f.text for f in recorder.frames if isinstance(f, LLMTextFrame)]
    assert emitted == ["سلام، امروز هوا خیلی خوب و عالیه،"]

    # Remainder flushes on LLMFullResponseEndFrame.
    await sanitizer.process_frame(
        LLMTextFrame(text="چه کمكي می\u200cتونم بکنم"),
        FrameDirection.DOWNSTREAM,
    )
    await sanitizer.process_frame(LLMFullResponseEndFrame(), FrameDirection.DOWNSTREAM)

    emitted = [f.text for f in recorder.frames if isinstance(f, LLMTextFrame)]
    assert emitted == [
        "سلام، امروز هوا خیلی خوب و عالیه،",
        "چه کمکی می\u200cتونم بکنم",
    ]
    assert any(isinstance(f, LLMFullResponseEndFrame) for f in recorder.frames)


@pytest.mark.asyncio
async def test_sanitizer_strips_markdown_and_emojis_in_stream():
    sanitizer = PersianSanitizerProcessor(comma_min_chars=24, enable_direct_mode=True)
    recorder = _wire(sanitizer)

    await sanitizer.process_frame(
        TextFrame(text="**سلام** دوست من 😊."),
        FrameDirection.DOWNSTREAM,
    )
    emitted = [f.text for f in recorder.frames if isinstance(f, LLMTextFrame)]
    assert emitted == ["سلام دوست من."]


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupt_cls", [InterruptionFrame, CancelFrame])
async def test_sanitizer_clears_buffer_on_interruption(interrupt_cls):
    sanitizer = PersianSanitizerProcessor(comma_min_chars=24, enable_direct_mode=True)
    recorder = _wire(sanitizer)

    await sanitizer.process_frame(
        LLMTextFrame(text="این متن ناتمام نباید "),
        FrameDirection.DOWNSTREAM,
    )
    assert sanitizer.buffer != ""

    await sanitizer.process_frame(interrupt_cls(), FrameDirection.DOWNSTREAM)
    assert sanitizer.buffer == ""
    assert any(isinstance(f, interrupt_cls) for f in recorder.frames)

    # Subsequent end-of-response must NOT emit stale text from before barge-in.
    await sanitizer.process_frame(LLMFullResponseEndFrame(), FrameDirection.DOWNSTREAM)
    emitted = [f.text for f in recorder.frames if isinstance(f, LLMTextFrame)]
    assert emitted == []


@pytest.mark.asyncio
async def test_sanitizer_passes_through_transcription_frames():
    sanitizer = PersianSanitizerProcessor(enable_direct_mode=True)
    recorder = _wire(sanitizer)

    tframe = TranscriptionFrame(text="سلام", user_id="u1", timestamp="2026-01-01T00:00:00Z")
    await sanitizer.process_frame(tframe, FrameDirection.DOWNSTREAM)

    assert recorder.frames == [tframe]
    assert sanitizer.buffer == ""


@pytest.mark.asyncio
async def test_context_trim_processor_preserves_system_and_caps_turns():
    trimmer = ContextTrimProcessor(max_turns=2, enable_direct_mode=True)
    recorder = _wire(trimmer)

    messages = [{"role": "system", "content": "SYS"}]
    for i in range(5):
        messages.append({"role": "user", "content": f"u{i}"})
        messages.append({"role": "assistant", "content": f"a{i}"})

    ctx = LLMContext(messages=messages)
    await trimmer.process_frame(LLMContextFrame(context=ctx), FrameDirection.DOWNSTREAM)

    kept = ctx.get_messages()
    assert kept[0] == {"role": "system", "content": "SYS"}
    # Last 2 turns => 4 dialog messages (u3, a3, u4, a4)
    assert kept[1:] == [
        {"role": "user", "content": "u3"},
        {"role": "assistant", "content": "a3"},
        {"role": "user", "content": "u4"},
        {"role": "assistant", "content": "a4"},
    ]
    assert len(recorder.frames) == 1


@pytest.mark.asyncio
async def test_sanitizer_converts_streamed_persian_numbers_and_decimals():
    sanitizer = PersianSanitizerProcessor(comma_min_chars=24, enable_direct_mode=True)
    recorder = _wire(sanitizer)

    for tok in ["جمع کل ", "123. ", "قیمت ", "12.", "5 تومان است."]:
        await sanitizer.process_frame(LLMTextFrame(text=tok), FrameDirection.DOWNSTREAM)
    await sanitizer.process_frame(LLMFullResponseEndFrame(), FrameDirection.DOWNSTREAM)

    emitted = [f.text for f in recorder.frames if isinstance(f, LLMTextFrame)]
    assert emitted == [
        "جمع کل صد و بیست و سه.",
        "قیمت دوازده ممیز پنج تومان است.",
    ]
