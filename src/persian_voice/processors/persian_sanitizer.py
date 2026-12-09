"""Custom FrameProcessors for Persian/English text sanitization and context trimming."""

from __future__ import annotations

import re

import pipecat.frames.frames as frames
from pipecat.frames.frames import (
    CancelFrame,
    Frame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMTextFrame,
    TextFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from persian_voice.config import normalize_language
from persian_voice.text_norm import normalize_text

_START_INTERRUPTION_FRAME = getattr(frames, "StartInterruptionFrame", None)
_INTERRUPTION_TYPES: tuple[type[Frame], ...] = tuple(
    cls
    for cls in (InterruptionFrame, _START_INTERRUPTION_FRAME, CancelFrame)
    if cls is not None
)

# Sentence-ending boundaries flush immediately; clause boundaries flush once
# accumulated text meets `comma_min_chars`.
_BOUNDARY_RE = re.compile(
    r"(?:(?<!\d)\.(?!\d)|\.(?=\s))[.!؟?]*|"  # sentence-ending period(s) (keeps decimal numbers like 3.14 intact)
    r"[!؟?]+|"                                # exclamation / Persian or Latin question mark
    r"\n+|"                                   # newline
    r"(?<!\d)[,،;؛](?!\d)"                    # comma / semicolon not inside numbers
)

_SENTENCE_END_CHARS = frozenset(".!؟?\n")


def _has_speakable_content(text: str) -> bool:
    return any(ch.isalnum() for ch in text)


class PersianSanitizerProcessor(FrameProcessor):
    """Normalize streamed Persian LLM tokens and flush complete clauses to TTS.

    Sits between the LLM service and TTS service:
    - Buffers streamed ``LLMTextFrame`` / plain ``TextFrame`` tokens.
    - Immediately flushes on sentence-ending delimiters (``.``, ``!``, ``؟``, ``?``, ``\\n``).
    - Flushes on clause delimiters (``،``, ``,``, ``؛``, ``;``) once the normalized
      clause reaches ``comma_min_chars`` (preventing tiny 2-word TTS calls).
    - Clears its internal buffer immediately on interruption or cancellation.
    """

    def __init__(self, *, comma_min_chars: int = 24, language: str = "fa", **kwargs):
        super().__init__(**kwargs)
        self._comma_min_chars = max(1, comma_min_chars)
        self._language = normalize_language(language)
        self._buffer = ""

    @property
    def buffer(self) -> str:
        """Current un-flushed buffered text (exposed for inspection/testing)."""
        return self._buffer

    def clear_buffer(self) -> None:
        """Discard any pending buffered text."""
        self._buffer = ""

    def _pop_ready_clauses(self) -> list[str]:
        """Extract all ready-to-speak normalized clauses from the front of the buffer."""
        ready: list[str] = []

        while self._buffer:
            match = _BOUNDARY_RE.search(self._buffer)
            if not match:
                break

            delimiter = match.group(0)
            end_idx = match.end()
            is_sentence_end = any(ch in _SENTENCE_END_CHARS for ch in delimiter)
            candidate_raw = self._buffer[:end_idx]
            normalized = normalize_text(candidate_raw, language=self._language)

            if is_sentence_end:
                self._buffer = self._buffer[end_idx:]
                if normalized and _has_speakable_content(normalized):
                    ready.append(normalized)
                continue

            # Clause boundary (comma / semicolon): only split if long enough.
            if len(normalized) >= self._comma_min_chars and _has_speakable_content(normalized):
                self._buffer = self._buffer[end_idx:]
                ready.append(normalized)
                continue

            # Clause too short so far — look for a later boundary in the buffer.
            next_match = _BOUNDARY_RE.search(self._buffer, pos=end_idx)
            if not next_match:
                break

            # Combine up to the next boundary on the following iteration by finding
            # the first boundary that either ends a sentence or meets the threshold.
            found = False
            search_pos = end_idx
            while True:
                m = _BOUNDARY_RE.search(self._buffer, pos=search_pos)
                if not m:
                    break
                m_end = m.end()
                m_delim = m.group(0)
                m_norm = normalize_text(self._buffer[:m_end], language=self._language)
                if any(ch in _SENTENCE_END_CHARS for ch in m_delim) or (
                    len(m_norm) >= self._comma_min_chars
                ):
                    self._buffer = self._buffer[m_end:]
                    if m_norm and _has_speakable_content(m_norm):
                        ready.append(m_norm)
                    found = True
                    break
                search_pos = m_end

            if not found:
                break

        return ready

    async def _flush_remaining(self, direction: FrameDirection) -> None:
        if not self._buffer:
            return
        normalized = normalize_text(self._buffer, language=self._language)
        self._buffer = ""
        if normalized and _has_speakable_content(normalized):
            await self.push_frame(LLMTextFrame(text=normalized), direction)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, _INTERRUPTION_TYPES):
            self.clear_buffer()
            await self.push_frame(frame, direction)
            return

        # Match LLMTextFrame or bare TextFrame only (avoid TranscriptionFrame, TTSTextFrame, etc.).
        if (
            direction == FrameDirection.DOWNSTREAM
            and (isinstance(frame, LLMTextFrame) or type(frame) is TextFrame)
            and not getattr(frame, "skip_tts", False)
        ):
            self._buffer += frame.text
            for clause in self._pop_ready_clauses():
                await self.push_frame(LLMTextFrame(text=clause), direction)
            return

        if direction == FrameDirection.DOWNSTREAM and isinstance(frame, LLMFullResponseEndFrame):
            await self._flush_remaining(direction)
            await self.push_frame(frame, direction)
            return

        await self.push_frame(frame, direction)


class ContextTrimProcessor(FrameProcessor):
    """Trim conversation history on LLMContextFrame to the last N turns.

    Preserves leading system/developer prompt messages and retains at most
    ``max_turns * 2`` trailing conversational messages to keep small quantized
    Persian models focused without grammar drift.
    """

    def __init__(self, *, max_turns: int = 8, **kwargs):
        super().__init__(**kwargs)
        self._max_turns = max(1, max_turns)

    @staticmethod
    def _msg_role(msg: object) -> str | None:
        if isinstance(msg, dict):
            return msg.get("role")
        return getattr(msg, "role", None)

    @classmethod
    def _is_system_message(cls, msg: object) -> bool:
        return cls._msg_role(msg) in ("system", "developer")

    def trim_messages(self, messages: list) -> list:
        """Return a trimmed copy preserving system messages, recent turns, and tool pairing."""
        system_msgs = [m for m in messages if self._is_system_message(m)]
        dialog_msgs = [m for m in messages if not self._is_system_message(m)]
        max_dialog_msgs = self._max_turns * 2
        if len(dialog_msgs) <= max_dialog_msgs:
            return list(messages)
        kept = list(dialog_msgs[-max_dialog_msgs:])
        # Never leave orphaned leading tool-response messages without their preceding assistant tool_call.
        while kept and self._msg_role(kept[0]) == "tool":
            kept.pop(0)
        return system_msgs + kept

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if direction == FrameDirection.DOWNSTREAM and isinstance(frame, LLMContextFrame):
            current = frame.context.get_messages()
            trimmed = self.trim_messages(current)
            if len(trimmed) != len(current):
                frame.context.set_messages(trimmed)

        await self.push_frame(frame, direction)
