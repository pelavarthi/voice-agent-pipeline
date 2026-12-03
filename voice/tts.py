"""Text-to-speech adapters: interface, fake synthesizer, chunked output.

A Synthesizer turns text into audio. It works two ways: one-shot, for a
whole reply at once, and streaming, for audio that arrives chunk by chunk
so playback can start before the sentence is done. Real TTS (Day 10)
plugs in behind the same interface; the fake synthesizer turns each word
into a short tone, so the whole pipeline is testable with no API key and
no speakers.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from voice.audio import (
    DEFAULT_SAMPLE_RATE,
    frame_duration_ms,
    samples_for_ms,
    sine_wave,
    validate_sample_rate,
)

DEFAULT_MS_PER_WORD = 150  # how long the fake voice spends on each word
DEFAULT_GAP_MS = 20  # silence between words
DEFAULT_AMPLITUDE = 8000


@dataclass
class AudioChunk:
    """One piece of synthesized audio: PCM16 samples plus its place."""

    samples: list
    sample_rate: int = DEFAULT_SAMPLE_RATE
    is_last: bool = False

    @property
    def duration_ms(self):
        return frame_duration_ms(len(self.samples), self.sample_rate)


def word_frequency(word):
    """Deterministic pitch for a word, so different words sound different."""
    return 300 + sum(word.encode()) % 300


class Synthesizer(ABC):
    """Turns text into audio, one-shot or streaming."""

    @abstractmethod
    def synthesize(self, text, sample_rate=DEFAULT_SAMPLE_RATE):
        """Synthesize a whole reply at once; returns an AudioChunk."""

    @abstractmethod
    def stream_synthesize(self, text, sample_rate=DEFAULT_SAMPLE_RATE):
        """Synthesize chunk by chunk; yields AudioChunks, last one is_last."""


class FakeSynthesizer(Synthesizer):
    """A synthesizer that turns each word into a short tone.

    One tone per word, at a pitch set by the word itself, with a short
    silence after each word except the last — enough structure to tell
    words apart in a waveform, without pretending to be speech. Empty
    text synthesizes to an empty final chunk, so the caller still gets
    its end-of-utterance marker.
    """

    def __init__(self, ms_per_word=DEFAULT_MS_PER_WORD,
                 gap_ms=DEFAULT_GAP_MS, amplitude=DEFAULT_AMPLITUDE):
        if ms_per_word <= 0:
            raise ValueError("ms_per_word must be positive")
        if gap_ms < 0:
            raise ValueError("gap_ms must not be negative")
        if amplitude <= 0:
            raise ValueError("amplitude must be positive")
        self.ms_per_word = ms_per_word
        self.gap_ms = gap_ms
        self.amplitude = amplitude

    def _word_samples(self, word, sample_rate, last):
        samples = sine_wave(
            word_frequency(word), self.ms_per_word,
            sample_rate, amplitude=self.amplitude,
        )
        if not last:
            samples += [0] * samples_for_ms(self.gap_ms, sample_rate)
        return samples

    def stream_synthesize(self, text, sample_rate=DEFAULT_SAMPLE_RATE):
        validate_sample_rate(sample_rate)
        words = text.split()
        if not words:
            yield AudioChunk(samples=[], sample_rate=sample_rate,
                             is_last=True)
            return
        for i, word in enumerate(words):
            last = i == len(words) - 1
            yield AudioChunk(
                samples=self._word_samples(word, sample_rate, last),
                sample_rate=sample_rate,
                is_last=last,
            )

    def synthesize(self, text, sample_rate=DEFAULT_SAMPLE_RATE):
        samples = []
        for chunk in self.stream_synthesize(text, sample_rate):
            samples.extend(chunk.samples)
        return AudioChunk(samples=samples, sample_rate=sample_rate,
                          is_last=True)


def create_synthesizer(kind="fake", **kwargs):
    """Build a synthesizer by name: fake, or openai with an API key.

    OpenAI reads its key from OPENAI_API_KEY unless api_key is passed,
    and raises ApiKeyMissing when there is no key to use.
    """
    if kind == "fake":
        return FakeSynthesizer(**kwargs)
    if kind == "openai":
        from voice.real import OpenAITTSSynthesizer

        return OpenAITTSSynthesizer(**kwargs)
    raise ValueError(f"unknown synthesizer: {kind}")
