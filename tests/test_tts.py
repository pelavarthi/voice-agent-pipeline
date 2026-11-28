import pytest

from voice.audio import samples_for_ms
from voice.tts import (
    AudioChunk,
    FakeSynthesizer,
    create_synthesizer,
    word_frequency,
)

RATE = 16000


def test_one_shot_duration_matches_words_and_gaps():
    result = FakeSynthesizer().synthesize("hello world")
    # 150 ms per word, 20 ms gap between words: 150 + 20 + 150 = 320 ms.
    assert len(result.samples) == samples_for_ms(320, RATE)
    assert result.is_last
    assert result.duration_ms == 320


def test_one_shot_is_a_single_chunk():
    result = FakeSynthesizer().synthesize("one two three")
    assert isinstance(result, AudioChunk)
    assert result.sample_rate == RATE


def test_different_words_sound_different():
    first = FakeSynthesizer().synthesize("aaa").samples
    second = FakeSynthesizer().synthesize("zzz").samples
    assert first != second
    assert word_frequency("aaa") != word_frequency("zzz")


def test_same_word_synthesizes_the_same_audio():
    synth = FakeSynthesizer()
    assert synth.synthesize("hello").samples == synth.synthesize("hello").samples


def test_empty_text_synthesizes_to_an_empty_final():
    result = FakeSynthesizer().synthesize("")
    assert result.samples == []
    assert result.is_last


def test_whitespace_only_is_empty_too():
    assert FakeSynthesizer().synthesize("   ").samples == []


def test_streaming_yields_one_chunk_per_word():
    chunks = list(FakeSynthesizer().stream_synthesize("one two three"))
    assert len(chunks) == 3
    assert [c.duration_ms for c in chunks] == [170, 170, 150]
    assert [c.is_last for c in chunks] == [False, False, True]


def test_streaming_joins_to_the_one_shot_audio():
    synth = FakeSynthesizer()
    joined = []
    for chunk in synth.stream_synthesize("hello world"):
        joined.extend(chunk.samples)
    assert joined == synth.synthesize("hello world").samples


def test_streaming_empty_text_yields_one_empty_final():
    chunks = list(FakeSynthesizer().stream_synthesize(""))
    assert len(chunks) == 1
    assert chunks[0].samples == []
    assert chunks[0].is_last


def test_custom_word_length_changes_duration():
    result = FakeSynthesizer(ms_per_word=100).synthesize("a b")
    # 100 + 20 + 100 = 220 ms.
    assert len(result.samples) == samples_for_ms(220, RATE)


def test_no_gap_when_gap_is_zero():
    result = FakeSynthesizer(gap_ms=0).synthesize("a b")
    assert len(result.samples) == samples_for_ms(300, RATE)


def test_bad_settings_are_rejected():
    with pytest.raises(ValueError):
        FakeSynthesizer(ms_per_word=0)
    with pytest.raises(ValueError):
        FakeSynthesizer(gap_ms=-1)
    with pytest.raises(ValueError):
        FakeSynthesizer(amplitude=0)


def test_unsupported_sample_rate_is_rejected():
    synth = FakeSynthesizer()
    with pytest.raises(ValueError):
        synth.synthesize("hello", sample_rate=11025)
    with pytest.raises(ValueError):
        list(synth.stream_synthesize("hello", sample_rate=11025))


def test_stream_works_at_8khz():
    result = FakeSynthesizer().synthesize("hello world", sample_rate=8000)
    assert len(result.samples) == samples_for_ms(320, 8000)
    assert result.sample_rate == 8000


def test_create_synthesizer_factory():
    assert isinstance(create_synthesizer("fake"), FakeSynthesizer)
    assert isinstance(
        create_synthesizer("fake", ms_per_word=100), FakeSynthesizer
    )
    with pytest.raises(ValueError):
        create_synthesizer("elevenlabs")
