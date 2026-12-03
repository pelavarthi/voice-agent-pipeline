import json
import urllib.error

import pytest

from voice.agent import create_agent_from_env
from voice.audio import bytes_to_samples, samples_to_bytes
from voice.real import (
    ApiKeyMissing,
    OpenAITTSSynthesizer,
    ProviderError,
    WhisperTranscriber,
    available_synthesizers,
    available_transcribers,
)
from voice.stt import create_transcriber
from voice.tts import FakeSynthesizer, create_synthesizer

RATE = 16000


class FakeResponse:
    """A canned HTTP response: read() hands back its chunks in order."""

    def __init__(self, chunks):
        self._chunks = list(chunks)

    def read(self, n=-1):
        if not self._chunks:
            return b""
        if n is None or n < 0:
            data = b"".join(self._chunks)
            self._chunks = []
            return data
        chunk = self._chunks[0]
        if len(chunk) <= n:
            self._chunks.pop(0)
            return chunk
        self._chunks[0] = chunk[n:]
        return chunk[:n]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture(autouse=True)
def no_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


def fake_urlopen(monkeypatch, response=None, error=None):
    """Swap in a fake urlopen; returns the list of requests it saw."""
    seen = []

    def _fake(request, timeout=None):
        seen.append(request)
        if error is not None:
            raise error
        return response

    monkeypatch.setattr("urllib.request.urlopen", _fake)
    return seen


def pcm_bytes(samples):
    return samples_to_bytes(samples)


def test_whisper_transcribes_one_shot(monkeypatch):
    response = FakeResponse([json.dumps({"text": "hello world"}).encode()])
    seen = fake_urlopen(monkeypatch, response)
    result = WhisperTranscriber(api_key="test-key").transcribe(
        [1000] * RATE
    )
    assert result.text == "hello world"
    assert result.is_final
    assert result.end_ms == 1000
    request = seen[0]
    assert request.full_url == "https://api.openai.com/v1/audio/transcriptions"
    assert request.headers["Authorization"] == "Bearer test-key"
    assert b"whisper-1" in request.data
    assert b"RIFF" in request.data  # the audio goes up as a WAV file


def test_whisper_uses_env_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    response = FakeResponse([json.dumps({"text": "hi"}).encode()])
    seen = fake_urlopen(monkeypatch, response)
    WhisperTranscriber().transcribe([1000] * 100)
    assert seen[0].headers["Authorization"] == "Bearer env-key"


def test_whisper_missing_key_refuses_to_build():
    with pytest.raises(ApiKeyMissing, match="OPENAI_API_KEY"):
        WhisperTranscriber()


def test_whisper_empty_audio_makes_no_request(monkeypatch):
    seen = fake_urlopen(monkeypatch, FakeResponse([]))
    result = WhisperTranscriber(api_key="test-key").transcribe([])
    assert result.text == ""
    assert result.is_final
    assert seen == []


def test_whisper_provider_error_carries_status(monkeypatch):
    error = urllib.error.HTTPError(
        "https://api.openai.com/v1/audio/transcriptions",
        401, "Unauthorized", {}, None,
    )
    fake_urlopen(monkeypatch, error=error)
    with pytest.raises(ProviderError, match="401") as excinfo:
        WhisperTranscriber(api_key="bad-key").transcribe([1000] * 100)
    assert excinfo.value.status == 401


def test_whisper_stream_buffers_until_finish(monkeypatch):
    response = FakeResponse([json.dumps({"text": "hello world"}).encode()])
    fake_urlopen(monkeypatch, response)
    stream = WhisperTranscriber(api_key="test-key").stream()
    # No partials: Whisper's API is not streaming, so push yields nothing.
    assert stream.push([1000] * 320) == []
    assert stream.push([1000] * 320) == []
    finals = stream.finish()
    assert len(finals) == 1
    assert finals[0].text == "hello world"
    assert finals[0].is_final
    assert stream.finish() == []


def test_whisper_stream_with_no_audio_returns_nothing():
    stream = WhisperTranscriber(api_key="test-key").stream()
    assert stream.finish() == []


def test_tts_streams_pcm_chunks(monkeypatch):
    # 240 samples at the native 24 kHz = 10 ms; resampled to 160 at 16 kHz.
    first = pcm_bytes([1000] * 240)
    second = pcm_bytes([-1000] * 240)
    seen = fake_urlopen(monkeypatch, FakeResponse([first, second]))
    chunks = list(
        OpenAITTSSynthesizer(api_key="test-key").stream_synthesize("hi")
    )
    assert [len(c.samples) for c in chunks] == [160, 160]
    assert [c.is_last for c in chunks] == [False, True]
    assert chunks[0].sample_rate == RATE
    request = seen[0]
    assert request.full_url == "https://api.openai.com/v1/audio/speech"
    assert request.headers["Authorization"] == "Bearer test-key"
    payload = json.loads(request.data.decode())
    assert payload["model"] == "tts-1"
    assert payload["input"] == "hi"
    assert payload["response_format"] == "pcm"


def test_tts_at_native_rate_passes_samples_through(monkeypatch):
    samples = [1000, -1000, 2000, -2000]
    fake_urlopen(monkeypatch, FakeResponse([pcm_bytes(samples)]))
    chunks = list(
        OpenAITTSSynthesizer(api_key="test-key").stream_synthesize(
            "hi", sample_rate=24000
        )
    )
    assert len(chunks) == 1
    assert chunks[0].samples == samples
    assert chunks[0].is_last


def test_tts_one_shot_joins_the_stream(monkeypatch):
    synth = OpenAITTSSynthesizer(api_key="test-key")
    fake_urlopen(
        monkeypatch,
        FakeResponse([pcm_bytes([1000] * 240), pcm_bytes([-1000] * 240)]),
    )
    joined = []
    for chunk in synth.stream_synthesize("hi"):
        joined.extend(chunk.samples)
    # A fresh response for the one-shot call: the first one is spent.
    fake_urlopen(
        monkeypatch,
        FakeResponse([pcm_bytes([1000] * 240), pcm_bytes([-1000] * 240)]),
    )
    result = synth.synthesize("hi")
    assert result.samples == joined
    assert result.is_last


def test_tts_empty_text_makes_no_request(monkeypatch):
    seen = fake_urlopen(monkeypatch, FakeResponse([]))
    result = OpenAITTSSynthesizer(api_key="test-key").synthesize("   ")
    assert result.samples == []
    assert result.is_last
    assert seen == []


def test_tts_missing_key_refuses_to_build():
    with pytest.raises(ApiKeyMissing, match="OPENAI_API_KEY"):
        OpenAITTSSynthesizer()


def test_create_transcriber_factory_with_whisper():
    transcriber = create_transcriber("whisper", api_key="test-key")
    assert isinstance(transcriber, WhisperTranscriber)
    with pytest.raises(ApiKeyMissing):
        create_transcriber("whisper")
    with pytest.raises(ValueError):
        create_transcriber("deepgram", api_key="test-key")


def test_create_synthesizer_factory_with_openai():
    synthesizer = create_synthesizer("openai", api_key="test-key")
    assert isinstance(synthesizer, OpenAITTSSynthesizer)
    with pytest.raises(ApiKeyMissing):
        create_synthesizer("openai")
    with pytest.raises(ValueError):
        create_synthesizer("elevenlabs")


def test_available_kinds_follow_the_env_key(monkeypatch):
    assert available_transcribers() == ["fake"]
    assert available_synthesizers() == ["fake"]
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    assert available_transcribers() == ["fake", "whisper"]
    assert available_synthesizers() == ["fake", "openai"]


def test_agent_from_env_falls_back_to_fake_without_a_key():
    agent = create_agent_from_env()
    assert isinstance(agent.synthesizer, FakeSynthesizer)


def test_agent_from_env_uses_openai_with_a_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    agent = create_agent_from_env()
    assert isinstance(agent.synthesizer, OpenAITTSSynthesizer)
