"""Real STT/TTS adapters: Whisper transcription and OpenAI speech.

Both adapters talk to OpenAI's HTTP API with the stdlib only, so no new
dependency is needed. The key comes from the OPENAI_API_KEY environment
variable, or an explicit api_key argument; without a key the adapters
refuse to build with ApiKeyMissing, and the caller falls back to the
fake adapters from Days 3 and 5. Nothing here sends audio anywhere
unless a key is present.

Two honest limits: Whisper's API is not streaming, so the streaming
session buffers audio and transcribes once, on finish — push() never
yields partials. And the TTS endpoint returns raw PCM at a fixed
24 kHz, which is resampled to whatever rate the caller asked for.
"""

import io
import json
import os
import urllib.error
import urllib.request
import uuid
import wave

from voice.audio import (
    DEFAULT_SAMPLE_RATE,
    bytes_to_samples,
    frame_duration_ms,
    resample_linear,
    samples_to_bytes,
    validate_sample_rate,
)
from voice.stt import Transcription, TranscriptionStream, Transcriber
from voice.tts import AudioChunk, Synthesizer

OPENAI_API_KEY_ENV = "OPENAI_API_KEY"
OPENAI_BASE_URL = "https://api.openai.com/v1"
WHISPER_URL = f"{OPENAI_BASE_URL}/audio/transcriptions"
TTS_URL = f"{OPENAI_BASE_URL}/audio/speech"
WHISPER_MODEL = "whisper-1"
TTS_MODEL = "tts-1"
TTS_VOICE = "alloy"
# OpenAI returns raw PCM at a fixed 24 kHz when response_format is "pcm".
TTS_NATIVE_SAMPLE_RATE = 24000
DEFAULT_TIMEOUT = 30
TTS_READ_BYTES = 8192


class ApiKeyMissing(RuntimeError):
    """A real adapter was requested but no API key is available."""


class ProviderError(RuntimeError):
    """The provider answered with an error, or could not be reached."""

    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


def _api_key(api_key):
    """Explicit key wins; otherwise read the env var; otherwise refuse."""
    key = api_key or os.environ.get(OPENAI_API_KEY_ENV)
    if not key:
        raise ApiKeyMissing(
            f"no API key: pass api_key or set {OPENAI_API_KEY_ENV}"
        )
    return key


def _post(url, api_key, data, content_type, timeout):
    """POST with a Bearer key; returns the response, errors as ProviderError."""
    request = urllib.request.Request(
        url,
        data=data,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": content_type,
        },
        method="POST",
    )
    try:
        return urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:200]
        raise ProviderError(
            f"provider error {exc.code}: {detail}", status=exc.code
        ) from exc
    except urllib.error.URLError as exc:
        raise ProviderError(f"could not reach provider: {exc.reason}") from exc


def _wav_bytes(samples, sample_rate):
    """PCM16 samples as an in-memory WAV file, for the upload."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(samples_to_bytes(samples))
    return buffer.getvalue()


def _multipart_body(fields, filename, file_bytes):
    """Build a multipart/form-data body: text fields plus one file part."""
    boundary = f"----voice{uuid.uuid4().hex}"
    parts = []
    for name, value in fields.items():
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
            f"{value}\r\n".encode()
        )
    parts.append(
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; '
        f'filename="{filename}"\r\n'
        f"Content-Type: audio/wav\r\n\r\n".encode()
        + file_bytes
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


class WhisperTranscriber(Transcriber):
    """Transcribe with OpenAI Whisper: real speech recognition, no mic.

    One-shot transcribe() sends the whole utterance as a WAV file.
    stream() buffers chunks and transcribes once, on finish, because
    Whisper's API has no streaming mode — so it yields no partials.
    """

    def __init__(self, api_key=None, model=WHISPER_MODEL, language=None,
                 timeout=DEFAULT_TIMEOUT):
        self.api_key = _api_key(api_key)
        self.model = model
        self.language = language
        self.timeout = timeout

    def transcribe(self, samples, sample_rate=DEFAULT_SAMPLE_RATE):
        validate_sample_rate(sample_rate)
        duration = frame_duration_ms(len(samples), sample_rate)
        if not samples:
            return Transcription(text="", end_ms=0.0)
        fields = {"model": self.model}
        if self.language:
            fields["language"] = self.language
        body, content_type = _multipart_body(
            fields, "audio.wav", _wav_bytes(samples, sample_rate)
        )
        with _post(WHISPER_URL, self.api_key, body, content_type,
                   self.timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return Transcription(text=payload.get("text", ""), end_ms=duration)

    def stream(self, sample_rate=DEFAULT_SAMPLE_RATE):
        validate_sample_rate(sample_rate)
        return _WhisperStream(self, sample_rate)


class _WhisperStream(TranscriptionStream):
    """Streaming session for Whisper: buffer now, transcribe on finish."""

    def __init__(self, transcriber, sample_rate):
        self._transcriber = transcriber
        self._sample_rate = sample_rate
        self._samples = []
        self._finished = False

    def push(self, samples):
        if self._finished:
            return []
        self._samples.extend(samples)
        return []

    def finish(self):
        if self._finished:
            return []
        self._finished = True
        if not self._samples:
            return []
        return [self._transcriber.transcribe(self._samples,
                                             self._sample_rate)]


class OpenAITTSSynthesizer(Synthesizer):
    """Speak with OpenAI's TTS endpoint: real voice, no speakers needed.

    The endpoint returns raw PCM at 24 kHz; each chunk read off the
    response is resampled to the rate the caller asked for and yielded
    as it arrives, so playback can start before the reply is done.
    Empty text synthesizes to an empty final chunk without any HTTP call.
    """

    def __init__(self, api_key=None, model=TTS_MODEL, voice=TTS_VOICE,
                 timeout=DEFAULT_TIMEOUT):
        self.api_key = _api_key(api_key)
        self.model = model
        self.voice = voice
        self.timeout = timeout

    def stream_synthesize(self, text, sample_rate=DEFAULT_SAMPLE_RATE):
        validate_sample_rate(sample_rate)
        if not text.split():
            yield AudioChunk(samples=[], sample_rate=sample_rate,
                             is_last=True)
            return
        payload = json.dumps({
            "model": self.model,
            "input": text,
            "voice": self.voice,
            "response_format": "pcm",
        }).encode("utf-8")
        response = _post(TTS_URL, self.api_key, payload,
                         "application/json", self.timeout)
        pending = None
        with response:
            while True:
                data = response.read(TTS_READ_BYTES)
                if not data:
                    break
                samples = bytes_to_samples(data)
                if sample_rate != TTS_NATIVE_SAMPLE_RATE:
                    samples = resample_linear(
                        samples, TTS_NATIVE_SAMPLE_RATE, sample_rate
                    )
                # Hold each chunk back until the next read: only the
                # chunk after the last read is the last one.
                if pending is not None:
                    yield pending
                pending = AudioChunk(samples=samples,
                                     sample_rate=sample_rate, is_last=False)
        if pending is not None:
            pending.is_last = True
            yield pending
        else:
            yield AudioChunk(samples=[], sample_rate=sample_rate,
                             is_last=True)

    def synthesize(self, text, sample_rate=DEFAULT_SAMPLE_RATE):
        samples = []
        for chunk in self.stream_synthesize(text, sample_rate):
            samples.extend(chunk.samples)
        return AudioChunk(samples=samples, sample_rate=sample_rate,
                          is_last=True)


def _key_is_set():
    return bool(os.environ.get(OPENAI_API_KEY_ENV))


def available_transcribers():
    """Transcriber kinds usable right now: fake always, whisper with a key."""
    kinds = ["fake"]
    if _key_is_set():
        kinds.append("whisper")
    return kinds


def available_synthesizers():
    """Synthesizer kinds usable right now: fake always, openai with a key."""
    kinds = ["fake"]
    if _key_is_set():
        kinds.append("openai")
    return kinds
