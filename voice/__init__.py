"""Real-time voice agent pipeline: mic capture, streaming STT, LLM turn loop, TTS."""

from voice.agent import (
    SpokenTurn,
    VoiceAgent,
    create_agent,
    create_agent_from_env,
)
from voice.real import (
    ApiKeyMissing,
    OpenAITTSSynthesizer,
    ProviderError,
    WhisperTranscriber,
    available_synthesizers,
    available_transcribers,
)
from voice.audio import (
    bytes_to_samples,
    frame_duration_ms,
    resample_linear,
    samples_for_ms,
    samples_to_bytes,
    validate_sample_rate,
)
from voice.barge_in import BargeInController, Interruption, speak_interruptibly
from voice.fake_mic import FakeMicSource
from voice.playback import PlaybackQueue, enqueue_speech
from voice.ring_buffer import RingBuffer
from voice.llm import (
    ChatMessage,
    Conversation,
    FakeLanguageModel,
    LanguageModel,
    Turn,
    create_language_model,
    run_conversation,
)
from voice.memory import Fact, Memory
from voice.tools import (
    FakeWeatherProvider,
    Tool,
    ToolCall,
    ToolRegistry,
    ToolResult,
    WeatherProvider,
    create_time_tool,
    create_weather_tool,
    default_tool_registry,
)
from voice.stt import (
    FakeTranscriber,
    Transcription,
    TranscriptionStream,
    Transcriber,
    create_transcriber,
    transcribe_frames,
    transcribe_segment,
)
from voice.tts import (
    AudioChunk,
    FakeSynthesizer,
    Synthesizer,
    create_synthesizer,
    word_frequency,
)
from voice.vad import (
    SpeechSegment,
    VadEvent,
    VoiceActivityDetector,
    detect_speech,
    frame_rms,
)
from voice.wav_io import read_wav, write_wav

__all__ = [
    "SpokenTurn",
    "VoiceAgent",
    "create_agent",
    "create_agent_from_env",
    "ApiKeyMissing",
    "OpenAITTSSynthesizer",
    "ProviderError",
    "WhisperTranscriber",
    "available_synthesizers",
    "available_transcribers",
    "BargeInController",
    "Interruption",
    "speak_interruptibly",
    "bytes_to_samples",
    "frame_duration_ms",
    "resample_linear",
    "samples_for_ms",
    "samples_to_bytes",
    "validate_sample_rate",
    "FakeMicSource",
    "PlaybackQueue",
    "enqueue_speech",
    "RingBuffer",
    "ChatMessage",
    "Conversation",
    "FakeLanguageModel",
    "LanguageModel",
    "Turn",
    "create_language_model",
    "run_conversation",
    "Fact",
    "Memory",
    "FakeWeatherProvider",
    "Tool",
    "ToolCall",
    "ToolRegistry",
    "ToolResult",
    "WeatherProvider",
    "create_time_tool",
    "create_weather_tool",
    "default_tool_registry",
    "FakeTranscriber",
    "Transcription",
    "TranscriptionStream",
    "Transcriber",
    "create_transcriber",
    "transcribe_frames",
    "transcribe_segment",
    "AudioChunk",
    "FakeSynthesizer",
    "Synthesizer",
    "create_synthesizer",
    "word_frequency",
    "SpeechSegment",
    "VadEvent",
    "VoiceActivityDetector",
    "detect_speech",
    "frame_rms",
    "read_wav",
    "write_wav",
]
