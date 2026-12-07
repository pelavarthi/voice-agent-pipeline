"""Tests for voice/benchmarks.py."""

from voice.agent import VoiceAgent
from voice.audio import DEFAULT_SAMPLE_RATE, samples_for_ms
from voice.benchmarks import (
    DEFAULT_CHUNK_SIZES_MS,
    StageStats,
    benchmark_llm,
    benchmark_streaming_stt,
    benchmark_synthesizer,
    benchmark_transcriber,
    benchmark_turn,
    run_benchmarks,
    time_call,
    tune_chunk_sizes,
)
from voice.llm import ChatMessage, FakeLanguageModel
from voice.stt import FakeTranscriber
from voice.tts import FakeSynthesizer


def test_stage_stats_math():
    stats = StageStats("x", [10.0, 20.0, 30.0, 40.0, 50.0,
                             60.0, 70.0, 80.0, 90.0, 100.0])
    assert stats.count == 10
    assert stats.mean_ms == 55.0
    assert stats.median_ms == 55.0
    assert stats.p90_ms == 100.0
    assert stats.min_ms == 10.0
    assert stats.max_ms == 100.0


def test_stage_stats_empty():
    stats = StageStats("x", [])
    assert stats.count == 0
    assert stats.mean_ms == 0.0
    assert stats.median_ms == 0.0
    assert stats.p90_ms == 0.0
    assert stats.min_ms == 0.0
    assert stats.max_ms == 0.0


def test_time_call_runs_fn_repeatedly():
    calls = []

    def fn():
        calls.append(1)

    samples = time_call(fn, repeats=5)
    assert len(calls) == 5
    assert len(samples) == 5
    assert all(ms >= 0 for ms in samples)


def test_benchmark_transcriber():
    samples = [0] * samples_for_ms(2000, DEFAULT_SAMPLE_RATE)
    stats = benchmark_transcriber(FakeTranscriber(), samples, repeats=5)
    assert stats.name == "stt"
    assert stats.count == 5
    assert stats.mean_ms >= 0


def test_benchmark_streaming_stt_first_partial_before_total():
    samples = [0] * samples_for_ms(2000, DEFAULT_SAMPLE_RATE)
    frame_len = samples_for_ms(20, DEFAULT_SAMPLE_RATE)
    frames = [samples[i:i + frame_len]
              for i in range(0, len(samples), frame_len)]
    result = benchmark_streaming_stt(FakeTranscriber(), frames, repeats=3)
    assert result["first_partial"].count == 3
    assert result["total"].count == 3
    assert result["first_partial"].mean_ms <= result["total"].mean_ms


def test_benchmark_synthesizer_first_chunk_before_total():
    result = benchmark_synthesizer(FakeSynthesizer(), repeats=3)
    assert result["one_shot"].count == 3
    assert result["first_chunk"].count == 3
    assert result["first_chunk"].mean_ms <= result["one_shot"].mean_ms


def test_benchmark_llm_first_word_before_full_reply():
    messages = [ChatMessage(role="user", content="hello")]
    result = benchmark_llm(FakeLanguageModel(), messages, repeats=3)
    assert result["full_reply"].count == 3
    assert result["first_word"].count == 3
    # The fake computes the whole reply before yielding the first
    # word, so the first word takes about as long as a full reply —
    # allow a small margin for timer noise. A real streaming model
    # would beat the full reply by a wide margin.
    assert result["first_word"].mean_ms <= result["full_reply"].mean_ms + 5.0


def test_benchmark_turn_measures_end_to_end_and_stages():
    result = benchmark_turn(VoiceAgent(), repeats=2)
    assert result["turn"].count == 4  # 2 repeats x 2 lines
    assert result["turn"].mean_ms >= 0
    assert "llm" in result
    assert "tts" in result
    assert result["llm"].count == 4
    assert result["tts"].count == 4


def test_tune_chunk_sizes_recommends_a_tried_size():
    results, recommended = tune_chunk_sizes(FakeTranscriber())
    assert [r.size_ms for r in results] == list(DEFAULT_CHUNK_SIZES_MS)
    assert recommended.size_ms in DEFAULT_CHUNK_SIZES_MS
    assert all(r.mean_push_ms >= 0 for r in results)
    assert all(r.first_partial_ms >= 0 for r in results)
    assert all(0 <= r.overhead for r in results)
    # The smallest size wins when every push is cheap.
    assert recommended.size_ms == min(DEFAULT_CHUNK_SIZES_MS)


def test_run_benchmarks_report_renders():
    report = run_benchmarks(repeats=2)
    assert report.recommended_chunk_ms in DEFAULT_CHUNK_SIZES_MS
    text = report.render()
    for word in ("stt", "llm", "tts", "end-to-end turn",
                 "chunk size sweep", "recommended chunk size"):
        assert word in text
