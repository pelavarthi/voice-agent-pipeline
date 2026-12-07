"""Benchmarks: how fast each stage of the pipeline really is.

A voice agent lives or dies on latency — a reply that arrives a second
late feels broken, even when the words are right. This module measures
each stage against the clock: one-shot STT, streaming STT time to the
first partial, LLM reply and time to the first word, TTS synthesis and
time to the first chunk, and the full end-to-end turn. It also sweeps
audio chunk sizes through the streaming transcriber to find the size
that gets partials out fastest without drowning in per-chunk overhead.

Everything runs against the fake adapters by default, so the numbers
are a floor — real providers add network time on top — but the shape
of the report is the same, and the same functions take real adapters.
"""

import argparse
import statistics
import time
from dataclasses import dataclass, field

from voice.audio import DEFAULT_SAMPLE_RATE, samples_for_ms
from voice.llm import ChatMessage, FakeLanguageModel
from voice.stt import FakeTranscriber
from voice.turn_taking import DEFAULT_TOTAL_BUDGET_MS
from voice.tts import FakeSynthesizer

DEFAULT_REPEATS = 10
DEFAULT_CHUNK_SIZES_MS = (10, 20, 40, 80, 160)
DEFAULT_UTTERANCE_MS = 2000
DEFAULT_TEXT = "hello world, how is the weather today"
# A chunk size earns the recommendation when each push costs less
# than this share of the audio it carries; above it, the pipeline
# spends more time handling chunks than listening to them.
MAX_PUSH_OVERHEAD = 0.10


@dataclass
class StageStats:
    """Timings for one stage: every sample, plus the summary numbers."""

    name: str
    samples_ms: list = field(default_factory=list)

    @property
    def count(self):
        return len(self.samples_ms)

    @property
    def mean_ms(self):
        return statistics.fmean(self.samples_ms) if self.samples_ms else 0.0

    @property
    def median_ms(self):
        return statistics.median(self.samples_ms) if self.samples_ms else 0.0

    @property
    def p90_ms(self):
        if not self.samples_ms:
            return 0.0
        ordered = sorted(self.samples_ms)
        return ordered[min(len(ordered) - 1, int(len(ordered) * 0.9))]

    @property
    def min_ms(self):
        return min(self.samples_ms) if self.samples_ms else 0.0

    @property
    def max_ms(self):
        return max(self.samples_ms) if self.samples_ms else 0.0

    def line(self):
        return (
            f"{self.name:<14} {self.count:>3}x  "
            f"mean {self.mean_ms:7.2f}ms  p50 {self.median_ms:7.2f}ms  "
            f"p90 {self.p90_ms:7.2f}ms  max {self.max_ms:7.2f}ms"
        )


def time_call(fn, repeats=DEFAULT_REPEATS):
    """Run fn() repeatedly; returns each run in milliseconds."""
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - started) * 1000)
    return samples


def benchmark_transcriber(transcriber, samples,
                          sample_rate=DEFAULT_SAMPLE_RATE,
                          repeats=DEFAULT_REPEATS):
    """One-shot STT latency: whole utterance in, transcript out."""
    return StageStats(
        "stt",
        time_call(lambda: transcriber.transcribe(samples, sample_rate),
                  repeats),
    )


def benchmark_streaming_stt(transcriber, frames,
                            sample_rate=DEFAULT_SAMPLE_RATE,
                            repeats=DEFAULT_REPEATS):
    """Streaming STT: time to the first partial, and to the final."""
    firsts, totals = [], []
    for _ in range(repeats):
        stream = transcriber.stream(sample_rate)
        started = time.perf_counter()
        first_ms = None
        for frame in frames:
            if stream.push(frame) and first_ms is None:
                first_ms = (time.perf_counter() - started) * 1000
        stream.finish()
        totals.append((time.perf_counter() - started) * 1000)
        firsts.append(first_ms if first_ms is not None else totals[-1])
    return {
        "first_partial": StageStats("stt first partial", firsts),
        "total": StageStats("stt stream total", totals),
    }


def benchmark_synthesizer(synthesizer, text=DEFAULT_TEXT,
                          sample_rate=DEFAULT_SAMPLE_RATE,
                          repeats=DEFAULT_REPEATS):
    """One-shot TTS latency, plus time to the first streamed chunk."""
    one_shot = StageStats(
        "tts",
        time_call(lambda: synthesizer.synthesize(text, sample_rate),
                  repeats),
    )
    firsts = []
    for _ in range(repeats):
        started = time.perf_counter()
        for _chunk in synthesizer.stream_synthesize(text, sample_rate):
            firsts.append((time.perf_counter() - started) * 1000)
            break
    return {
        "one_shot": one_shot,
        "first_chunk": StageStats("tts first chunk", firsts),
    }


def benchmark_llm(model, messages, repeats=DEFAULT_REPEATS):
    """LLM reply latency, plus time to the first streamed word."""
    full = StageStats(
        "llm",
        time_call(lambda: model.reply(messages), repeats),
    )
    firsts = []
    for _ in range(repeats):
        started = time.perf_counter()
        for _word in model.stream_reply(messages):
            firsts.append((time.perf_counter() - started) * 1000)
            break
    return {
        "full_reply": full,
        "first_word": StageStats("llm first word", firsts),
    }


def benchmark_turn(agent, lines=("hello", "tell me a joke"),
                   repeats=DEFAULT_REPEATS):
    """End-to-end turn latency, with the per-stage split from the agent.

    Each repeat runs every line once through respond() and averages
    the wall-clock time per turn; the stage split comes from the
    agent's own latency budget, which it fills in on every turn.
    """
    totals, stages = [], {}
    for _ in range(repeats):
        for line in lines:
            started = time.perf_counter()
            agent.respond(line)
            totals.append((time.perf_counter() - started) * 1000)
            for stage in ("llm", "tts", "playback"):
                ms = agent.last_latency.stage_ms(stage)
                if ms:
                    stages.setdefault(stage, []).append(ms)
    result = {"turn": StageStats("end-to-end turn", totals)}
    for stage, samples in stages.items():
        result[stage] = StageStats(stage, samples)
    return result


@dataclass
class ChunkTuning:
    """One chunk size tried through the streaming transcriber."""

    size_ms: int
    mean_push_ms: float
    first_partial_ms: float

    @property
    def overhead(self):
        """Share of the chunk's audio spent handling the chunk."""
        return self.mean_push_ms / self.size_ms if self.size_ms else 0.0


def tune_chunk_sizes(transcriber, audio_ms=DEFAULT_UTTERANCE_MS,
                     sizes_ms=DEFAULT_CHUNK_SIZES_MS,
                     sample_rate=DEFAULT_SAMPLE_RATE):
    """Sweep frame sizes; recommend the smallest that stays cheap.

    Smaller frames get the first partial out sooner, but each push
    costs the same bookkeeping, so below some size the pipeline spends
    more time pushing than listening. The recommendation is the
    smallest size whose mean push stays under MAX_PUSH_OVERHEAD of the
    audio it carries; when every size is cheap, that is the smallest.
    """
    samples = [0] * samples_for_ms(audio_ms, sample_rate)
    results = []
    for size_ms in sizes_ms:
        frame_len = samples_for_ms(size_ms, sample_rate)
        frames = [samples[i:i + frame_len]
                  for i in range(0, len(samples), frame_len)]
        stream = transcriber.stream(sample_rate)
        started = time.perf_counter()
        pushes, first_ms = 0, None
        for frame in frames:
            if stream.push(frame) and first_ms is None:
                first_ms = (time.perf_counter() - started) * 1000
            pushes += 1
        stream.finish()
        elapsed = (time.perf_counter() - started) * 1000
        results.append(ChunkTuning(
            size_ms=size_ms,
            mean_push_ms=elapsed / max(pushes, 1),
            first_partial_ms=first_ms if first_ms is not None else elapsed,
        ))
    recommended = next(
        (r for r in results if r.overhead <= MAX_PUSH_OVERHEAD),
        results[-1],
    )
    return results, recommended


@dataclass
class BenchmarkReport:
    """Everything run_benchmarks measured, plus the chunk tuning."""

    stages: dict = field(default_factory=dict)
    chunk_sizes: list = field(default_factory=list)
    recommended_chunk_ms: int = DEFAULT_CHUNK_SIZES_MS[0]
    budget_ms: float = DEFAULT_TOTAL_BUDGET_MS

    def render(self):
        lines = ["voice agent benchmarks (fake adapters — a floor, not a ceiling)"]
        for stage in ("stt", "llm", "tts", "turn"):
            stats = self.stages.get(stage)
            if stats is not None:
                lines.append(stats.line())
        for key in ("stt first partial", "tts first chunk", "llm first word"):
            stats = self.stages.get(key)
            if stats is not None:
                lines.append(stats.line())
        turn = self.stages.get("turn")
        if turn is not None:
            verdict = (
                "within budget" if turn.mean_ms <= self.budget_ms
                else "OVER BUDGET — the turn felt slow"
            )
            lines.append(
                f"end-to-end mean {turn.mean_ms:.2f}ms "
                f"/ {self.budget_ms:.0f}ms budget — {verdict}"
            )
        lines.append("")
        lines.append("chunk size sweep (streaming stt):")
        for tuning in self.chunk_sizes:
            lines.append(
                f"  {tuning.size_ms:>4}ms frames  "
                f"push {tuning.mean_push_ms:6.3f}ms  "
                f"first partial {tuning.first_partial_ms:6.2f}ms  "
                f"overhead {tuning.overhead * 100:.1f}%"
            )
        lines.append(
            f"recommended chunk size: {self.recommended_chunk_ms}ms"
        )
        return "\n".join(lines)


def run_benchmarks(repeats=DEFAULT_REPEATS):
    """Run the standard suite against the fake adapters."""
    from voice.agent import VoiceAgent

    transcriber = FakeTranscriber()
    synthesizer = FakeSynthesizer()
    model = FakeLanguageModel()
    samples = [0] * samples_for_ms(DEFAULT_UTTERANCE_MS, DEFAULT_SAMPLE_RATE)
    frame_len = samples_for_ms(20, DEFAULT_SAMPLE_RATE)
    frames = [samples[i:i + frame_len]
              for i in range(0, len(samples), frame_len)]
    messages = [ChatMessage(role="user", content="hello")]

    stages = {}
    stages["stt"] = benchmark_transcriber(transcriber, samples,
                                          repeats=repeats)
    stages.update(benchmark_streaming_stt(transcriber, frames,
                                          repeats=repeats))
    stages.update(benchmark_synthesizer(synthesizer, repeats=repeats))
    stages.update(benchmark_llm(model, messages, repeats=repeats))
    stages.update(benchmark_turn(VoiceAgent(), repeats=repeats))
    chunk_sizes, recommended = tune_chunk_sizes(transcriber)
    return BenchmarkReport(
        stages=stages,
        chunk_sizes=chunk_sizes,
        recommended_chunk_ms=recommended.size_ms,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Benchmark the voice agent pipeline.")
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS,
                        help="runs per measurement (default 10)")
    args = parser.parse_args(argv)
    print(run_benchmarks(repeats=args.repeats).render())


if __name__ == "__main__":
    main()
