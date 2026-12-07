#!/usr/bin/env python3
"""End-to-end demo: run the whole voice agent on a scripted call and
check the guarantees, not just show them.

    python demo/demo.py

The demo talks to the agent with the fake adapters — no mic, no API
key — then checks seven things and exits 1 if any of them fails, so
it doubles as a smoke test.
"""

import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from voice.agent import VoiceAgent, create_agent  # noqa: E402
from voice.audio import sine_wave  # noqa: E402
from voice.vad import detect_speech  # noqa: E402

RATE = 16000
FRAME = 320  # samples in a 20 ms frame at 16 kHz

# The call: introduce yourself, ask about the weather and the time.
SCRIPT = [
    "my name is Pranav",
    "what's the weather in Charlottesville",
    "what time is it in London",
]

# A long reply, so talking over it has something to cut off.
BARGE_IN_LINE = "tell me a joke"


@dataclass
class Check:
    """One guarantee the demo asserts, with what it found."""

    name: str
    passed: bool
    detail: str = ""


@dataclass
class DemoResult:
    """Everything the demo ran, and whether every check passed."""

    checks: list = field(default_factory=list)
    turns: list = field(default_factory=list)
    latencies_ms: list = field(default_factory=list)

    @property
    def passed(self):
        return all(check.passed for check in self.checks)


def _loud_frame():
    return sine_wave(440, 20, RATE, amplitude=12000)


def _quiet_frame():
    return [0] * FRAME


def _barge_in_frames():
    # Quiet through the first chunk, then loud: the VAD confirms
    # speech on the fifth loud frame, during the second chunk.
    return ([_quiet_frame()] * 8 + [_loud_frame()] * 10
            + [_quiet_frame()] * 50)


def _tone_then_silence():
    # One second of tone, one second of quiet: one speech segment.
    return sine_wave(440, 1000, RATE, amplitude=12000) + [0] * RATE


def run_demo(script=None, agent=None, output_fn=print):
    """Run the scripted call and check the guarantees.

    Prints the transcript and the latency of each turn as it goes,
    then the check list. Returns a DemoResult; nothing here raises
    on a failed check, so the caller decides the exit code.
    """
    agent = agent or create_agent()
    turns = []
    latencies = []
    for line in script or SCRIPT:
        turn = agent.respond(line)
        turns.append(turn)
        latencies.append(agent.last_latency.total_ms)
        output_fn(f"you: {turn.user_text}")
        output_fn(f"agent: {turn.spoken_text}")
        if turn.tool_used:
            output_fn(f"[looked up {turn.tool_used}]")
        output_fn(agent.last_latency.render())
    barge_in = agent.respond(BARGE_IN_LINE, mic_frames=_barge_in_frames())
    turns.append(barge_in)
    latencies.append(agent.last_latency.total_ms)
    output_fn(f"you: {barge_in.user_text} (talking over the reply)")
    output_fn(f"agent: {barge_in.spoken_text}")
    output_fn(f"[cut off — discarded: {barge_in.discarded_text}]")
    output_fn(agent.last_latency.render())

    segments = detect_speech(_tone_then_silence())
    checks = [
        Check(
            "every turn answered out loud",
            all(t.reply_text and t.chunks_played > 0 and t.audio_ms > 0
                for t in turns),
            f"{len(turns)} turns, all with a reply and audio",
        ),
        Check(
            "memory remembers the name",
            agent.memory.get("name") == "Pranav",
            f"name is {agent.memory.get('name')!r}",
        ),
        Check(
            "weather question used the weather tool",
            turns[1].tool_used == "weather",
            f"tool used: {turns[1].tool_used or 'none'}",
        ),
        Check(
            "time question used the time tool",
            turns[2].tool_used == "time",
            f"tool used: {turns[2].tool_used or 'none'}",
        ),
        Check(
            "every turn inside the 800 ms budget",
            all(ms <= 800 for ms in latencies),
            "slowest turn "
            f"{max(latencies):.0f} ms" if latencies else "no turns ran",
        ),
        Check(
            "talking over the agent cuts it off",
            barge_in.interrupted and bool(barge_in.discarded_text),
            f"spoke {barge_in.spoken_text!r}, "
            f"discarded {barge_in.discarded_text!r}",
        ),
        Check(
            "the mic hears speech when it starts and stops",
            len(segments) == 1,
            f"{len(segments)} speech segment(s) in a tone then silence",
        ),
    ]
    for check in checks:
        mark = "PASS" if check.passed else "FAIL"
        output_fn(f"[{mark}] {check.name} — {check.detail}")
    notes = agent.memory.summary()
    if notes:
        output_fn(notes)
    return DemoResult(checks=checks, turns=turns, latencies_ms=latencies)


def main(argv=None):
    """Run the demo from the command line; exit 0 when every check
    passes, 1 when any of them fails."""
    result = run_demo()
    if result.passed:
        print("demo passed: all 7 checks green")
        return 0
    print("demo failed: one or more checks did not pass")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
