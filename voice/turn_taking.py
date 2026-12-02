"""Turn-taking polish: endpointing, backchannels, latency budget.

A voice agent feels natural when it answers promptly, hums along
while you talk, and does not keep you waiting. This module holds the
three small pieces that make that happen:

- TurnTaker wraps the VAD and tunes the silence timeout while you
  speak: a finished sentence ends the turn fast, a long ramble gets
  more room for pauses, and a very long utterance is cut off.
- Backchanneler picks the "mm-hmm" the agent says while you pause
  mid-sentence, so you know it is still listening.
- LatencyBudget records how long each stage of a turn took and shows
  it against an 800 ms budget, so a slow turn is visible, not a vibe.
"""

from voice.audio import DEFAULT_FRAME_MS, DEFAULT_SAMPLE_RATE, frame_duration_ms
from voice.vad import VoiceActivityDetector, frame_rms

# Endpointing: how long the silence after speech must be to end a turn.
DEFAULT_BASE_TIMEOUT_MS = 400
DEFAULT_COMPLETE_TIMEOUT_MS = 250  # sentence finished: answer fast
DEFAULT_LONG_TIMEOUT_MS = 600  # long ramble: tolerate pauses
DEFAULT_SHORT_TIMEOUT_MS = 300  # short burst: a quick check-in
LONG_UTTERANCE_MS = 6000
SHORT_UTTERANCE_MS = 1000
DEFAULT_MAX_UTTERANCE_MS = 30000  # nobody gets the floor forever
COMPLETE_ENDINGS = (".", "?", "!")

# Latency: a turn should feel instant, so the whole loop gets 800 ms.
DEFAULT_TOTAL_BUDGET_MS = 800
DEFAULT_STAGE_BUDGETS_MS = {
    "stt": 200,
    "llm": 300,
    "tts": 200,
    "playback": 100,
}

DEFAULT_BACKCHANNELS = ("mm-hmm", "yeah", "right", "got it")


class LatencyBudget:
    """Stage timings for one turn, checked against a budget.

    Record each stage as it finishes; render() prints the breakdown
    as text, with a bar per stage scaled to that stage's budget.
    """

    def __init__(self, total_budget_ms=DEFAULT_TOTAL_BUDGET_MS,
                 stage_budgets_ms=None):
        self.total_budget_ms = total_budget_ms
        self._budgets = dict(stage_budgets_ms or DEFAULT_STAGE_BUDGETS_MS)
        self._times = {}

    def record(self, stage, ms):
        """Store how long a stage took, in milliseconds."""
        self._times[stage] = float(ms)

    def stage_ms(self, stage):
        """Milliseconds recorded for a stage, or 0 when it never ran."""
        return self._times.get(stage, 0.0)

    @property
    def total_ms(self):
        return sum(self._times.values())

    @property
    def over_budget(self):
        return self.total_ms > self.total_budget_ms

    def render(self, width=24):
        """One block of text: total against budget, then a bar per stage."""
        lines = [
            f"latency {self.total_ms:.0f}ms / {self.total_budget_ms}ms budget"
        ]
        for stage, ms in self._times.items():
            budget = self._budgets.get(stage, self.total_budget_ms)
            filled = int(round(width * min(ms, budget) / budget)) if budget else 0
            bar = "█" * filled + "░" * max(0, width - filled)
            flag = " over" if ms > budget else ""
            lines.append(f"  {stage:<8} {ms:6.0f}ms {bar}{flag}")
        if self.over_budget:
            lines.append("  over budget — the turn felt slow")
        return "\n".join(lines)


class Backchanneler:
    """The agent's "mm-hmm": a short word at a pause mid-sentence.

    Fires only when the user has been talking a while and then pauses
    briefly — not at the start of an utterance, and not twice in a
    row. Phrases rotate so it does not sound like a stuck record.
    """

    def __init__(self, phrases=DEFAULT_BACKCHANNELS, min_speech_ms=800,
                 pause_ms=300, min_gap_ms=2000):
        self._phrases = list(phrases)
        self._min_speech_ms = min_speech_ms
        self._pause_ms = pause_ms
        self._min_gap_ms = min_gap_ms
        self._next = 0
        self._last_ms = float("-inf")

    def maybe(self, speech_ms, silence_ms, now_ms):
        """Return a backchannel phrase, or None when this is not a moment
        for one: too little speech yet, no real pause, or the last one
        was too recent."""
        if speech_ms < self._min_speech_ms:
            return None
        if silence_ms < self._pause_ms:
            return None
        if now_ms - self._last_ms < self._min_gap_ms:
            return None
        self._last_ms = now_ms
        phrase = self._phrases[self._next % len(self._phrases)]
        self._next += 1
        return phrase

    def reset(self):
        """Forget when the last backchannel fired; a new turn starts clean."""
        self._last_ms = float("-inf")
        self._next = 0


class TurnTaker:
    """Wraps the VAD with endpoint tuning and backchannels.

    process() takes one audio frame and the latest partial transcript
    and returns (vad_event, backchannel): the VAD's start/end event,
    plus a backchannel phrase when the speaker paused mid-sentence.
    The silence timeout is retuned on every frame, so a sentence that
    ends with a period wraps up fast while a long ramble keeps room
    for thinking pauses.
    """

    def __init__(self, sample_rate=DEFAULT_SAMPLE_RATE,
                 frame_ms=DEFAULT_FRAME_MS, vad=None,
                 backchanneler=None, max_utterance_ms=DEFAULT_MAX_UTTERANCE_MS,
                 **vad_kwargs):
        self._vad = vad or VoiceActivityDetector(sample_rate, frame_ms,
                                                 **vad_kwargs)
        self._backchanneler = backchanneler or Backchanneler()
        self._max_utterance_ms = max_utterance_ms
        self._clock_ms = 0.0
        self._reset_tracking()

    def _reset_tracking(self):
        self._segment_start_ms = None
        self._speech_ms = 0.0
        self._silence_ms = 0.0
        self._utterance_ms = 0.0
        self._backchanneler.reset()

    @property
    def speaking(self):
        return self._vad.speaking

    @property
    def silence_timeout_ms(self):
        """The timeout currently in effect, after tuning."""
        return self._vad.silence_timeout_ms

    def tune_timeout(self, partial_text, utterance_ms):
        """Pick the silence timeout for where the utterance stands.

        A finished sentence ends fast; a long utterance gets a longer
        timeout because its pauses are thinking, not finishing; a
        short burst gets a slightly shorter one.
        """
        text = (partial_text or "").strip()
        if text.endswith(COMPLETE_ENDINGS):
            return DEFAULT_COMPLETE_TIMEOUT_MS
        if utterance_ms >= LONG_UTTERANCE_MS:
            return DEFAULT_LONG_TIMEOUT_MS
        if utterance_ms < SHORT_UTTERANCE_MS:
            return DEFAULT_SHORT_TIMEOUT_MS
        return DEFAULT_BASE_TIMEOUT_MS

    def process(self, frame, partial_text=""):
        """Feed one frame; returns (vad_event, backchannel)."""
        frame = list(frame)
        self._clock_ms += frame_duration_ms(len(frame),
                                            self._vad.sample_rate)
        if self._vad.speaking:
            self._utterance_ms = self._clock_ms - self._segment_start_ms
            self._vad.set_silence_timeout_ms(
                self.tune_timeout(partial_text, self._utterance_ms))
            if frame_rms(frame) >= self._vad.threshold:
                self._speech_ms += self._vad.frame_ms
                self._silence_ms = 0.0
            else:
                self._silence_ms += self._vad.frame_ms
        event = self._vad.process(frame)
        backchannel = None
        if event is not None and event.kind == "start":
            self._segment_start_ms = event.start_ms
            self._utterance_ms = 0.0
            self._speech_ms = 0.0
            self._silence_ms = 0.0
        elif self._vad.speaking and event is None:
            # Mid-utterance pause: a backchannel says "still listening".
            backchannel = self._backchanneler.maybe(
                self._speech_ms, self._silence_ms, self._clock_ms)
            if backchannel:
                self._silence_ms = 0.0
        if event is not None and event.kind == "end":
            self._reset_tracking()
        elif self._vad.speaking and \
                self._utterance_ms >= self._max_utterance_ms:
            # Too long on the floor: close the segment now.
            event = self._vad.flush()
            self._reset_tracking()
        return event, backchannel

    def flush(self):
        """Close an open segment at the end of the stream, if there is one."""
        event = self._vad.flush()
        self._reset_tracking()
        return event
