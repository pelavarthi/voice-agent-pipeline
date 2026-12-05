"""The end-to-end text loop: type a line, get a spoken reply.

VoiceAgent wires the pieces from Days 4 and 5 together: a Conversation
turns the typed line into a reply, the Synthesizer turns the reply into
audio, and the PlaybackQueue hands the audio to the player, one chunk
at a time. No microphone is involved — the typed line stands in for
what the transcriber would have heard — so the full loop runs anywhere,
and the WebSocket server on Day 7 swaps the typed line for real audio.
"""

import time
from dataclasses import dataclass

from voice.audio import DEFAULT_SAMPLE_RATE
from voice.barge_in import BargeInController
from voice.llm import Conversation
from voice.playback import PlaybackQueue, enqueue_speech
from voice.tts import create_synthesizer
from voice.turn_taking import LatencyBudget

QUIT_WORDS = ("quit", "exit")


@dataclass
class SpokenTurn:
    """One completed loop: what was typed, what was said, what played.

    When the user talks over the reply, interrupted is True and only
    the spoken part reached them; discarded_text is the tail of the
    reply that was thrown away. Otherwise spoken_text is the whole
    reply and discarded_text is empty.
    """

    user_text: str
    reply_text: str
    chunks_played: int
    audio_ms: float
    interrupted: bool = False
    spoken_text: str = ""
    discarded_text: str = ""
    # The tool the turn used, if any — "time" or "weather", else "".
    tool_used: str = ""


def _default_sink(chunks):
    """Sink that collects played chunks instead of sending them anywhere."""

    def sink(chunk):
        chunks.append(chunk)

    return sink


class VoiceAgent:
    """A voice agent you can talk to by typing.

    The agent owns the conversation, the synthesizer, and the playback
    queue. respond() runs one full loop — think, speak, play — and
    returns what happened. The sink is where played audio goes: a real
    speaker writer on a machine with one, or a collector in tests.
    """

    def __init__(self, conversation=None, synthesizer=None, queue=None,
                 sample_rate=DEFAULT_SAMPLE_RATE, sink=None, memory=None):
        self.conversation = conversation or Conversation(memory=memory)
        self.synthesizer = synthesizer or create_synthesizer()
        self.queue = queue or PlaybackQueue()
        self.sample_rate = sample_rate
        self._played = []
        self.sink = sink or _default_sink(self._played)
        # Timings for the last turn, against the 800 ms budget.
        self.last_latency = LatencyBudget()

    @property
    def memory(self):
        """Facts the agent has learned about the user in this call."""
        return self.conversation.memory

    @property
    def tools(self):
        """The tools the agent can look things up with."""
        return self.conversation.tools

    @property
    def played_chunks(self):
        """Audio chunks played so far, in order."""
        return list(self._played)

    @property
    def turn_count(self):
        return self.conversation.turn_count

    def respond(self, text, mic_frames=None):
        """One loop: reply to the line, speak it, play it.

        Empty lines are skipped, the same as in the conversation:
        nothing to answer, nothing to say. With mic_frames, the reply
        plays interruptibly: frames the user spoke while the agent was
        talking cut the reply short, and the history keeps only the
        words that were actually heard. Each stage is timed into
        last_latency, so a slow turn is visible against the budget.
        """
        started = time.monotonic()
        reply = self.conversation.turn(text)
        tool_used = ""
        if self.conversation.last_tool_call is not None:
            tool_used = self.conversation.last_tool_call.name
        budget = LatencyBudget()
        budget.record("llm", (time.monotonic() - started) * 1000)
        if not reply:
            self.last_latency = budget
            return SpokenTurn(user_text="", reply_text="", chunks_played=0,
                              audio_ms=0.0)
        if mic_frames is None:
            started = time.monotonic()
            enqueue_speech(reply, self.synthesizer, self.queue,
                           self.sample_rate)
            budget.record("tts", (time.monotonic() - started) * 1000)
            played_before = self.queue.played_ms
            started = time.monotonic()
            chunks = self.queue.play(self.sink)
            budget.record("playback", (time.monotonic() - started) * 1000)
            self.last_latency = budget
            return SpokenTurn(
                user_text=text.strip(),
                reply_text=reply,
                chunks_played=chunks,
                audio_ms=self.queue.played_ms - played_before,
                spoken_text=reply,
                tool_used=tool_used,
            )
        controller = BargeInController(queue=self.queue,
                                       sample_rate=self.sample_rate)
        started = time.monotonic()
        result = controller.speak(reply, self.synthesizer, mic_frames,
                                  self.sink)
        # speak() synthesizes and plays in one step; the whole span is
        # the playback stage here.
        budget.record("playback", (time.monotonic() - started) * 1000)
        self.last_latency = budget
        if result.interrupted:
            self.conversation.amend_last_reply(result.spoken_text)
        return SpokenTurn(
            user_text=text.strip(),
            reply_text=reply,
            chunks_played=result.chunks_played,
            audio_ms=result.spoken_ms,
            interrupted=result.interrupted,
            spoken_text=result.spoken_text,
            discarded_text=result.discarded_text,
            tool_used=tool_used,
        )

    def run_script(self, lines):
        """Drive the loop from a list of lines; stops at quit or exit."""
        turns = []
        for line in lines:
            if line.strip().lower() in QUIT_WORDS:
                break
            turns.append(self.respond(line))
        return turns

    def run_text_loop(self, input_fn=input, output_fn=print):
        """The interactive loop: type a line, hear the reply.

        Prints the reply and how much audio it played, so the loop is
        visible even with the fake synthesizer, which makes no sound.
        Ctrl-C, Ctrl-D, or typing quit ends it cleanly.
        """
        output_fn("Voice agent ready. Type a line, or 'quit' to stop.")
        while True:
            try:
                line = input_fn("you: ")
            except (EOFError, KeyboardInterrupt):
                output_fn("\nGoodbye!")
                self._print_call_notes(output_fn)
                return
            if line.strip().lower() in QUIT_WORDS:
                output_fn("Goodbye!")
                self._print_call_notes(output_fn)
                return
            turn = self.respond(line)
            if not turn.reply_text:
                continue
            output_fn(f"agent: {turn.spoken_text}")
            if turn.tool_used:
                output_fn(f"[looked up {turn.tool_used}]")
            output_fn(
                f"[played {turn.chunks_played} audio chunks, "
                f"{turn.audio_ms:.0f} ms]"
            )
            output_fn(self.last_latency.render())
            if turn.interrupted:
                output_fn(f"[cut off — discarded: {turn.discarded_text}]")

    def _print_call_notes(self, output_fn):
        """Show what the agent learned this call, when there is any."""
        summary = self.memory.summary()
        if summary:
            output_fn(summary)


def create_agent(**kwargs):
    """Build a voice agent with the fake model and fake synthesizer."""
    return VoiceAgent(**kwargs)


def create_agent_from_env(**kwargs):
    """Build a voice agent with a real voice when a key is set.

    With OPENAI_API_KEY in the environment the agent speaks through
    OpenAI TTS; without it, it falls back to the fake synthesizer, so
    the loop still runs. Hearing is the server session's job: it picks
    its transcriber the same way, through create_transcriber("whisper").
    """
    from voice.real import available_synthesizers

    if "openai" in available_synthesizers():
        kwargs.setdefault("synthesizer", create_synthesizer("openai"))
    return VoiceAgent(**kwargs)


def main():
    """Run the text loop from the command line: python -m voice."""
    create_agent_from_env().run_text_loop()
