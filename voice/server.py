"""WebSocket audio server: browser streams mic audio in, reply audio back.

One connection is one call. The browser sends binary PCM16 mono audio
(16 kHz by default) and gets back JSON events — partial transcripts
while the user is speaking, the final transcript, the agent's reply —
plus the reply audio itself as binary PCM16 chunks, ready to play.

The session logic lives in VoiceSession, which knows nothing about
sockets, so it is testable without a network. VoiceServer is the thin
websockets wrapper around it, and demo/client.html is a browser page
that talks to it with a microphone.

Wire protocol, client -> server:
  binary: PCM16 mono audio bytes at the session sample rate
  {"type": "config", "sample_rate": 16000}  change sample rate
  {"type": "text", "text": "hello"}         typed line, answered as a turn
  {"type": "end"}                           close the stream, flush speech

Wire protocol, server -> client:
  {"type": "listening", "sample_rate": 16000}
  {"type": "speech_start"} / {"type": "speech_end"}
  {"type": "partial", "text": "..."}   streaming transcript, still growing
  {"type": "backchannel", "text": "mm-hmm"}  agent listening cue mid-utterance
  {"type": "transcript", "text": "..."} final transcript for the turn
  {"type": "reply", "text": "..."}      what the agent will say
  binary: PCM16 reply audio chunks, in order
  {"type": "barge_in", "reply_text": "..."}  user spoke over a reply
    still playing; stop playing it, the rest is discarded
  {"type": "turn_done", "turns": 1, "latency_ms": 12.3,
   "budget_ms": 800, "over_budget": false}
  {"type": "error", "message": "..."}
"""

import argparse
import asyncio
import json
import time

from voice.agent import VoiceAgent
from voice.audio import (
    DEFAULT_FRAME_MS,
    DEFAULT_SAMPLE_RATE,
    bytes_to_samples,
    samples_for_ms,
    samples_to_bytes,
    validate_sample_rate,
)
from voice.stt import create_transcriber
from voice.turn_taking import TurnTaker

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765


class VoiceSession:
    """One call: audio frames in, events and reply audio out.

    Feed it audio with handle_audio() and control messages with
    handle_text(); both return a list of outgoing messages, where a
    dict is a JSON event and bytes are PCM16 reply audio. The session
    owns the turn-taker, the streaming transcriber, and the agent, and
    runs one full turn each time a speech segment ends.
    """

    def __init__(self, agent=None, transcriber=None,
                 sample_rate=DEFAULT_SAMPLE_RATE, frame_ms=DEFAULT_FRAME_MS):
        validate_sample_rate(sample_rate)
        self.agent = agent or VoiceAgent(sample_rate=sample_rate)
        self.transcriber = transcriber or create_transcriber()
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self._frame_samples = samples_for_ms(frame_ms, sample_rate)
        # Turn-taking, not raw VAD: the timeout adapts while the user
        # speaks, and pauses mid-sentence get a backchannel.
        self._taker = TurnTaker(sample_rate, frame_ms)
        self._stream = None
        self._pending = []
        self._last_partial = ""
        self.audio_ms_received = 0.0
        self.last_latency_ms = None
        # The reply currently playing on the client, if any: its text,
        # its audio length, and when it was sent. Speech that starts
        # before it has finished playing is a barge-in, not a new turn
        # on top of the old one.
        self._reply_in_flight = None

    @property
    def turns(self):
        return self.agent.turn_count

    def _reset_stream(self):
        self._stream = None
        self._last_partial = ""

    def _answer(self, transcript):
        """Run one turn and build its outgoing messages."""
        started = time.monotonic()
        played_before = len(self.agent.played_chunks)
        turn = self.agent.respond(transcript)
        messages = [{"type": "transcript", "text": turn.user_text}]
        if not turn.reply_text:
            return messages
        messages.append({"type": "reply", "text": turn.reply_text})
        reply_chunks = self.agent.played_chunks[played_before:]
        reply_ms = sum(chunk.duration_ms for chunk in reply_chunks)
        if reply_chunks:
            # The client plays this audio in real time, so the reply
            # counts as in flight until its length has elapsed.
            self._reply_in_flight = {
                "text": turn.reply_text,
                "audio_ms": reply_ms,
                "sent_at": time.monotonic(),
            }
        for chunk in reply_chunks:
            messages.append(samples_to_bytes(chunk.samples))
        self.last_latency_ms = (time.monotonic() - started) * 1000
        messages.append({
            "type": "turn_done",
            "turns": self.turns,
            "latency_ms": round(self.last_latency_ms, 1),
            "budget_ms": self.agent.last_latency.total_budget_ms,
            "over_budget": self.agent.last_latency.over_budget,
        })
        return messages

    def _finish_stream(self):
        """Close the open stream; answer its final transcript, if any."""
        if self._stream is None:
            return []
        finals = self._stream.finish()
        self._reset_stream()
        if not finals or not finals[-1].text.strip():
            return []
        return self._answer(finals[-1].text)

    def _handle_frame(self, frame):
        """Feed one VAD-sized frame; returns outgoing messages."""
        messages = []
        if self._reply_in_flight is not None:
            elapsed_ms = (time.monotonic()
                          - self._reply_in_flight["sent_at"]) * 1000
            if elapsed_ms > self._reply_in_flight["audio_ms"]:
                self._reply_in_flight = None
        event, backchannel = self._taker.process(frame, self._last_partial)
        if backchannel:
            messages.append({"type": "backchannel", "text": backchannel})
        if event is not None and event.kind == "start":
            if self._reply_in_flight is not None:
                # The user cut in while the last reply was still
                # playing: tell the client to drop the rest of it.
                messages.append({
                    "type": "barge_in",
                    "reply_text": self._reply_in_flight["text"],
                })
                self._reply_in_flight = None
            self._stream = self.transcriber.stream(self.sample_rate)
            messages.append({"type": "speech_start"})
        if self._stream is not None:
            for result in self._stream.push(frame):
                if result.text and result.text != self._last_partial:
                    self._last_partial = result.text
                    messages.append({"type": "partial",
                                     "text": result.text})
        if event is not None and event.kind == "end":
            messages.append({"type": "speech_end"})
            messages.extend(self._finish_stream())
        return messages

    def handle_audio(self, data):
        """Feed raw PCM16 bytes; returns outgoing messages."""
        samples = bytes_to_samples(data)
        self.audio_ms_received += len(samples) * 1000 / self.sample_rate
        self._pending.extend(samples)
        messages = []
        while len(self._pending) >= self._frame_samples:
            frame = self._pending[:self._frame_samples]
            del self._pending[:self._frame_samples]
            messages.extend(self._handle_frame(frame))
        return messages

    def handle_text(self, message):
        """Handle one JSON control message; returns outgoing messages."""
        try:
            data = json.loads(message)
        except (ValueError, TypeError):
            return [{"type": "error", "message": "not valid json"}]
        if not isinstance(data, dict) or "type" not in data:
            return [{"type": "error",
                     "message": "message needs a type field"}]
        kind = data["type"]
        if kind == "config":
            return self._configure(data)
        if kind == "text":
            text = data.get("text", "")
            if not str(text).strip():
                return []
            return self._answer(str(text))
        if kind == "end":
            return self.finish()
        return [{"type": "error", "message": f"unknown message type: {kind}"}]

    def _configure(self, data):
        """Apply a config message: only the sample rate is settable."""
        rate = data.get("sample_rate", self.sample_rate)
        try:
            validate_sample_rate(rate)
        except ValueError:
            return [{"type": "error",
                     "message": f"unsupported sample rate: {rate}"}]
        if rate != self.sample_rate:
            self.sample_rate = rate
            self._frame_samples = samples_for_ms(self.frame_ms, rate)
            self._taker = TurnTaker(rate, self.frame_ms)
            self._reset_stream()
            self._pending = []
        return [{"type": "listening", "sample_rate": self.sample_rate}]

    def finish(self):
        """Flush any open speech segment at the end of the stream."""
        self._taker.flush()
        return self._finish_stream()


def create_session(**kwargs):
    """Build a session with the fake model and fake synthesizer."""
    return VoiceSession(**kwargs)


def create_handler(session_factory=create_session):
    """Build a websockets handler: one session per connection."""

    async def handler(websocket):
        session = session_factory()
        await websocket.send(json.dumps(
            {"type": "listening", "sample_rate": session.sample_rate}))
        try:
            async for message in websocket:
                if isinstance(message, bytes):
                    outgoing = session.handle_audio(message)
                else:
                    outgoing = session.handle_text(message)
                for item in outgoing:
                    if isinstance(item, bytes):
                        await websocket.send(item)
                    else:
                        await websocket.send(json.dumps(item))
        finally:
            for item in session.finish():
                try:
                    if isinstance(item, bytes):
                        await websocket.send(item)
                    else:
                        await websocket.send(json.dumps(item))
                except Exception:
                    break

    return handler


async def serve_forever(host=DEFAULT_HOST, port=DEFAULT_PORT, **kwargs):
    """Serve voice sessions until cancelled."""
    try:
        from websockets.asyncio.server import serve
    except ImportError:
        raise RuntimeError(
            "the websockets package is required to run the server: "
            "pip install 'voice-agent-pipeline[server]'"
        ) from None
    async with serve(create_handler(**kwargs), host, port):
        print(f"voice agent listening on ws://{host}:{port}")
        await asyncio.Future()


def main(argv=None):
    """Run the server: python -m voice.server [--host H] [--port P]."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args(argv)
    asyncio.run(serve_forever(args.host, args.port))


if __name__ == "__main__":
    main()
