"""Barge-in: user speech interrupts TTS playback.

While the agent is speaking, the microphone keeps listening. The
moment the VAD hears the user start talking, playback stops and the
rest of the reply is thrown away — the user never hears the tail of
a sentence they already cut off.

The controller owns the playback queue and a VAD for the mic side.
speak() plays the reply one chunk at a time and, between chunks,
feeds it the mic frames that arrived while that chunk played, so a
user who starts talking is heard within a chunk or two. The fake
synthesizer emits one chunk per word, so the spoken/discarded split
is exact word for word; a streaming synthesizer that emits several
chunks per word would split mid-word instead, so Day 10's real
adapters should chunk per word or phrase for this to stay meaningful.
"""

from dataclasses import dataclass

from voice.audio import (
    DEFAULT_FRAME_MS,
    DEFAULT_SAMPLE_RATE,
)
from voice.playback import PlaybackQueue, enqueue_speech
from voice.vad import VoiceActivityDetector


@dataclass
class Interruption:
    """What happened to a reply: played out, or cut short."""

    interrupted: bool = False
    chunks_played: int = 0
    chunks_discarded: int = 0
    spoken_text: str = ""
    discarded_text: str = ""
    spoken_ms: float = 0.0


class BargeInController:
    """Plays a reply, and stops it the moment the user speaks over it.

    The queue holds the reply audio; the VAD watches the mic. listen()
    feeds one mic frame and returns True when that frame is the one
    that confirmed speech, which clears the queue on the spot. speak()
    drives the whole thing: play a chunk, listen to the frames that
    arrived during it, repeat until the reply is done or cut off.
    """

    def __init__(self, queue=None, vad=None, sample_rate=DEFAULT_SAMPLE_RATE,
                 frame_ms=DEFAULT_FRAME_MS, **vad_kwargs):
        self.queue = queue or PlaybackQueue()
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self._vad_kwargs = vad_kwargs
        self._vad = vad or VoiceActivityDetector(sample_rate, frame_ms,
                                                 **vad_kwargs)
        self._words = []
        self._total_chunks = 0
        self._played_chunks = 0
        self._played_ms = 0.0
        self._discarded_chunks = 0
        self._speaking = False
        self._interrupted = False

    @property
    def speaking(self):
        """True while a reply is still playing."""
        return self._speaking

    def begin_reply(self, text, synthesizer, sample_rate=None):
        """Queue a reply and start listening for an interruption.

        A fresh VAD means a half-heard utterance from the last reply
        cannot cut this one off before the user says a word.
        """
        rate = sample_rate or self.sample_rate
        self._words = text.split()
        self._total_chunks = enqueue_speech(text, synthesizer, self.queue,
                                            rate)
        self._played_chunks = 0
        self._played_ms = 0.0
        self._discarded_chunks = 0
        self._interrupted = False
        self._speaking = True
        self._vad = VoiceActivityDetector(self.sample_rate, self.frame_ms,
                                          **self._vad_kwargs)

    def listen(self, frame):
        """Feed one mic frame; True when it triggers a barge-in.

        Only speech that starts while a reply is playing counts. A
        single loud blip does not: the VAD needs several loud frames
        in a row before it calls it speech.
        """
        if not self._speaking:
            return False
        event = self._vad.process(frame)
        if event is not None and event.kind == "start":
            self.interrupt()
            return True
        return False

    def interrupt(self):
        """Stop the reply now and drop what has not played yet.

        Returns the Interruption, or None when nothing is playing.
        """
        if not self._speaking:
            return None
        self._discarded_chunks = self.queue.clear()
        self._speaking = False
        self._interrupted = True
        return self.result()

    def play_step(self, sink):
        """Play the next chunk; returns it, or None when the reply ends."""
        if not self._speaking:
            return None
        chunk = self.queue.take()
        if chunk is None:
            self._speaking = False
            return None
        sink(chunk)
        self._played_chunks += 1
        self._played_ms += chunk.duration_ms
        if self.queue.is_empty:
            self._speaking = False
        return chunk

    def result(self):
        """The outcome of the current reply, played out or cut short."""
        played = min(self._played_chunks, len(self._words))
        return Interruption(
            interrupted=self._interrupted,
            chunks_played=self._played_chunks,
            chunks_discarded=self._discarded_chunks,
            spoken_text=" ".join(self._words[:played]),
            discarded_text=" ".join(self._words[played:]),
            spoken_ms=self._played_ms,
        )

    def speak(self, text, synthesizer, mic_frames, sink, sample_rate=None):
        """Play a reply, stopping early if the mic hears speech.

        mic_frames is an iterable of mic frames, one per frame of
        audio. After each chunk plays, the frames that arrived during
        that chunk are fed to the VAD; the first confirmed speech
        stops the reply and the rest is discarded. No mic frames, or
        silence throughout, plays the whole reply.
        """
        self.begin_reply(text, synthesizer, sample_rate)
        frames = iter(mic_frames) if mic_frames is not None else iter(())
        frames_left = True
        while self._speaking:
            chunk = self.play_step(sink)
            if chunk is None or not self._speaking:
                break
            per_chunk = max(1, round(chunk.duration_ms / self.frame_ms))
            for _ in range(per_chunk):
                if not frames_left:
                    break
                try:
                    frame = next(frames)
                except StopIteration:
                    frames_left = False
                    break
                if self.listen(frame):
                    break
        return self.result()


def speak_interruptibly(text, synthesizer, mic_frames, sink, queue=None,
                        sample_rate=DEFAULT_SAMPLE_RATE, **kwargs):
    """Play a reply with barge-in, without keeping a controller around."""
    controller = BargeInController(queue=queue, sample_rate=sample_rate,
                                   **kwargs)
    return controller.speak(text, synthesizer, mic_frames, sink)
