"""Audio chunk playback queue: TTS output in, speaker output out.

The queue sits between the synthesizer and whatever plays the sound.
Chunks go in as the reply is synthesized and come out in order, one at a
time, for the player. It tracks how much audio is waiting and how much
has played, and clear() drops everything pending — the hook barge-in
uses on Day 8 to stop a reply mid-sentence.
"""

import threading
from collections import deque

from voice.audio import DEFAULT_SAMPLE_RATE


class PlaybackQueue:
    """FIFO queue of synthesized audio chunks, safe across threads."""

    def __init__(self):
        self._chunks = deque()
        self._lock = threading.Lock()
        self._played_ms = 0.0

    @property
    def is_empty(self):
        with self._lock:
            return not self._chunks

    @property
    def chunks_queued(self):
        with self._lock:
            return len(self._chunks)

    @property
    def played_ms(self):
        with self._lock:
            return self._played_ms

    def queued_ms(self):
        """Total duration of audio still waiting to play."""
        with self._lock:
            return sum(chunk.duration_ms for chunk in self._chunks)

    def enqueue(self, chunk):
        """Add a chunk to the back; empty non-final chunks are skipped."""
        if not chunk.samples and not chunk.is_last:
            return False
        with self._lock:
            self._chunks.append(chunk)
        return True

    def take(self):
        """Take the next chunk, or None when the queue is empty."""
        with self._lock:
            if not self._chunks:
                return None
            chunk = self._chunks.popleft()
            self._played_ms += chunk.duration_ms
        return chunk

    def drain(self):
        """Take everything still queued, in order."""
        taken = []
        while True:
            chunk = self.take()
            if chunk is None:
                return taken
            taken.append(chunk)

    def clear(self):
        """Drop everything pending; returns how many chunks were dropped."""
        with self._lock:
            dropped = len(self._chunks)
            self._chunks.clear()
        return dropped

    def play(self, sink):
        """Play every queued chunk through sink; returns chunks played.

        sink is a callable taking one AudioChunk — a test collector, or
        a real speaker writer on Day 7. Stops when the queue empties.
        """
        count = 0
        while True:
            chunk = self.take()
            if chunk is None:
                return count
            sink(chunk)
            count += 1


def enqueue_speech(text, synthesizer, queue,
                   sample_rate=DEFAULT_SAMPLE_RATE):
    """Synthesize text and enqueue its chunks; returns chunks enqueued."""
    count = 0
    for chunk in synthesizer.stream_synthesize(text, sample_rate):
        if queue.enqueue(chunk):
            count += 1
    return count
