import threading

from voice.audio import samples_for_ms
from voice.playback import PlaybackQueue, enqueue_speech
from voice.tts import AudioChunk, FakeSynthesizer

RATE = 16000


def chunk(ms=10, is_last=False):
    return AudioChunk(samples=[0] * samples_for_ms(ms, RATE), is_last=is_last)


def test_queue_starts_empty():
    queue = PlaybackQueue()
    assert queue.is_empty
    assert queue.chunks_queued == 0
    assert queue.queued_ms() == 0
    assert queue.played_ms == 0
    assert queue.take() is None


def test_enqueue_take_keeps_fifo_order():
    queue = PlaybackQueue()
    first, second = chunk(10), chunk(20)
    queue.enqueue(first)
    queue.enqueue(second)
    assert queue.take() is first
    assert queue.take() is second
    assert queue.take() is None


def test_queued_ms_sums_pending_chunks():
    queue = PlaybackQueue()
    queue.enqueue(chunk(10))
    queue.enqueue(chunk(20))
    assert queue.queued_ms() == 30


def test_played_ms_grows_as_chunks_are_taken():
    queue = PlaybackQueue()
    queue.enqueue(chunk(10))
    queue.enqueue(chunk(20))
    queue.take()
    assert queue.played_ms == 10
    assert queue.queued_ms() == 20
    queue.take()
    assert queue.played_ms == 30


def test_drain_returns_everything_in_order():
    queue = PlaybackQueue()
    chunks = [chunk(10), chunk(20), chunk(30)]
    for c in chunks:
        queue.enqueue(c)
    assert queue.drain() == chunks
    assert queue.is_empty


def test_clear_drops_pending_and_reports_the_count():
    queue = PlaybackQueue()
    queue.enqueue(chunk(10))
    queue.enqueue(chunk(20))
    queue.take()
    assert queue.clear() == 1
    assert queue.is_empty
    assert queue.played_ms == 10  # what already played is untouched


def test_empty_non_final_chunk_is_skipped():
    queue = PlaybackQueue()
    assert queue.enqueue(AudioChunk(samples=[])) is False
    assert queue.is_empty


def test_empty_final_chunk_is_kept_as_end_marker():
    queue = PlaybackQueue()
    assert queue.enqueue(AudioChunk(samples=[], is_last=True)) is True
    assert queue.chunks_queued == 1
    assert queue.take().is_last


def test_play_feeds_chunks_to_the_sink_in_order():
    queue = PlaybackQueue()
    queue.enqueue(chunk(10))
    queue.enqueue(chunk(20))
    played = []
    assert queue.play(played.append) == 2
    assert [len(c.samples) for c in played] == [
        samples_for_ms(10, RATE),
        samples_for_ms(20, RATE),
    ]
    assert queue.is_empty
    assert queue.played_ms == 30


def test_play_on_an_empty_queue_plays_nothing():
    assert PlaybackQueue().play(lambda c: None) == 0


def test_enqueue_speech_queues_one_chunk_per_word():
    queue = PlaybackQueue()
    synth = FakeSynthesizer()
    assert enqueue_speech("hello world", synth, queue) == 2
    assert queue.chunks_queued == 2
    joined = []
    for c in queue.drain():
        joined.extend(c.samples)
    assert joined == synth.synthesize("hello world").samples


def test_enqueue_speech_of_empty_text_queues_the_end_marker():
    queue = PlaybackQueue()
    assert enqueue_speech("", FakeSynthesizer(), queue) == 1
    assert queue.take().is_last


def test_concurrent_enqueue_and_take_lose_nothing():
    queue = PlaybackQueue()

    def produce():
        for _ in range(50):
            queue.enqueue(chunk(10))

    threads = [threading.Thread(target=produce) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert queue.chunks_queued == 100
    assert len(queue.drain()) == 100
    assert queue.played_ms == 1000
