# voice-agent-pipeline

Real-time voice agent pipeline in Python: microphone capture, streaming
speech-to-text, an LLM turn loop, text-to-speech, barge-in, and latency
measurement.

```
microphone ──► VAD ──► STT ──► turn loop ──► TTS ──► speaker
                  │          │    ▲  ▲          ▲
                  │       memory  tools     barge-in
```

The turn loop is the middle: it learns facts into memory, asks the
tools before it asks the model, and keeps the history. The VAD decides
when you have finished speaking, barge-in decides when you have
started again, and the WebSocket server (Day 7) puts the whole loop
behind a browser page.

## Quickstart

```sh
pip install pytest
python -m voice             # text loop: type a line, hear a (fake) reply
python demo/demo.py         # scripted call that checks the guarantees
python -m voice.benchmarks  # stage latencies against the 800 ms budget
python -m voice.server      # WebSocket server, then open demo/client.html
python -m pytest            # the full test suite
```

No microphone or API key is needed: the fake STT/TTS adapters stand
in for the real ones. With `OPENAI_API_KEY` set, the agent hears
through Whisper and speaks through OpenAI TTS instead (Day 10).

## Day 1: scaffold + audio primitives

- `voice/ring_buffer.py` — thread-safe ring buffer the mic writes to and the
  pipeline reads from; drops the oldest samples instead of falling behind.
- `voice/wav_io.py` — read/write 16-bit mono WAV files.
- `voice/audio.py` — sample-rate helpers, PCM16 conversion, a linear
  resampler, and a tone generator for tests.
- `voice/fake_mic.py` — a fake mic source that plays back recorded or
  generated samples in fixed frames, so every later chunk is testable
  without hardware.

Audio is mono 16-bit PCM throughout, 16 kHz by default. `sounddevice` is
optional: it is only needed on a machine with a real microphone, and
`list_input_devices()` returns `[]` when it is not installed.

## Day 2: voice activity detection

- `voice/vad.py` — energy-based VAD: a frame counts as speech when its RMS
  energy clears a threshold; five loud frames in a row start a segment, and
  400 ms of quiet ends it. Short blips are ignored, short pauses inside a
  sentence do not split it, and 100 ms of pre-roll audio is kept so the
  first syllable is not clipped. `calibrate()` measures room noise and
  raises the threshold above it.

## Day 3: STT adapter interface + fake transcriber

- `voice/stt.py` — a `Transcriber` interface with two modes: one-shot
  `transcribe()` for a whole utterance, and `stream()` for chunked audio
  that yields partial results while the speaker is still talking and a
  final result when the utterance ends. `FakeTranscriber` reads its
  answers from a script, revealing one word per 200 ms of audio, so the
  pipeline is testable with no API key. `transcribe_segment()` runs a
  VAD segment through a transcriber, `transcribe_frames()` drives a
  stream over frames, and `create_transcriber()` builds one by name
  (real adapters arrived on Day 10).

## Day 4: LLM turn loop

- `voice/llm.py` — a `LanguageModel` interface with one-shot `reply()` and
  word-by-word `stream_reply()`, a `FakeLanguageModel` that answers a few
  stock questions and echoes anything else, and a `Conversation` that
  keeps the message history, runs one turn at a time, and trims old
  turns past `max_turns` while always keeping the system prompt first.
  `run_conversation()` drives a list of transcripts through a fresh
  conversation. Real models plug in behind the same interface on Day 10.

## Day 5: TTS adapter interface + fake synthesizer

- `voice/tts.py` — a `Synthesizer` interface with one-shot `synthesize()`
  and chunk-by-chunk `stream_synthesize()`, so playback can start before
  the sentence is done. `FakeSynthesizer` turns each word into a short
  tone at a pitch set by the word itself (150 ms per word, 20 ms gap),
  so the pipeline is testable with no API key and no speakers. Real
  adapters arrived on Day 10.
- `voice/playback.py` — a thread-safe `PlaybackQueue`: synthesized chunks
  go in as they are made and come out in order for the player. It tracks
  how much audio is waiting (`queued_ms`) and how much has played
  (`played_ms`), `clear()` drops everything pending for barge-in, and
  `enqueue_speech()` synthesizes a reply straight into the queue.

## Day 6: end-to-end text loop

- `voice/agent.py` — `VoiceAgent` wires the pieces together: type a line,
  the conversation turns it into a reply, the synthesizer turns the reply
  into audio, and the playback queue plays it through a sink. `respond()`
  runs one full loop and reports what was said and how much audio played;
  `run_script()` drives the loop from a list of lines, and
  `run_text_loop()` is the interactive prompt (`python -m voice`).
  The typed line stands in for what the transcriber would have heard, so
  the whole loop runs with no microphone — Day 7 swaps in real audio.

## Day 7: WebSocket audio server

- `voice/server.py` — a WebSocket server a browser can talk to: it sends
  binary PCM16 mic audio in and gets JSON events back (partial and final
  transcripts, the reply, turn timing) plus the reply audio as binary
  PCM16 chunks, ready to play. `VoiceSession` holds the per-call logic
  — VAD, streaming STT, the agent turn — with no socket in sight, so it
  is testable without a network; `VoiceServer` is the thin websockets
  wrapper, one session per connection. Text messages (`{"type": "text",
  "text": "..."}`) run a turn without audio, and `config` changes the
  sample rate. `websockets` is an optional dependency (`pip install
  'voice-agent-pipeline[server]'`); without it the server refuses to
  start with a clear message instead of crashing on import.
- `demo/client.html` — a browser page that streams your mic to the
  server and plays the reply audio back. Run `python -m voice.server`,
  then open the page and press Connect.

## Day 8: barge-in

- `voice/barge_in.py` — a `BargeInController` that plays a reply one
  chunk at a time while the VAD listens to the mic: the moment the user
  starts talking, playback stops and the rest of the reply is dropped
  from the queue. `respond()` takes an optional `mic_frames` argument
  to play a reply interruptibly, and the returned turn reports what
  was actually spoken and what was discarded. The conversation history
  is amended to the spoken part, so it never claims the agent said
  words the user did not hear. A single loud blip does not interrupt:
  the VAD needs several loud frames in a row first.
- `voice/server.py` — the session now tracks the reply playing on the
  client and sends a `barge_in` event when the user starts talking
  before it has finished, so the browser can stop the queued audio
  instead of playing the tail of a sentence over the user's new words.
  Once the reply's audio length has elapsed, later speech is a normal
  turn, not a barge-in.

## Day 9: turn-taking polish

- `voice/turn_taking.py` — three small pieces that make the agent feel
  natural. `TurnTaker` wraps the VAD and retunes the silence timeout
  while you talk: a sentence that ends with a period wraps up in
  250 ms, a long ramble gets 600 ms for thinking pauses, a short
  burst gets 300 ms, and nobody holds the floor past 30 seconds.
  `Backchanneler` says "mm-hmm" when you pause mid-sentence — only
  after 800 ms of speech, only after a 300 ms pause, and never twice
  within two seconds, so it does not sound like a stuck record.
  `LatencyBudget` records how long each stage of a turn took against
  an 800 ms budget (STT 200, LLM 300, TTS 200, playback 100) and
  renders the breakdown as text bars, so a slow turn is visible,
  not a vibe. `process()` feeds one frame at a time and returns the
  VAD event plus a backchannel phrase, if this is a moment for one.

## Day 10: real STT/TTS adapters

- `voice/real.py` — `WhisperTranscriber` sends an utterance to OpenAI's
  Whisper API as a WAV file and gets real text back; its streaming
  session buffers audio and transcribes once, on finish, because
  Whisper's API has no streaming mode, so it yields no partials.
  `OpenAITTSSynthesizer` speaks through OpenAI's TTS endpoint, asking
  for raw PCM at 24 kHz and resampling to the rate the caller asked
  for, yielding chunks as they arrive. Both use the stdlib `urllib`
  only, no new dependency, and both read their key from `OPENAI_API_KEY`
  (or an explicit `api_key=` argument). With no key they refuse to
  build with a clear `ApiKeyMissing` error, and `available_transcribers()`
  / `available_synthesizers()` report which kinds are usable right now.
  `create_agent_from_env()` builds the agent with the real voice when a
  key is set and the fake one otherwise, so `python -m voice` just works
  either way. A failed request surfaces as `ProviderError` with the
  HTTP status.

## Day 11: memory

- `voice/memory.py` — a `Memory` that remembers facts about the user:
  `learn()` pulls them out of plain sentences ("my name is Pranav",
  "I live in Charlottesville", "my favorite color is blue", "remember
  that my birthday is June 5"), `remember()` stores one by hand, and
  `forget()` drops one. Likes collect ("pizza, pasta") instead of
  overwriting. `recall()` finds the facts relevant to a line of text —
  the name is always relevant — and `context_block()` renders them as a
  short block the model sees on the system prompt. `save()` / `load()`
  persist facts and call notes to a JSON file, so they survive between
  calls. The notes are a short running record of what was learned.
- `voice/llm.py` — the `Conversation` now owns a memory: each turn
  learns facts from the transcript first, then hands the facts to the
  model as part of the system prompt, while the stored history stays
  clean. Resetting the conversation keeps the memory.
- `voice/agent.py` — `VoiceAgent` exposes the memory and prints the
  call notes when the text loop ends, so the call leaves a short
  written record of what the agent learned.

## Day 12: tools for the voice agent

- `voice/tools.py` — a `ToolRegistry` the agent can look things up
  with: a time tool (the current time, optionally in a named timezone
  like London) and a weather tool (the forecast in a city, from a
  `WeatherProvider`). The fake provider answers from a small table of
  cities, so the loop is testable with no API key; a real provider
  plugs in behind the same interface later. Matching is plain phrases
  ("what time is it", "weather in Charlottesville"), and a failed
  lookup is a speakable sentence, never a crash.
- `voice/llm.py` — the `Conversation` asks the registry first each
  turn: when a tool matches, its result goes into the history as a
  tool message and the model speaks it, so the answer comes from the
  lookup instead of the model's memory. A weather question with no
  city uses the user's home from memory when one is known. The tools
  are listed on the system prompt, so a real model knows what it may
  call. The fake model's old "I can't check the weather yet" answers
  are gone — the tools answer those questions now.
- `voice/agent.py` — a turn reports which tool it used (`tool_used`),
  and the text loop prints `[looked up weather]` when one ran, so the
  lookup is visible next to the spoken answer.

## Day 13: benchmarks

- `voice/benchmarks.py` — measures each stage against the clock:
  one-shot STT, streaming STT time to the first partial, LLM reply
  and time to the first word, TTS synthesis and time to the first
  chunk, and the full end-to-end turn with the per-stage split from
  the agent's latency budget. Each stage reports mean, median, p90,
  and max over repeated runs, and the turn is checked against the
  800 ms budget. `tune_chunk_sizes()` sweeps frame sizes (10–160 ms)
  through the streaming transcriber and recommends the smallest size
  whose per-push cost stays under 10% of the audio it carries.
  Run it with `python -m voice.benchmarks`. The fake adapters make
  these numbers a floor — real providers add network time on top —
  but the same functions take real adapters.

## Day 14: docs, demo, final polish

- `demo/demo.py` — a scripted call that checks the guarantees instead
  of just showing them: it introduces itself, asks the weather in
  Charlottesville and the time in London, talks over a joke to test
  barge-in, and feeds a tone through the VAD. Then it checks seven
  things — every turn answered out loud, memory kept the name, the
  weather and time tools ran for their questions, every turn stayed
  inside the 800 ms budget, the interruption cut the reply short,
  and the VAD found exactly one speech segment — and exits 1 if any
  of them fails, so the demo doubles as a smoke test. Run it with
  `python demo/demo.py`.
- `voice/__init__.py` — the turn-taking pieces (`TurnTaker`,
  `Backchanneler`, `LatencyBudget`) are exported from the package
  now, like every other module.
- This README: a quickstart and a pipeline diagram up top, and the
  Day 9 turn-taking section, which was missing.

## Run the tests

```sh
pip install pytest
python -m pytest
```

The demo is a second check on top of the tests:

```sh
python demo/demo.py
```
