# Public WebSocket real-ASR contract

The public `/stream` route uses the process-owned ASR runtime. It does not
construct a model per connection, invoke the legacy append-shaped ASR adapter,
or emit placeholder transcript text.

## Stable input

A stable session negotiates:

- 16 kHz;
- mono;
- signed 16-bit little-endian PCM;
- `max_gap_sec` from 0.1 to 10 seconds, inclusive;
- no optional live enrichment or diarization.

Unsupported negotiation returns the non-retryable
`streaming_audio_unsupported` error. It is not reported as runtime outage.
Runtime absence or failed startup remains `runtime_not_ready`.

`AUDIO_CHUNK` contains a base64 string in `data` and an increasing integer
`sequence`. Oversized messages are terminal (1009). Decoding failures and stale sequence
numbers produce a recoverable `invalid_audio_chunk` event before model work.
A network message may end halfway through a 16-bit sample; that byte is retained
and joined with the next message. Only an incomplete sample at `END_SESSION` is
invalid: it produces terminal `streaming_pcm_incomplete`, not padded audio or a
successful `SESSION_ENDED`. Strict base64 validation and pre-decode size limits
remain part of the transport recovery work (#626).

## Classification and boundaries

The route injects a `SpeechClassifier` into each connection. Production uses a
bounded dependency-free RMS classifier. `PCMFrameBuffer` first splits arbitrary
network messages into fixed 320-sample (20 ms) PCM frames. The normalized RMS
threshold is 0.01 and activation requires one positive frame. Tests may inject
deterministic **frame** decisions through
`app.state.streaming_speech_classifier_factory`; a decision sequence is no longer
indexed by network messages. Frame size is server-owned, not negotiated by a
client. Direct controller tests may use smaller explicit `frame_samples`.

Between messages, the framer retains fewer than 640 bytes. On clean EOF it emits
any remaining complete samples once as a short, unpadded classifier frame; it
never inserts silence or drops valid samples to fill a frame. The same PCM
therefore reaches the classifier in the same frames regardless of byte splits.
`RevisionStreamingController.framing_metrics` exposes frame size, accepted bytes,
emitted samples/frame count, and residual bytes. These are framing counters, not
claims that the frames were inferred, delivered, or replayed.

Silence is retained only until the configured gap boundary. The retained byte
count is also capped by the incremental core's `max_chunk_bytes`, so continuous
silence cannot grow connection memory without bound. Silence that reaches the
boundary finalizes the active utterance and advances the absolute sample clock.
A shorter gap is bridged into an active utterance when speech resumes; leading
silence advances the clock without becoming speech. This existing end-hysteresis
policy is now applied to deterministic frames rather than network messages.
Framing invariance does not establish energy-VAD or transcription accuracy.

## Revision events

The controller creates every transcript event through
`WebSocketStreamingSession._create_envelope()`. The session therefore remains
the authority for monotonic `event_id`, immutable `stream_id`, `ts_server`, and
its replay buffer.

`PARTIAL` and `FINALIZED` events carry:

- a stable top-level `segment_id`;
- increasing `payload.revision`;
- complete replacement `payload.text`;
- authoritative `start_sample`, `end_sample`, and `sample_rate`;
- derived second timestamps in both the envelope and `payload.segment`;
- `final` and a canonical `final_reason`.

A later revision replaces the earlier text for the same segment. It is not an
append delta. `FINALIZED` precedes `SESSION_ENDED` and is never cleared to make
room for an error event.

## Runtime ownership

The default session decodes growing prefixes. Set `partial_results` to `false`
at creation to skip all interim inference. The same controller classifies frames,
bridges short pauses and finalizes at a VAD boundary, the utterance cap or EOF.
Each completed utterance has a single revision. Disconnecting preserves the
unfinished audio and the selected mode for a subsequent resume.

Each hypothesis passes the exact active prefix to `ASRRuntime.run_inference()`.
The inference worker converts the mono little-endian samples to float32 by
dividing by 32,768. The built-in engine accepts that array directly. An injected
engine offering only `transcribe_file` receives a private temporary WAV inside
the same inference slot. Models injected into `TranscriptionEngine` through
`backend_factory` also retain their path interface unless they explicitly set
`supports_pcm = True` to receive a one-dimensional NumPy float32 array.
An error from a PCM-capable engine propagates without a second attempt through
the file interface.

The process runtime owns these responsibilities.

- the one selected engine instance;
- device and compute selection;
- inference concurrency;
- readiness and shutdown;
- typed inference and output failure.

The adapter validates that the public sample interval exactly matches the PCM
payload before runtime work. Repeated cancellation cannot release a slot or
allow shutdown to close the engine while its native worker is still running.

## Failure truth

`ASRInferenceError`, `ASROutputError`, and unexpected classifier/backend
failures become one non-recoverable `ERROR` envelope. The event contains a
stable reason code and bounded context. Provider exception text remains in the
local exception chain and logs.

No public transcript event may contain `[processing...]`, `[final segment]`, a
raw provider path, or raw unexpected exception text.

Terminal failure clears bounded controller buffers, marks the protocol session
`ERROR`, emits the error through the same envelope authority, and rejects
subsequent audio.

## Deliberate boundary

This contract does not earn optional live diarization, prosody, emotion,
conversation physics, correction detection, or other live enrichment. Those
flags are rejected rather than silently ignored. General decoding and
resampling also remain outside the route; clients must provide the negotiated
PCM format.

The stable router combines `service_runtime_streaming` and `service_stream_sessions`. Both use the same application registry. The legacy `service_streaming` module remains importable for direct callers.

## Acceptance evidence

Before promoting the public route, verification on Python 3.12 and 3.13 must cover:

- direct route ownership with no self-editing workflow;
- exact source formatting and typing;
- one process engine reused by streaming hypotheses;
- stable revision identity and envelope ordering;
- exact PCM conversion, real WAV and PCM result parity, and compatibility with file-only engines;
- bounded silence and exact sample-span validation;
- unsupported negotiation distinguished from runtime readiness;
- sanitized inference and unexpected failure;
- finalized-before-error and finalized-before-session-ended ordering;
- the actual WebSocket transaction from the installed API wheel outside the
  checkout;
- the full non-heavy repository suite on Python 3.12.

### Framing recovery acceptance (#642)

`tests/test_streaming_pcm.py` checks residual bytes, fixed-frame equivalence,
short EOF frames, malformed final samples, input bounds, and terminal cleanup.
`tests/test_streaming_packetization.py` compares the default classifier and real
incremental core under one-message, 20 ms, uneven, random, and odd-byte
partitions with an explicit deterministic ASR backend. It checks all revision
payloads, finalized intervals/reasons, sample accounting, and model-call/work
counts, not only the final concatenated text.

The installed-wheel job exercises the same route from outside the checkout. The real CPU [smoke test](../tests/test_smoke_streaming_resume.py) compares interrupted and uninterrupted transcription on the meeting fixture. See the [writer contract](WEBSOCKET_TRANSPORT_CONTRACT.md) and [resume protocol](STREAMING_API.md#resume-protocol).
