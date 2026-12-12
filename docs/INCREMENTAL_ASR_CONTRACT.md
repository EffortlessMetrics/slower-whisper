# Incremental ASR contract

The stable raw-audio streaming core treats each VAD utterance as one public
segment whose text may be revised until one explicit finalization boundary.
It does not append complete prefix hypotheses as new text chunks.

## Input boundary

The core accepts boundary-homogeneous audio chunks:

- 16 kHz;
- mono;
- signed 16-bit little-endian PCM;
- a trusted upstream `speech` decision covering the complete chunk;
- server-owned chunk, cadence, and active-utterance bounds.

General decoding and resampling remain outside this seam.

The public `/stream` ASR path accepts this exact PCM contract. Its route-owned
classifier supplies the speech decision, and its bounded silence window turns
the configured gap into explicit `vad_boundary` finality.

## Revision identity

One active utterance receives one stable and unique `segment_id`:

```text
segment_id = seg-00000001
revision 1: "the quick"             final=false
revision 2: "the quick brown"       final=false
revision 3: "the quick brown fox"   final=true
```

A later revision replaces the prior text projection for that segment. It is not
an append-only delta. Revisions increase monotonically. Finalization preserves
the same segment identity and names one reason:

- `vad_boundary`;
- `max_utterance`;
- `end_of_stream`.

The core validates those reasons at runtime rather than relying on static
`Literal` typing alone. Injected segment-ID factories may not return blank,
non-string, or duplicate identifiers.

## Time authority

The core owns integer sample positions. Public intervals are half-open:
`[start_sample, end_sample)`. Seconds are derived only during serialization.
Clearing an internal buffer or splitting continuous speech at the maximum
utterance duration cannot reset or overlap the public clock.

## Bounded work

Inference cadence is determined by received audio samples, not network packet
frequency. Equivalent PCM under different packet fragmentation produces the
same revision sequence, backend calls, and work metrics.

The default cadence uses deterministic geometric backoff. A 30-second
continuous utterance submits prefixes at 1, 2, 4, 8, 16, and 30 seconds. That is
six model calls and 61 seconds of submitted prefix audio, rather than 59 calls
and 914.5 seconds from a fixed half-second cadence. Tests may set the backoff
factor to one when they need a linear schedule.

Active audio never exceeds `max_utterance_samples`. The PCM buffer never exceeds
`max_utterance_samples * bytes_per_sample_frame` bytes. Finalization reuses the
last hypothesis when no new audio arrived, avoiding a duplicate model call at a
VAD boundary.

The metrics receipt records:

- model calls;
- total submitted prefix samples;
- peak active audio bytes;
- revisions emitted;
- segments finalized;
- absolute samples received.

## Failure semantics

Backend inference failure becomes `ASRInferenceError` and moves the session to
`failed`. Invalid non-text output becomes `ASROutputError`. Neither condition is
observationally equivalent to “not enough audio for a hypothesis yet.” A failed
or ended session rejects further audio with `RuntimeNotReadyError`.

Terminal inference failure clears the active PCM buffer and segment state. The
failure reason remains available through bounded public context, while provider
exception text remains available only through local exception chaining.

## Public route ownership

`service_runtime_streaming` now consumes `ASRRevision` directly. It adapts the
process-owned `ASRRuntime`, creates events through the existing session envelope
API, and never invokes the legacy `StreamingASRAdapter` or mock transcript path.
The legacy module remains mounted only for its non-WebSocket session-management
endpoints.

WebSocket event serialization, session envelope IDs, and replay remain owned by
`WebSocketStreamingSession`. Optional live enrichment remains a separate lane
and is rejected by the stable negotiation contract rather than silently
ignored.

See [WEBSOCKET_REAL_ASR_CONTRACT.md](WEBSOCKET_REAL_ASR_CONTRACT.md) for the
installed route transaction.

## Acceptance evidence

The `Incremental ASR Contract` workflow proves on Python 3.12 and 3.13:

- stable unique identity and replacement revisions;
- explicit and runtime-validated finality;
- absolute monotonic sample time;
- packetization-invariant revisions and model work;
- geometrically bounded default prefix work;
- bounded active memory and failure cleanup;
- typed inference and output failure;
- strict PCM input negotiation;
- synchronous and asynchronous backend support;
- randomized packet fragmentation;
- the same semantic transaction from the installed wheel outside the checkout.

The `WebSocket Real ASR Contract` additionally proves that the public installed
route uses this core with the process-owned engine, stable envelope identity,
bounded silence, and sanitized terminal failure.

## Direct Python sessions

`WebSocketStreamingSession(asr_model=model)` uses a caller-owned model and the
same framing, revision and finalization code as the service. Pass `asr_config`
to choose the beam size, language, energy threshold and timing limits. Specify
`pcm_s16le` at 16 kHz. A supplied model receives NumPy arrays by default. Set
`supports_pcm = False` on a file-only model. Its temporary WAV stays alive
until the result iterator finishes.

The model receives complete active prefixes. Keep the highest revision of each
segment ID, then commit its single final. Silence produces no model calls. A
provider error, malformed result or incomplete final sample ends the session
with one nonrecoverable `ERROR`. Stop using that session after an error.

Omitting `asr_model` disables transcription. The session can still report
lifecycle events, statistics and explicitly enabled analysis. Only the
experimental whole-recording diarization hook retains previous chunks in the
session. The hosted text route rejects live diarization.

## Direct use of the older adapter

`StreamingASRAdapter` remains available to Python callers with their own model.
It accepts complete S16LE samples at 16 kHz and returns chunks with absolute
timestamps. A call that crosses `max_chunk_duration_sec` can return multiple
windows. A partial decode keeps the current origin. An empty result, a forced
split or a trimmed silent tail advances the clock by the full number of samples
consumed. `flush()` sends any remaining audio once, including a final window
shorter than 400 ms. `reset()` starts a new sample clock.

`buffer_duration_sec` continues to report total input time since reset. The
adapter stores an integer sample count and at most one pending window of PCM.
Check `pending_duration_sec` to see how much audio it retains. The caller owns
the original input message.

The direct adapter raises `ASRInferenceError` or `ASROutputError` for a failed
decode and discards that window. A valid empty decode returns an empty list.
A file-only model can opt in with `supports_pcm = False`.

This adapter can decode the same prefix more than once as the window grows.
For packetization-independent revisions, final event identities and replay,
use the public `/stream` contract above.
