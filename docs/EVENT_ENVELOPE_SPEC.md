# Event Envelope Specification

**Version:** 2.1.0
**Scope** — The mounted WebSocket subset is stable for the v2 candidate. Additional Python component events are experimental.
**Schema:** [`transcription/schemas/stream_event.schema.json`](../transcription/schemas/stream_event.schema.json)

Validate the mounted route with `#StableWebSocketEvent` and start options with `#StableWebSocketConfig` in the schema above. The root schema covers the wider Python component catalog. The deprecated [batch SSE route](STREAMING_API.md#rest-sse-api) has a separate wire format.

## Overview

The [stable WebSocket reference](STREAMING_API.md#event-envelope-specification) defines the mounted route. This catalog includes additional legacy and experimental Python event producers. The live route rejects speaker and enrichment flags. It emits six types listed by `GET /stream/config`.


The event envelope provides a consistent wrapper for all streaming events, enabling:
- **Event ordering** via monotonically increasing `event_id`
- **Session correlation** via `stream_id`
- **Timing information** via `ts_server` and audio timestamps
- **Type-safe payloads** specific to each event type

## Envelope Structure

```json
{
  "schema_version": "2.1.0",
  "event_id": 1,
  "stream_id": "str-550e8400-e29b-41d4-a716-446655440000",
  "segment_id": "seg-0",
  "type": "FINALIZED",
  "ts_server": 1706400000000,
  "ts_audio_start": 0.0,
  "ts_audio_end": 2.5,
  "payload": { ... }
}
```

### Required Fields

| Field | Type | Description |
|-------|------|-------------|
| `event_id` | integer | Monotonically increasing ID per stream. Starts at 1. Coalescing and omitted connection controls can cause gaps. |
| `stream_id` | string | Unique stream identifier: `str-{uuid4}`. Immutable for session duration. |
| `type` | string | Server message type (see [Event Types](#event-types)). |
| `ts_server` | integer | Server timestamp in Unix epoch milliseconds. |
| `payload` | object | Event-specific payload (schema varies by type). |

### Optional Fields

| Field | Type | Description |
|-------|------|-------------|
| `schema_version` | string | Schema version (semver). Default: `"2.1.0"`. |
| `segment_id` | string \| null | Segment identifier: `seg-{seq}`. Null for non-segment events. |
| `ts_audio_start` | number \| null | Audio timestamp start (seconds). Null for non-audio events. |
| `ts_audio_end` | number \| null | Audio timestamp end (seconds). Null for non-audio events. |

## Event Types

### Core Events (v2.0)

| Type | Description | Has Segment ID |
|------|-------------|----------------|
| `SESSION_STARTED` | Session initialization confirmed | No |
| `PARTIAL` | In-progress transcription (may change) | Yes |
| `FINALIZED` | Final transcription (immutable) | Yes |
| `SPEAKER_TURN` | Speaker turn boundary | No |
| `SEMANTIC_UPDATE` | Semantic annotations for a turn | No |
| `DIARIZATION_UPDATE` | Incremental speaker assignments | No |
| `ERROR` | Error information | No |
| `SESSION_ENDED` | Session completed with stats | No |
| `PONG` | Keep-alive response | No |

### Reflex Events (v2.1)

| Type | Description | Has Segment ID |
|------|-------------|----------------|
| `PHYSICS_UPDATE` | Conversation dynamics metrics | No |
| `AUDIO_HEALTH` | Audio quality metrics | No |
| `VAD_ACTIVITY` | Voice activity detection state | No |
| `BARGE_IN` | User speech during TTS playback | No |
| `END_OF_TURN_HINT` | Speaker may have finished | No |

## Payload Schemas

### SESSION_STARTED

```json
{
  "session_id": "str-550e8400-e29b-41d4-a716-446655440000"
}
```

On the mounted route this acknowledgement also carries a private rotated token, attachment epoch, audio cursor and replay counts. Client observers receive a copy without the token. The `session_id` matches the envelope `stream_id`.

### SESSION_ENDED

```json
{
  "stats": {
    "chunks_received": 100,
    "bytes_received": 320000,
    "segments_partial": 15,
    "segments_finalized": 10,
    "events_sent": 45,
    "events_dropped": 0,
    "errors": 0,
    "backpressure_events": 0,
    "resume_attempts": 0,
    "duration_sec": 30.5
  }
}
```

### PARTIAL

Use `payload.text` as a complete replacement for the segment. Its interval is `[start_sample, end_sample)` at `sample_rate`. The stable route returns an increasing `revision`, `final=false`, null `final_reason` and `segment.speaker_id=null`.

### FINALIZED

The immutable final carries `final=true` and one of `vad_boundary`, `max_utterance` or `end_of_stream`. See the [complete example](STREAMING_API.md#event-envelope-specification). `segment.speaker_id` and `segment.audio_state` remain null on the stable route.

### SPEAKER_TURN

```json
{
  "turn": {
    "id": "turn-0",
    "speaker_id": "spk_0",
    "start": 0.0,
    "end": 5.0,
    "segment_ids": ["seg-0", "seg-1"],
    "text": "Hello, how are you today? I hope you're doing well."
  },
  "previous_speaker": null
}
```

### SEMANTIC_UPDATE

```json
{
  "turn_id": "turn-0",
  "keywords": ["greeting", "wellbeing"],
  "risk_tags": [],
  "actions": [],
  "question_count": 1,
  "intent": "greeting",
  "sentiment": "positive",
  "context_size": 1
}
```

### DIARIZATION_UPDATE

```json
{
  "update_number": 1,
  "audio_duration": 10.5,
  "num_speakers": 2,
  "speaker_ids": ["spk_0", "spk_1"],
  "assignments": [
    { "start": 0.0, "end": 5.0, "speaker_id": "spk_0", "confidence": 0.95 },
    { "start": 5.5, "end": 10.5, "speaker_id": "spk_1", "confidence": 0.92 }
  ]
}
```

### ERROR

```json
{
  "code": "ASR_TIMEOUT",
  "message": "ASR processing timed out after 30 seconds",
  "recoverable": true,
  "details": { "timeout_ms": 30000 }
}
```

**Error Codes:**
- `ASR_TIMEOUT` - ASR processing timeout (recoverable)
- `ASR_FAILURE` - ASR processing failed (recoverable)
- `ENRICHMENT_FAILURE` - Enrichment failed (recoverable)
- `SEQUENCE_ERROR` - Invalid message sequence (recoverable)
- `BUFFER_OVERFLOW` - Event buffer full (recoverable, PARTIAL dropped)
- `RESUME_GAP` - Resume gap too large (not recoverable)
- `SESSION_ERROR` - Session-level error (not recoverable)
- `INVALID_MESSAGE` - Malformed client message (recoverable)
- `RATE_LIMITED` - Rate limit exceeded (recoverable)
- `DIARIZATION_FAILURE` - Diarization failed (recoverable)
- `SESSION_MISMATCH` - Session ID mismatch (not recoverable)

### PONG

```json
{
  "timestamp": 1706400000000,
  "server_timestamp": 1706400000050
}
```

Echo of client's PING timestamp plus server timestamp for latency measurement.

### PHYSICS_UPDATE (v2.1)

```json
{
  "speaker_talk_times": {
    "spk_0": 15.5,
    "spk_1": 12.3
  },
  "total_duration_sec": 30.0,
  "interruption_count": 2,
  "interruption_rate": 4.0,
  "mean_response_latency_sec": 0.8,
  "speaker_transitions": 5,
  "overlap_duration_sec": 1.2
}
```

### AUDIO_HEALTH (v2.1)

```json
{
  "clipping_ratio": 0.01,
  "rms_energy": -25.0,
  "snr_proxy": 20.5,
  "spectral_centroid": 2500.0,
  "quality_score": 0.85,
  "is_speech_likely": true
}
```

### VAD_ACTIVITY (v2.1)

```json
{
  "energy_level": -30.0,
  "is_speech": false,
  "silence_duration_sec": 2.5
}
```

### BARGE_IN (v2.1)

```json
{
  "energy": -20.0,
  "tts_elapsed_sec": 1.5
}
```

Emitted when user speech is detected during TTS playback.

### END_OF_TURN_HINT (v2.1)

```json
{
  "confidence": 0.85,
  "silence_duration_sec": 1.0,
  "prosodic_cues": {
    "falling_intonation": true,
    "final_lengthening": false
  }
}
```

## Ordering Guarantees

Event IDs increase within the stream. Partials may be coalesced. Finalized revisions share the segment ID of any prior partials and remain immutable. On explicit end the final revisions precede `SESSION_ENDED`. On active reconnect the server replays missed events before a fresh `SESSION_STARTED` with a higher epoch. When recovering a failed final delivery, it finishes with `SESSION_ENDED` and closes without opening a new epoch for audio.

## Backpressure Handling

The [writer](WEBSOCKET_TRANSPORT_CONTRACT.md) pauses reads and may coalesce partial revisions. Durable overflow fails explicitly. Private controls and pongs are excluded from replay.

## Resume Protocol

Use the [authenticated attachment protocol](STREAMING_API.md#resume-protocol) with the current attach token, session ID and last accepted event ID. A gap in durable history returns a terminal `RESUME_GAP`.

## Version Compatibility

- Check `schema_version` field for protocol version
- v2.0 clients should ignore unknown event types
- v2.1 events (`PHYSICS_UPDATE`, `AUDIO_HEALTH`, etc.) are optional extensions
- Server may omit v2.1 events if features are disabled

## See Also

- [Streaming Architecture](STREAMING_ARCHITECTURE.md) - Full protocol documentation
- [Streaming API](STREAMING_API.md) - Client integration guide
- [JSON Schema](../transcription/schemas/stream_event.schema.json) - Machine-readable schema
