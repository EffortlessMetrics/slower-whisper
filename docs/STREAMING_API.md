# Streaming API Reference

Use `/stream` for live mono PCM. Use [`POST /transcribe`](API_SERVICE.md#transcribe-audio) for an uploaded file with optional batch diarization. [Batch SSE](#rest-sse-api) is experimental and deprecated. The live route produces text and sample intervals. It rejects live diarization, prosody and emotion because it cannot attribute ongoing speech to a speaker or enrich it reliably.

## Quick start

Run the API with one worker. The first start downloads the specified model unless it is already cached.

```bash
uv sync --locked --extra api
SLOWER_WHISPER_MODEL=tiny SLOWER_WHISPER_DEVICE=cpu SLOWER_WHISPER_COMPUTE_TYPE=int8 \
  uv run uvicorn transcription.service:app --host 127.0.0.1 --port 8000 --workers 1
```

In a second terminal, run either example from the repository root.

```bash
curl --fail http://127.0.0.1:8000/stream/config
uv run python examples/streaming/websocket_client_demo.py --url ws://127.0.0.1:8000/stream --duration 1
uv run python examples/streaming/websocket_client_demo.py --url ws://127.0.0.1:8000/stream --async-iter \
  --audio benchmarks/data/diarization/meeting_dual_voice.wav
node examples/streaming/resume_session.mjs http://127.0.0.1:8000
```

The first Python demo sends one second of silence. Expect a clean end with ten chunks and no transcript. The second uses a real recording. The JavaScript demo needs Node.js 22 or newer and deliberately reconnects once. Expect epochs 1 and 2 and two acknowledged chunks.

## WebSocket API

Connect to `ws://127.0.0.1:8000/stream`. Each WebSocket **text frame** contains one JSON object. The default wire budget is 128 KiB of decoded audio per frame. `GET /stream/config` reports the active caps, supported message types and format.

### Protocol overview

1. Start directly with `START_SESSION` or attach a [reservation](#rest-session-management) with `RESUME_SESSION`. Wait for `SESSION_STARTED` before sending audio. Save its private credential in memory.
2. Send `AUDIO_CHUNK` messages with strictly increasing nonnegative integer sequence numbers. The first message can start at 1. `PING` followed by the matching `PONG` confirms the server's last processed sequence.
3. Replace each segment's previous hypothesis on `PARTIAL`. Commit it once on `FINALIZED`. A short utterance may finalize without a partial.
4. Send `END_SESSION` and keep reading until `SESSION_ENDED`. On a terminal `ERROR` stop sending. Unexpected socket loss before end allows [resume](#resume-protocol) within the process lifetime and limits.

### Message types

| Client message | Fields on the top-level object |
|---|---|
| `START_SESSION` | Optional `config` object for a new session |
| `RESUME_SESSION` | `session_id`, `attach_token` and `last_event_id`, with no configuration changes |
| `AUDIO_CHUNK` | `sequence` and `data` with standard padded base64 of raw PCM bytes |
| `PING` | Integer `timestamp` echoed in `PONG` |
| `TTS_STATE` | Boolean `playing`. Records playback state without producing new ASR features |
| `END_SESSION` | No other fields. Finalizes the remaining audio and ends the session |

```json
{"type":"START_SESSION","config":{"sample_rate":16000,"channels":1,"audio_format":"pcm_s16le","max_gap_sec":0.5}}
```

```json
{"type":"AUDIO_CHUNK","sequence":1,"data":"AAAAAA=="}
```

### Audio format requirements

Use 16 kHz, one channel, signed 16-bit little-endian samples. Strip file headers. Network boundaries may split a sample. The service carries the last byte into the next chunk and rejects a dangling byte at EOF. `max_gap_sec` controls the silence required to end an utterance. Its default is 1 second and its supported range is 0.1 through 10 seconds. Use `ffmpeg -i input.wav -ar 16000 -ac 1 -f s16le speech.pcm` to convert an existing recording.

### Choosing when to decode

By default, the server decodes interim results as speech arrives. Applications that only save completed segments can skip that work. Send this start message to wait for finals.

```json
{"type":"START_SESSION","config":{"partial_results":false}}
```

With `partial_results` set to `false` the server decodes each utterance once, at a silence boundary, the 30-second limit or an explicit end. Silence alone makes no model calls. The first transcript for each segment is `FINALIZED` with revision 1. A long uninterrupted turn can leave the display blank for up to 30 seconds of audio plus inference time. Continue reading control messages and errors throughout.

Use `POST /stream/sessions?partial_results=false` to reserve a session with this behavior. A resumed session keeps its original setting. Check `GET /stream/config` for `partial_results` support before using this option with an older deployment.

### Event envelope specification

The shipped [schema catalog](../transcription/schemas/stream_event.schema.json) defines `#StableWebSocketEvent` for this route and `#StableWebSocketConfig` for the `START_SESSION` config. The root schema also describes Python component events outside the mounted service. Check `GET /stream/config` for the supported subset.

Every server frame carries `type`, `event_id`, `stream_id`, `ts_server` (nonnegative integer Unix milliseconds), `schema_version` and `payload`. Audio revisions add `segment_id`, `ts_audio_start` and `ts_audio_end` in seconds. Audio times must be finite and nonnegative, with the end at or after the start. The Python client raises `ProtocolError` before delivering a frame with invalid times or a nonfinite JSON number anywhere in its payload.

This is a representative finalized utterance.

```json
{
  "schema_version": "2.1.0",
  "event_id": 4,
  "stream_id": "str-550e8400-e29b-41d4-a716-446655440000",
  "segment_id": "seg-00000001",
  "type": "FINALIZED",
  "ts_server": 1768040012000,
  "ts_audio_start": 0.5,
  "ts_audio_end": 2,
  "payload": {
    "segment": {"start":0.5,"end":2,"text":"Good morning.","speaker_id":null,"audio_state":null},
    "revision": 2,
    "text": "Good morning.",
    "start_sample": 8000,
    "end_sample": 32000,
    "sample_rate": 16000,
    "final": true,
    "final_reason": "vad_boundary"
  }
}
```

| Server message | Meaning |
|---|---|
| `SESSION_STARTED` | New attachment. Includes `session_id`, a fresh `attach_token`, `attachment_epoch`, `last_audio_sequence`, `disconnect_ttl_sec`, `resumed`, `replayed_events`, `replayed_durable`, `replayed_transient` and cumulative `disconnected_seconds` |
| `PARTIAL` | Full replacement hypothesis with `final=false` and a null final reason |
| `FINALIZED` | Immutable transcript revision. Reasons are `vad_boundary`, `max_utterance` or `end_of_stream` |
| `PONG` | Echoed `timestamp`, `server_timestamp` and, during a session, `last_audio_sequence` |
| `ERROR` | `code`, `message`, `recoverable` and optional `context`. Only continue when recoverable |
| `SESSION_ENDED` | End of the stream with aggregate `stats` including chunks, bytes, revisions and duration |

Event IDs increase within each stream. IDs can skip because a partial was coalesced or a private control was omitted from replay. Use `(stream_id, segment_id)` as the replacement key. Revisions increase within that key. The authoritative interval is `[start_sample, end_sample)`. A ping before session start uses a separate connection identifier. Start a new cursor when the logical stream changes.

The [packaged JSON schema](../transcription/schemas/stream_event.schema.json) also describes events available to direct Python extensions. Only the six messages above are advertised by the stable route. It sets `speaker_id` to null and leaves enrichment unavailable. Separate speaker intervals cannot establish who spoke a text segment.

## REST session management

| Method and path | Behavior |
|---|---|
| `GET /stream/config` | Public defaults, supported audio, server limits and resume policy |
| `POST /stream/sessions` | Create a reservation. Accepts the supported config fields as query parameters. Returns 201 with `session_id`, `attach_token`, `websocket_url`, `expires_at` (Unix seconds), `disconnect_ttl_sec` and `config` |
| `GET /stream/sessions` | Return the one session authorized by this token, or an empty list. Counts and registry statistics have the same scope |
| `GET /stream/sessions/{session_id}` | Read status, stats, config, times, last delivered event ID, last processed audio sequence, attachment epoch and replay occupancy |
| `DELETE /stream/sessions/{session_id}` | Ask the owning route to finalize and close. A detached session has no writer to return the final transcript |

Supply `Authorization: Bearer <current attach_token>` for list, status and delete. Missing, stale, wrong and expired credentials receive the same 404 on an individual resource. A malformed reservation returns 422. A full reservation pool returns 503. A reservation uses no ASR worker until attached.

The URL contains only `session_id`. Send the private token in the first WebSocket message. As soon as you receive `SESSION_STARTED`, you can request status with the new token. You do not need to send audio or wait for a `PONG`. Only the new token works for REST. The narrowly scoped retry below covers a lost WebSocket acknowledgement. Never put tokens in URLs, logs, transcript exports or telemetry. For remote use, put the service behind TLS, access control and rate limits. The session token controls an existing session. Creation still needs deployment-level access control.

## Resume protocol

```json
{"type":"RESUME_SESSION","session_id":"str-550e8400-e29b-41d4-a716-446655440000","attach_token":"<current private token>","last_event_id":7}
```

Pass 0 for an unused reservation. After a disconnect, send the last event **accepted by your application**. The service rejects simultaneous attachments. Once the previous writer releases its claim, the new socket receives eligible history after the cursor in event order, outstanding first deliveries, then a fresh `SESSION_STARTED`. Store the rotated token and resume sending at a higher sequence than `last_audio_sequence`. A reserved URL also accepts `START_SESSION` with the token and no config. Prefer `RESUME_SESSION` for both attachment cases.

On an active resume the service rotates the token. If the acknowledgement is lost, the token supplied for that attachment still works for a **detached WebSocket retry** until the service receives another client frame. A retry never displaces an attached writer. Send a `PING` after saving the rotated token to retire the previous credential immediately. An initial `START_SESSION` without a reservation has no prior token. For recovery during initial connection, reserve over REST first.

If the server already processed `END_SESSION` but a final socket write failed, resume only delivers the remaining history and final events. Read through `SESSION_ENDED`. There is no new `SESSION_STARTED` and no further audio is accepted. The service retires the stream after a successful terminal write. It cannot detect loss between that write and the application reading it.

A valid cursor does not replay expired partial revisions. The latest delivered partial for a live utterance is eligible until superseded or finalized. Finalized records and durable errors have a separate retention budget. Private acknowledgements and heartbeats stay out of replay. `RESUME_GAP` means the cursor is ahead of delivery or required durable history is unavailable. Stop and reconcile against the original recording. Retrying with a fabricated newer cursor can silently omit finalized speech.

The registry belongs to one ASGI application. Use one worker or pin all REST and WebSocket requests to the same process. Default limits are 32 active attachments, 32 detached sessions including reservations, a two-minute disconnect grace period and an hour from creation. Restarts, a full detached pool, successful terminal delivery, administrative close, expiration or loss of all valid credentials can prevent recovery. There is no persistent session store.

## Backpressure handling

A single writer coalesces pending partials for a segment and pauses input under pressure. It reserves room for a terminal error. Durable queue overflow closes with 1013 when the peer is still reachable. Read continuously and use bounded chunks. The service limits serialized bytes, event counts, write times and replay history independently. See the [transport contract](WEBSOCKET_TRANSPORT_CONTRACT.md) for accounting and error cases.

## Python client

Install `slower-whisper[api]` or use the repository environment above. The client uses one reader. By default, control methods and callbacks observe the same accepted events as `events()`. The token is available through `client.attach_token` and removed from public event payloads.

```python
import asyncio

from transcription.streaming_client import StreamingClient, StreamingConfig


async def transcribe(path):
    async with StreamingClient(StreamingConfig(url="ws://127.0.0.1:8000/stream")) as client:
        async def produce():
            await client.start_session()
            with open(path, "rb") as source:
                while chunk := source.read(32000):
                    await client.send_audio(chunk)
            await client.end_session()

        async with asyncio.TaskGroup() as group:
            group.create_task(produce())
            async for event in client.events():
                if event.type == "FINALIZED":
                    print(event.payload["text"])
                elif event.is_error:
                    print(event.payload["code"])


asyncio.run(transcribe("speech.pcm"))
```

For final results only, pass `partial_results=False` to `StreamingConfig` or `await client.start_session(partial_results=False)`. This option controls inference. `callback_only` independently controls delivery to the Python application.

During an active session the client sends an application `PING` every 30 seconds by default. If the matching `PONG` fails to arrive within 10 seconds, the client closes that socket and tries to resume the same session. Adjust `ping_interval` and `ping_timeout` in seconds for your service latency. A zero interval disables automatic heartbeats. The client still requests acknowledgements when its pending audio buffer fills.

You can call `await client.ping()` on a new socket before starting or resuming a session. This `PONG` has a connection ID and no `last_audio_sequence`. It appears in the public event stream and leaves the session cursor unchanged, even if the reply arrives during resume.

For a reservation or manual handoff, connect and call `await client.resume_session(session_id, cursor, attach_token=token)` in place of `start_session()`. Replayed events are both returned and observable. Apply them to your transcript only once. A new client needs the prior token and cursor. Inspect `client.attachment_epoch`, `client.last_event_id` and `client.stats.to_dict()` for receipt data.

On an unexpected disconnect the live client tries the same session up to `reconnect_attempts` times (default 3), with exponential delays starting at `reconnect_delay` (default 1 second) and capped at 30 seconds. An acknowledgement or pong releases confirmed PCM. At 256 pending chunks or 2 MiB the client requests confirmation before accepting more. After reconnect only unconfirmed sequences above the server cursor are resent. Explicit close clears that private buffer. `ReconnectError` surfaces after already accepted events have drained. By default the public queue and each replay or end result can hold 512 events. Exceeding any of these limits raises `ProtocolError`. A rejected event leaves the cursor and accepted counts unchanged. Use one continuous iterator in this mode, even if callbacks are enabled.

For callbacks alone, use `StreamingConfig(callback_only=True)`. This disables `events()` and the replay and final revision lists. Register `on_finalized` to receive every final segment, including replay. In this mode `end_session()` returns only the terminal event and `resume_session()` returns an empty list unless it receives a terminal event. Callbacks run synchronously on the reader. Keep them brief. A callback exception produces one local `callback_error` notification to `on_error`. It does not interrupt delivery or expose the exception text.

## JavaScript client

The [runnable Node client](../examples/streaming/resume_session.mjs) reserves with REST, handles a deliberate interruption, uses `PONG` as a chunk acknowledgement and finishes the stream. Given `speech.pcm` from the conversion above, run `node examples/streaming/resume_session.mjs http://127.0.0.1:8000 speech.pcm`. The essential attach operation uses the token in the frame.

```javascript
socket.send(JSON.stringify({
  type: "RESUME_SESSION",
  session_id: session.session_id,
  attach_token: session.attach_token,
  last_event_id: cursor,
}));
```

## Error handling

| Signal | Action |
|---|---|
| `no_session`, `invalid_message_type`, `invalid_audio_chunk` | Check lifecycle, JSON, base64 and sequence. Retry only when `recoverable` is true |
| `streaming_audio_unsupported` or close 1003 | Compare the requested PCM format, gap and feature flags with `/stream/config` |
| `session_unavailable` or close 1008 | Check the latest token, process affinity, prior writer, expiration and cursor. The server conceals other sessions |
| `runtime_not_ready` or `streaming_session_limit_exceeded` | Check model startup and capacity. Back off before opening another session |
| `streaming_audio_message_too_large` or close 1009 | Reduce the decoded chunk and total JSON size |
| `streaming_pcm_incomplete` | Check for an odd total byte count and truncated input |
| `asr_inference_failed`, `asr_output_invalid` or close 1011 | Inspect server diagnostics. Keep the original recording for reconciliation |

Validate the [route](../tests/test_public_streaming_real_asr.py), [reconnect and dispatch](../tests/test_streaming_reconnect.py), [real CPU parity](../tests/test_smoke_streaming_resume.py) and [transport](../tests/test_streaming_transport.py) with these commands.

```bash
uv sync --locked --extra dev
uv run pytest -q tests/test_streaming_reconnect.py tests/test_streaming_transport.py
SLOWER_WHISPER_TEST_REAL=1 uv run pytest -q -m smoke tests/test_smoke_streaming_resume.py
```

## REST SSE API

**Experimental and deprecated.** This compatibility endpoint finishes the complete batch, including requested speaker assignment, before sending the first segment. It loads its own model for the request and can use more memory alongside the process runtime. Prefer [batch JSON](API_SERVICE.md#transcribe-audio) for new file clients. Use [WebSocket streaming](#websocket-api) for live audio.

### Endpoint

```
POST /transcribe/stream
Content-Type: multipart/form-data
Accept: text/event-stream
```

### Request parameters

Send only `audio` as a multipart file. Other options belong in the URL query. SSE handles one completed upload. It has no WebSocket session ID, attach token or replay cursor.

```bash
curl --fail --no-buffer -H 'Accept: text/event-stream' \
  -F 'audio=@benchmarks/data/diarization/meeting_dual_voice.wav' \
  'http://127.0.0.1:8000/transcribe/stream?model=tiny&device=cpu&language=en'
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `audio` | file | required | Audio file to transcribe |
| `model` | string | "large-v3" | Whisper model (tiny, base, small, medium, large-v3) |
| `language` | string | null | Language code (e.g., "en", "es") or null for auto-detect |
| `device` | string | "cpu" | Device for inference ("cuda" or "cpu") |
| `compute_type` | string | null | Precision override (float16, float32, int8) |
| `task` | string | "transcribe" | Task ("transcribe" or "translate" to English) |
| `enable_diarization` | bool | false | Run speaker diarization |
| `diarization_device` | string | "auto" | Device for diarization ("cuda", "cpu", "auto") |
| `min_speakers` | int | null | Minimum expected speakers (hint) |
| `max_speakers` | int | null | Maximum expected speakers (hint) |
| `overlap_threshold` | float | null | Minimum overlap ratio for speaker assignment (0.0-1.0) |
| `word_timestamps` | bool | false | Include word-level timestamps |

### Response format

The HTTP response uses `Content-Type: text/event-stream` and `X-Transcription-Mode: batch`. Read each `data:` line as JSON and use the `type` field to distinguish messages. A blank line separates messages. This abbreviated response illustrates one segment.

```text
data: {"event_id":1,"stream_id":"sse-example","type":"FINALIZED","ts_server":1770000000000,"segment_id":"seg-0","ts_audio_start":0.0,"ts_audio_end":1.2,"payload":{"segment":{"id":0,"start":0.0,"end":1.2,"text":"Good morning."}}}

data: {"event_id":2,"stream_id":"sse-example","type":"SESSION_ENDED","ts_server":1770000000001,"payload":{"total_segments":1,"file_name":"meeting.wav","language":"en","stats":{"segments_finalized":1,"segments_partial":0}}}
```

- `FINALIZED` occurs once per completed segment. Read `payload.segment`, including speaker labels and words when available. There are no partial, progress or speaker-update messages.
- `SESSION_ENDED` completes a successful response and includes counts, the upload name and generation metadata. Read `payload.meta.receipt` for the model, runtime and available package identity. Silence can end with zero segments.
- `ERROR` after the HTTP headers is terminal. Check `payload.code`. Treat a connection loss before the terminal message as an incomplete response.

Invalid requests may fail with an HTTP error before any messages. The HTTP result stream has no replay or reconnect protocol. See the [batch stream tests](../tests/test_sse_batch_contract.py) for ordering and cancellation behavior.
