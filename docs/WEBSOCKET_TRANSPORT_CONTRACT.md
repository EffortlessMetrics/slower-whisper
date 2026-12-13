# WebSocket Transport Contract

One bounded writer sends events on each accepted `/stream` connection. ASR produces revisions. The writer records each successful send before accepting the next event for transmission.

## Authority

`OutboundEventController` is the only normal-path caller of the WebSocket send callable. The route, ASR controller, session model, and optional event producers publish envelopes to that controller.

The controller owns:

- queued event and serialized-byte limits;
- a reserved terminal event/byte slot;
- one sequential writer task;
- partial coalescing by stable `segment_id`;
- pressure gating before more inbound audio is accepted;
- delivered-only replay history;
- explicit delivery and capacity failures;
- transport metrics retained when the connection closes.

Direct `send_json`, `send_text`, or `send_bytes` calls in the stable route are a contract failure.

## Durability

Events are classified by server policy:

- `PARTIAL` is coalescible. A newer queued partial for the same segment replaces the older queued partial. Under hard pressure, an undelivered partial may be dropped.
- Pongs and high-frequency observational updates are transient.
- session lifecycle, finality, errors, semantic/speaker updates, and other non-partial events are durable.

Durable events do not silently disappear. If durable work cannot fit inside the bounded queue, the route reports `streaming_transport_capacity_exceeded` from a reserved slot and closes with code 1013. If the write itself fails, the metrics record the failure.

If a pending write is cancelled, the writer releases the queue and wakes the
reader, replay producers and anyone waiting for delivery to finish. They receive
a delivery error. Only successful sends enter replay history. An explicit
connection abort releases the same waiters without counting a write failure.

## Replay truth

Replay is recorded only after the sole writer successfully sends an event. Event creation, queue admission, and attempted delivery are not delivery evidence.

Event IDs increase in creation order. A skipped ID may represent a coalesced
partial or an undelivered event. A replacement goes to the tail of the queue so
it cannot pass an earlier durable event. Replay retains the latest delivered
partial for an active segment and removes it when the final revision arrives.
The writer paces replay to fit the live queue even when the history is larger.

Durable and transient histories are bounded separately. Transient partial churn therefore cannot evict finality or error history. If durable history is evicted and a cursor predates it, resume fails with `RESUME_GAP` rather than pretending continuity.

The stable route disables the legacy creation-time replay buffer. The application registry owns the delivered history across connections. Credential-bearing acknowledgements and pongs advance the cursor but are excluded from replay. Durable ASR revisions awaiting their first successful write are staged within the same event and byte limits and are never reported as replayed deliveries.

## Inbound bounds

Server limits are not negotiated by the client. `/stream/config` exposes the active public envelope.

The server checks the size of the incoming WebSocket text before JSON parsing.
The default decoded audio limit is 128 KiB. The total message allowance covers
padded base64 and 2 KiB of JSON framing. Configure the ASGI server's own frame
limit too, since ASGI has already read the text by the time the route sees it.
Audio sequence values must be nonnegative integers.

Before base64 allocation, `AUDIO_CHUNK` enforces the maximum encoded length implied by `max_decoded_audio_message_bytes`. Decoding is strict and the exact decoded length is checked again. Oversize input returns the typed terminal reason `streaming_audio_message_too_large` and closes with WebSocket code 1009.

The process also owns:

- maximum active sessions;
- maximum session duration;
- queue pressure thresholds;
- send and drain timeouts.

## Acceptance

The WebSocket Real ASR Contract workflow exercises these cases in the source tree and in a clean API wheel environment on Python 3.12 and 3.13.

- one-writer source ownership;
- coalescing by segment identity;
- durable terminal reserve;
- event and byte bounds;
- inbound pressure;
- delivered-only replay;
- transient churn isolation;
- durable gap detection;
- strict pre-decode audio limits;
- bounded process admission;
- explicit writer failure;
- installed-wheel public route behavior from an unrelated working directory.

[Reconnect tests](../tests/test_streaming_reconnect.py) cover the process-local registry, missing first deliveries, token rotation, expiry and one-reader client. [Delivery tests](../tests/test_streaming_delivery_edges.py) also cover lost acknowledgements, cancelled controls and failed terminal writes. See the [wire protocol](STREAMING_API.md#resume-protocol) for attachment order and retry limits.
