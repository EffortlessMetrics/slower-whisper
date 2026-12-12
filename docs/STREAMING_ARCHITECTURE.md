# Streaming Architecture

The [public streaming API](STREAMING_API.md) accepts raw mono PCM and returns transcript revisions through `/stream`. This guide also covers direct Python classes for chunk ingestion, file-backed enrichment, semantics and speaker hooks. Those extensions have a separate lifecycle. The service does not mount them as live capabilities.

---

## Table of Contents

1. [Overview](#overview)
2. [Message Flow](#message-flow)
3. [Event Types](#event-types)
4. [Session Classes](#session-classes)
5. [Event Callback API (v1.9.0)](#event-callback-api-v190)
6. [WebSocket Protocol (v2.0.0)](#websocket-protocol-v200)
7. [Performance Characteristics](#performance-characteristics)
8. [Examples](#examples)
9. [Integration Patterns](#integration-patterns)
10. [Monitoring and Metrics](#monitoring-and-metrics)
11. [Event Envelope Specification (v2.0.0)](#event-envelope-specification-v200)
    - [Event Envelope Structure](#event-envelope-structure)
    - [ID Contracts](#id-contracts)
    - [Event Types Specification](#event-types-specification)
    - [Ordering Guarantees](#ordering-guarantees)
    - [Backpressure Contract](#backpressure-contract)
    - [Resume Contract](#resume-contract)
    - [Security Posture](#security-posture)
    - [JSON Schema Reference](#json-schema-reference)
12. [Incremental Diarization (v2.0.0)](#incremental-diarization-v200)
    - [Hook Architecture](#hook-architecture)
    - [Available Hooks](#available-hooks)
    - [Integration with WebSocketStreamingSession](#integration-with-websocketstreamingsession)

---

## Overview

The streaming architecture enables real-time transcription and enrichment of audio conversations. It is designed around three core principles:

1. **Event-Driven**: All state changes emit typed events that downstream consumers can process
2. **Layered Processing**: Each layer (ASR, enrichment, semantic) operates independently
3. **Graceful Degradation**: Failures in enrichment do not block transcription

### Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        STREAMING PIPELINE                                │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  ┌──────────┐    ┌──────────────────┐    ┌────────────────────────────┐ │
│  │  Audio   │───▶│  ASR Engine      │───▶│   StreamingSession         │ │
│  │  Input   │    │  (faster-whisper)│    │   (base state machine)     │ │
│  └──────────┘    └──────────────────┘    └─────────────┬──────────────┘ │
│                                                        │                 │
│                        StreamChunk                     │                 │
│                    ┌───────────────────────────────────┘                 │
│                    │                                                     │
│                    ▼                                                     │
│  ┌─────────────────────────────────────────────────────────────────────┐│
│  │                    ENRICHMENT LAYER (Optional)                       ││
│  │  ┌────────────────────────┐    ┌────────────────────────┐           ││
│  │  │ StreamingEnrichment    │    │ LiveSemanticSession    │           ││
│  │  │ Session                │    │                        │           ││
│  │  │ - Prosody extraction   │    │ - Turn detection       │           ││
│  │  │ - Emotion recognition  │    │ - Keyword extraction   │           ││
│  │  │ - Audio state          │    │ - Risk tag detection   │           ││
│  │  └────────────┬───────────┘    └──────────┬─────────────┘           ││
│  │               │                           │                          ││
│  └───────────────┼───────────────────────────┼──────────────────────────┘│
│                  │                           │                           │
│                  ▼                           ▼                           │
│  ┌─────────────────────────────────────────────────────────────────────┐│
│  │                        EVENT STREAM                                  ││
│  │                                                                      ││
│  │  PARTIAL_SEGMENT ──▶ FINAL_SEGMENT ──▶ SEMANTIC_UPDATE              ││
│  │       │                    │                   │                     ││
│  │       └────────────────────┴───────────────────┘                     ││
│  │                            │                                         ││
│  │                            ▼                                         ││
│  │                    Downstream Consumers                              ││
│  │              (UI, LLM, Storage, Analytics)                           ││
│  └─────────────────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────────────────┘
```

### Component Summary

| Component | Module | Purpose |
|-----------|--------|---------|
| `StreamingSession` | `streaming.py` | Base state machine for post-ASR chunks |
| `StreamingEnrichmentSession` | `streaming_enrich.py` | Audio feature extraction layer |
| `LiveSemanticSession` | `streaming_semantic.py` | Turn-aware semantic annotation |

---

## Message Flow

### Data Flow Sequence

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         MESSAGE FLOW DIAGRAM                             │
└─────────────────────────────────────────────────────────────────────────┘

 Audio              ASR                 Streaming           Enrichment
 Input            Engine                Session              Layer
   │                 │                     │                    │
   │  audio chunk    │                     │                    │
   │────────────────▶│                     │                    │
   │                 │                     │                    │
   │                 │   StreamChunk       │                    │
   │                 │    {start, end,     │                    │
   │                 │     text,           │                    │
   │                 │     speaker_id}     │                    │
   │                 │────────────────────▶│                    │
   │                 │                     │                    │
   │                 │                     │──┐                 │
   │                 │                     │  │ State Machine   │
   │                 │                     │  │ - validate      │
   │                 │                     │  │ - extend/close  │
   │                 │                     │◀─┘                 │
   │                 │                     │                    │
   │                 │                     │  PARTIAL_SEGMENT   │
   │                 │                     │───────────────────▶│ (pass-through)
   │                 │                     │                    │
   │                 │                     │  FINAL_SEGMENT     │
   │                 │                     │───────────────────▶│
   │                 │                     │                    │──┐
   │                 │                     │                    │  │ Extract
   │                 │                     │                    │  │ - prosody
   │                 │                     │                    │  │ - emotion
   │                 │                     │                    │◀─┘
   │                 │                     │                    │
   │                 │                     │                    │
   │                 │                     │    StreamEvent     │
   │                 │                     │◀───────────────────│
   │                 │                     │    (enriched)      │
   │                 │                     │                    │
```

### Chunk → Segment State Transitions

```
┌────────────────────────────────────────────────────────────────────────┐
│                    STATE TRANSITION DIAGRAM                             │
└────────────────────────────────────────────────────────────────────────┘

                         ┌─────────────────┐
                         │     EMPTY       │
                         │   (no partial)  │
                         └────────┬────────┘
                                  │
                         chunk arrives
                                  │
                                  ▼
                         ┌─────────────────┐
              ┌──────────│    PARTIAL      │◀────────────┐
              │          │   (in-flight)   │             │
              │          └────────┬────────┘             │
              │                   │                      │
         same speaker        different speaker       same speaker
         gap <= max          OR gap > max            gap <= max
              │                   │                      │
              │                   ▼                      │
              │          ┌─────────────────┐             │
              │          │   FINALIZED     │             │
              │          │                 │             │
              │          └────────┬────────┘             │
              │                   │                      │
              │          emit FINAL_SEGMENT              │
              │                   │                      │
              │                   ▼                      │
              │          ┌─────────────────┐             │
              │          │  NEW PARTIAL    │─────────────┘
              │          │  (from chunk)   │
              │          └─────────────────┘
              │
              │
              │  extend segment
              │  emit PARTIAL_SEGMENT
              │
              └──────────────────────────────────────────┘
```

### Finalization Rules

A segment is finalized when:

1. **Speaker change**: New chunk has different `speaker_id`
2. **Time gap**: Gap between chunks exceeds `max_gap_sec` (default: 1.0s)
3. **End of stream**: `end_of_stream()` called explicitly

---

## Event Types

### StreamEventType Enum

```python
class StreamEventType(Enum):
    """Event types emitted by streaming sessions."""

    PARTIAL_SEGMENT = "partial_segment"   # Segment may change
    FINAL_SEGMENT = "final_segment"       # Segment complete, no more changes
    SEMANTIC_UPDATE = "semantic_update"   # Semantic annotation attached (v1.7+)
```

### Event Type Details

#### PARTIAL_SEGMENT

Emitted after each chunk when the segment is still building.

```python
StreamEvent(
    type=StreamEventType.PARTIAL_SEGMENT,
    segment=StreamSegment(
        start=0.0,
        end=2.5,
        text="Hello world",
        speaker_id="spk_0",
        audio_state=None  # Not enriched for partials
    ),
    semantic=None
)
```

**When to use**: Show live transcription in UI, update live caption display.

**Guarantees**:
- Text may grow or change with subsequent chunks
- Same segment may emit multiple PARTIAL events
- audio_state is always None (enrichment deferred to FINAL)

#### FINAL_SEGMENT

Emitted when a segment is complete and will not change.

```python
StreamEvent(
    type=StreamEventType.FINAL_SEGMENT,
    segment=StreamSegment(
        start=0.0,
        end=4.2,
        text="Hello world, how are you today?",
        speaker_id="spk_0",
        audio_state={
            "prosody": {"pitch": {"level": "high", "mean_hz": 245.3}},
            "emotion": {"valence": {"level": "positive", "score": 0.72}},
            "rendering": "[audio: high pitch, positive]"
        }
    ),
    semantic=None
)
```

**When to use**: Persist to database, send to LLM, update final transcript.

**Guarantees**:
- Text is final and will not change
- audio_state populated (if enrichment enabled)
- Exactly one FINAL event per segment

#### SEMANTIC_UPDATE (v1.7+)

Emitted when semantic annotation completes for a finalized turn.

```python
StreamEvent(
    type=StreamEventType.SEMANTIC_UPDATE,
    segment=StreamSegment(
        start=0.0,
        end=12.5,
        text="Can you send me the proposal by Friday?",
        speaker_id="spk_1"
    ),
    semantic=SemanticUpdatePayload(
        turn=Turn(id="turn_0", speaker_id="spk_1", ...),
        keywords=["proposal", "deadline"],
        risk_tags=[],
        actions=[{"text": "send proposal", "pattern": "imperative"}],
        question_count=1,
        context_size=5
    )
)
```

**When to use**: Route to action item workflow, detect escalation, trigger LLM analysis.

**Guarantees**:
- Only emitted for finalized turns (not segments)
- semantic field contains SemanticUpdatePayload
- Context window reflects recent conversation history

#### Future Event Types (v2.0.0)

| Event Type | Description |
|------------|-------------|
| `SPEAKER_TURN` | Explicit speaker change notification |
| `ERROR` | Processing error with recovery information |
| `HEARTBEAT` | Connection keep-alive (WebSocket only) |

---

## Session Classes

### StreamingSession (Base)

The core state machine for processing post-ASR chunks.

```python
from transcription.streaming import (
    StreamChunk,
    StreamConfig,
    StreamingSession,
    StreamEvent,
    StreamEventType,
)

# Configuration
config = StreamConfig(
    max_gap_sec=1.0  # Gap threshold to finalize segment
)

# Initialize session
session = StreamingSession(config)

# Process chunks
chunk: StreamChunk = {
    "start": 0.0,
    "end": 2.5,
    "text": "Hello world",
    "speaker_id": "spk_0"
}

events = session.ingest_chunk(chunk)
for event in events:
    if event.type == StreamEventType.PARTIAL_SEGMENT:
        print(f"[PARTIAL] {event.segment.text}")
    elif event.type == StreamEventType.FINAL_SEGMENT:
        print(f"[FINAL] {event.segment.text}")

# Finalize stream
final_events = session.end_of_stream()
```

#### StreamConfig

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `max_gap_sec` | float | 1.0 | Gap threshold to start new segment |

#### StreamChunk (Input)

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `start` | float | Yes | Start time in seconds |
| `end` | float | Yes | End time in seconds |
| `text` | str | Yes | Transcribed text |
| `speaker_id` | str \| None | No | Speaker identifier |

#### StreamSegment (State/Output)

| Field | Type | Description |
|-------|------|-------------|
| `start` | float | Segment start time |
| `end` | float | Segment end time |
| `text` | str | Aggregated text |
| `speaker_id` | str \| None | Speaker identifier |
| `audio_state` | dict \| None | Audio enrichment data (v1.7+) |
| `segment_id` | str \| None | Stable segment identity when `StreamConfig.emit_ids=True` |

With `emit_ids=True`, core and enrichment sessions preserve one `segment_id`
across all partial updates and the final event for that segment. Event IDs remain
monotonically increasing within the same `stream_id`, including finalization by
gap, speaker change, or end-of-stream and graceful enrichment failures. Consumers
can persist these fields and match partials to finals by `(stream_id, segment_id)`.
Calling `StreamingEnrichmentSession.reset()` starts a new stream identity and
restarts its event and segment counters; it does not restore a persisted session.

### StreamingEnrichmentSession

Extends base session with real-time audio feature extraction.

```python
from pathlib import Path
from transcription.streaming_enrich import (
    StreamingEnrichmentSession,
    StreamingEnrichmentConfig,
)
from transcription.streaming import StreamConfig, StreamEventType

# Configure enrichment
config = StreamingEnrichmentConfig(
    base_config=StreamConfig(max_gap_sec=1.0),
    enable_prosody=True,       # Extract pitch, energy, rate
    enable_emotion=True,       # Extract valence, arousal
    enable_categorical_emotion=False,  # Skip categorical labels
    speaker_baseline=None      # Use absolute thresholds
)

# Initialize with audio file
wav_path = Path("normalized_audio.wav")
session = StreamingEnrichmentSession(wav_path, config)

# Process chunks (same as base session)
events = session.ingest_chunk(chunk)

# FINAL segments now have audio_state populated
for event in events:
    if event.type == StreamEventType.FINAL_SEGMENT:
        audio_state = event.segment.audio_state
        if audio_state:
            print(f"Rendering: {audio_state['rendering']}")
            # "[audio: high pitch, loud volume, positive]"

# Get session statistics
stats = session.get_stats()
print(f"Processed {stats['chunk_count']} chunks")
print(f"Finalized {stats['segment_count']} segments")
print(f"Errors: {stats['enrichment_errors']}")

# Reset for reuse with same audio file
session.reset()
```

#### StreamingEnrichmentConfig

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `base_config` | StreamConfig | StreamConfig() | Base session configuration |
| `enable_prosody` | bool | False | Extract prosodic features |
| `enable_emotion` | bool | False | Extract dimensional emotion |
| `enable_categorical_emotion` | bool | False | Extract categorical labels |
| `speaker_baseline` | dict \| None | None | Baseline for speaker-relative normalization |

### LiveSemanticSession

Turn-aware semantic annotation for streaming conversations.

```python
from transcription.streaming_semantic import (
    LiveSemanticSession,
    LiveSemanticsConfig,
    SemanticUpdatePayload,
)
from transcription.streaming import StreamChunk, StreamEventType

# Configure semantics
config = LiveSemanticsConfig(
    turn_gap_sec=2.0,              # Gap to finalize turn
    context_window_turns=10,       # Keep 10 recent turns
    context_window_sec=120.0,      # Keep last 2 minutes
    enable_question_detection=True,
    enable_action_detection=True,
)

# Initialize session
session = LiveSemanticSession(config)

# Process chunks
for chunk in stream_of_chunks:
    events = session.ingest_chunk(chunk)

    for event in events:
        if event.type == StreamEventType.SEMANTIC_UPDATE:
            payload: SemanticUpdatePayload = event.semantic

            print(f"Turn {payload.turn.id} by {payload.turn.speaker_id}")
            print(f"  Keywords: {payload.keywords}")
            print(f"  Risk tags: {payload.risk_tags}")
            print(f"  Actions: {payload.actions}")
            print(f"  Questions: {payload.question_count}")

# Get context window for LLM
context = session.get_context_window()  # List of Turn objects
llm_context = session.render_context_for_llm()  # Formatted string

# Finalize stream
final_events = session.end_of_stream()
```

#### LiveSemanticsConfig

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `turn_gap_sec` | float | 2.0 | Gap to finalize turn |
| `context_window_turns` | int | 10 | Max turns in context |
| `context_window_sec` | float | 120.0 | Max context age (seconds) |
| `enable_question_detection` | bool | True | Count questions |
| `enable_action_detection` | bool | True | Detect action items |

#### SemanticUpdatePayload

| Field | Type | Description |
|-------|------|-------------|
| `turn` | Turn | Finalized Turn object |
| `keywords` | list[str] | Extracted keywords |
| `risk_tags` | list[str] | Risk indicators |
| `actions` | list[dict] | Detected action items |
| `question_count` | int | Number of questions |
| `context_size` | int | Current context window size |

---

## Event Callback API (v1.9.0)

The v1.9.0 release introduces a standardized callback interface for event-driven downstream processing. The callback API enables real-time reactive patterns like logging, persistence, alerting, and UI updates without polling or manual event processing.

### Overview

**Key Design Principles:**

1. **Protocol-Based**: Type-safe callback interface using Python `Protocol`
2. **Optional Methods**: Implement only the callbacks you need
3. **Exception Isolation**: Callback errors never crash the streaming pipeline
4. **Sync-First**: Synchronous callbacks for simplicity (async support planned for v2.0)

**Architecture:**

```
StreamChunk → StreamingEnrichmentSession → Events → Callbacks → Your Code
                      │                        │
                      │                   on_segment_finalized()
                      │                   on_speaker_turn()
                      │                   on_semantic_update()
                      │                   on_error()
                      │
                invoke_callback_safely() catches exceptions
```

---

### StreamCallbacks Protocol

The `StreamCallbacks` protocol defines four optional callback methods for different event types:

```python
from typing import Protocol
from transcription.streaming import StreamSegment
from transcription.streaming_semantic import SemanticUpdatePayload
from transcription.streaming_callbacks import StreamingError

class StreamCallbacks(Protocol):
    """Protocol for streaming event callbacks.

    Implement this protocol to receive real-time notifications as
    segments are finalized, speaker turns are detected, and semantic
    annotations are computed.

    All callbacks are optional - implement only what you need.
    Unimplemented methods default to no-op behavior.

    Important: Callback implementations must not raise exceptions.
    If a callback raises, it will be caught, logged, and on_error
    will be invoked. The streaming pipeline continues regardless.
    """

    def on_segment_finalized(self, segment: StreamSegment) -> None:
        """Called when a segment is finalized with enrichment complete.

        This is the primary callback for consuming enriched segments.
        The segment will have audio_state populated if enrichment was
        enabled and succeeded.

        Args:
            segment: The finalized segment with optional audio_state.
                     Guaranteed to have start, end, text, and speaker_id.
        """
        ...

    def on_speaker_turn(self, turn: dict) -> None:
        """Called when a speaker turn is detected.

        A turn is a contiguous sequence of segments from the same speaker.
        This callback fires when a turn boundary is detected (speaker change
        or long pause).

        Args:
            turn: Turn dictionary with keys:
                - id: Turn identifier (e.g., "turn_0")
                - speaker_id: Speaker identifier
                - start: Turn start time in seconds
                - end: Turn end time in seconds
                - segment_ids: List of segment IDs in this turn
                - text: Concatenated text from all segments
        """
        ...

    def on_semantic_update(self, payload: SemanticUpdatePayload) -> None:
        """Called when semantic annotations are computed for a turn.

        Semantic updates include keywords, risk tags, and action items
        extracted from the turn text.

        Args:
            payload: SemanticUpdatePayload with:
                - turn: The annotated Turn object
                - keywords: List of extracted keywords
                - risk_tags: List of detected risk flags
                - actions: List of action items
                - context_summary: Recent conversation context
        """
        ...

    def on_error(self, error: StreamingError) -> None:
        """Called when an error occurs during streaming.

        This includes enrichment failures, callback exceptions, and
        other recoverable errors. The streaming pipeline continues
        after recoverable errors.

        Args:
            error: StreamingError with exception details and context.
        """
        ...
```

---

### StreamingError Dataclass

The `StreamingError` dataclass provides structured error context:

```python
from dataclasses import dataclass

@dataclass(slots=True)
class StreamingError:
    """Error context for callback error handling.

    Attributes:
        exception: The exception that occurred.
        context: Human-readable context about where the error occurred.
        segment_start: Start time of segment being processed (if applicable).
        segment_end: End time of segment being processed (if applicable).
        recoverable: Whether the pipeline can continue after this error.
    """

    exception: Exception
    context: str
    segment_start: float | None = None
    segment_end: float | None = None
    recoverable: bool = True
```

**Example Error Objects:**

```python
# Enrichment error (recoverable)
StreamingError(
    exception=RuntimeError("Prosody extraction failed"),
    context="Enrichment completed with partial errors",
    segment_start=12.5,
    segment_end=15.8,
    recoverable=True
)

# Callback exception (recoverable)
StreamingError(
    exception=DatabaseError("Connection timeout"),
    context="Exception in callback on_segment_finalized",
    segment_start=None,
    segment_end=None,
    recoverable=True
)
```

---

### invoke_callback_safely Helper

The `invoke_callback_safely` function ensures callback exceptions never crash the pipeline:

```python
def invoke_callback_safely(
    callbacks: StreamCallbacks | object | None,
    method_name: str,
    *args,
    **kwargs,
) -> bool:
    """Invoke a callback method safely, catching and logging any exceptions.

    This function ensures that callback exceptions never crash the streaming
    pipeline. If a callback raises, it's logged and on_error is invoked
    (if available and not the failing method).

    Args:
        callbacks: The callbacks object (may be None).
        method_name: Name of the method to invoke (e.g., "on_segment_finalized").
        *args: Positional arguments to pass to the callback.
        **kwargs: Keyword arguments to pass to the callback.

    Returns:
        True if the callback was invoked successfully, False if it failed
        or callbacks was None.
    """
```

**Internal Behavior:**

1. Returns `False` if `callbacks` is `None` or method doesn't exist
2. Invokes the callback method with provided arguments
3. If callback raises:
   - Logs the exception with full traceback
   - Constructs a `StreamingError` object
   - Invokes `on_error(error)` (if available and not the failing method)
   - Returns `False` (pipeline continues)

**Example Usage in Session:**

```python
# In StreamingEnrichmentSession.ingest_chunk()
if event.type == StreamEventType.FINAL_SEGMENT:
    # Invoke callback for finalized segment
    invoke_callback_safely(
        self._callbacks,
        "on_segment_finalized",
        enriched_segment,
    )
```

---

### Integration with StreamingEnrichmentSession

The `StreamingEnrichmentSession` class integrates callbacks at key pipeline stages:

```python
from pathlib import Path
from transcription.streaming_enrich import (
    StreamingEnrichmentSession,
    StreamingEnrichmentConfig,
)
from transcription.streaming import StreamConfig

# Create callbacks object
class MyCallbacks:
    def on_segment_finalized(self, segment):
        print(f"[{segment.start:.2f}s] {segment.text}")
        self.db.insert(segment)

    def on_error(self, error):
        if not error.recoverable:
            self.alert_ops_team(error)

# Initialize session with callbacks
config = StreamingEnrichmentConfig(
    base_config=StreamConfig(max_gap_sec=1.0),
    enable_prosody=True,
    enable_emotion=True,
)

session = StreamingEnrichmentSession(
    wav_path=Path("audio.wav"),
    config=config,
    callbacks=MyCallbacks()  # Pass callbacks to session
)

# Process chunks - callbacks invoked automatically
for chunk in chunks:
    events = session.ingest_chunk(chunk)
    # No need to manually process events; callbacks already invoked

# Finalize stream
final_events = session.end_of_stream()
```

**Callback Invocation Points:**

| Session Method | Callback Invoked | When |
|----------------|------------------|------|
| `ingest_chunk()` | `on_segment_finalized()` | After enriching FINAL segments |
| `ingest_chunk()` | `on_error()` | On enrichment errors |
| `end_of_stream()` | `on_segment_finalized()` | For any remaining segments |
| `_enrich_stream_segment()` | `on_error()` | On enrichment failures |

---

### Example: LoggingCallbacks Implementation

The `examples/streaming/callback_demo.py` demonstrates a complete callback implementation:

```python
from dataclasses import dataclass, field
from transcription.streaming import StreamSegment
from transcription.streaming_callbacks import StreamingError

@dataclass
class LoggingCallbacks:
    """
    Example callback implementation that logs all events to console.

    Attributes:
        verbose: If True, prints detailed segment info including audio_state.
        segment_count: Running count of finalized segments.
        error_count: Running count of errors encountered.
        segments: List of all finalized segments (for post-processing).
    """

    verbose: bool = False
    segment_count: int = field(default=0, init=False)
    error_count: int = field(default=0, init=False)
    segments: list[StreamSegment] = field(default_factory=list, init=False)

    def on_segment_finalized(self, segment: StreamSegment) -> None:
        """Log finalized segment with optional audio_state."""
        self.segment_count += 1
        self.segments.append(segment)

        # Format timestamp range
        time_range = f"{segment.start:>6.2f}s - {segment.end:>6.2f}s"
        speaker = segment.speaker_id or "unknown"

        print(f"\n[FINALIZED #{self.segment_count}] {time_range} | speaker={speaker}")
        print(f'  Text: "{segment.text}"')

        # Show audio_state if present and verbose
        if segment.audio_state and self.verbose:
            rendering = segment.audio_state.get("rendering", "[no rendering]")
            print(f"  Audio: {rendering}")

            # Show extraction status
            status = segment.audio_state.get("extraction_status", {})
            prosody_status = status.get("prosody", "n/a")
            emotion_status = status.get("emotion_dimensional", "n/a")
            print(f"  Status: prosody={prosody_status}, emotion={emotion_status}")

    def on_error(self, error: StreamingError) -> None:
        """Log errors with context."""
        self.error_count += 1

        severity = "RECOVERABLE" if error.recoverable else "FATAL"
        print(f"\n[ERROR - {severity}] {error.context}")
        print(f"  Exception: {error.exception}")

        if error.segment_start is not None and error.segment_end is not None:
            print(f"  Segment: {error.segment_start:.2f}s - {error.segment_end:.2f}s")

    def print_summary(self) -> None:
        """Print summary statistics at the end of the stream."""
        print("\n" + "=" * 60)
        print("CALLBACK SUMMARY")
        print("=" * 60)
        print(f"Segments finalized: {self.segment_count}")
        print(f"Errors encountered: {self.error_count}")

        if self.segments:
            total_duration = self.segments[-1].end - self.segments[0].start
            print(f"Total duration: {total_duration:.2f}s")

            # Count segments with audio enrichment
            enriched = sum(1 for s in self.segments if s.audio_state)
            print(f"Segments with audio_state: {enriched}/{self.segment_count}")


# Usage
callbacks = LoggingCallbacks(verbose=True)
session = StreamingEnrichmentSession(
    wav_path=Path("audio.wav"),
    config=config,
    callbacks=callbacks
)

# Process stream
for chunk in chunks:
    session.ingest_chunk(chunk)

session.end_of_stream()

# Print final summary
callbacks.print_summary()
```

**Output:**

```
[FINALIZED #1]   0.00s -   2.50s | speaker=spk_0
  Text: "Hello world"
  Audio: [audio: high pitch, loud volume]
  Status: prosody=success, emotion=success

[FINALIZED #2]   3.00s -   5.50s | speaker=spk_1
  Text: "How are you today?"
  Audio: [audio: neutral pitch, moderate volume, positive]
  Status: prosody=success, emotion=success

[ERROR - RECOVERABLE] Enrichment completed with partial errors
  Exception: Failed to extract emotion
  Segment: 6.00s - 8.20s

====================================================================
CALLBACK SUMMARY
====================================================================
Segments finalized: 2
Errors encountered: 1
Total duration: 5.50s
Segments with audio_state: 2/2
```

---

### Best Practices

#### 1. Exception Handling

**DO: Let invoke_callback_safely handle exceptions**

```python
class MyCallbacks:
    def on_segment_finalized(self, segment):
        # No try/except needed - invoke_callback_safely catches exceptions
        self.db.insert(segment)  # May raise DatabaseError
        self.update_ui(segment)  # May raise ConnectionError
```

**DON'T: Wrap everything in try/except**

```python
# Not needed - adds unnecessary complexity
class MyCallbacks:
    def on_segment_finalized(self, segment):
        try:
            self.db.insert(segment)
        except Exception as e:
            logger.error(e)  # invoke_callback_safely already does this
```

#### 2. Error Monitoring

**DO: Use on_error for centralized error handling**

```python
class MyCallbacks:
    def __init__(self):
        self.error_count = 0
        self.metrics = PrometheusClient()

    def on_error(self, error):
        self.error_count += 1
        self.metrics.increment("streaming_errors", {
            "context": error.context,
            "recoverable": str(error.recoverable),
        })

        if not error.recoverable:
            self.alert_ops_team(error)
```

#### 3. Stateful Callbacks

**DO: Accumulate state for post-processing**

```python
class StatefulCallbacks:
    def __init__(self):
        self.segments = []
        self.risk_flags = []

    def on_segment_finalized(self, segment):
        self.segments.append(segment)

    def on_semantic_update(self, payload):
        if payload.risk_tags:
            self.risk_flags.append({
                "turn_id": payload.turn.id,
                "tags": payload.risk_tags,
                "timestamp": payload.turn.start,
            })

    def generate_report(self):
        return {
            "total_segments": len(self.segments),
            "total_duration": self.segments[-1].end - self.segments[0].start,
            "risk_flags": self.risk_flags,
        }
```

#### 4. Async Considerations (v2.0 Future)

**Current (v1.9): Synchronous callbacks only**

```python
class MyCallbacks:
    def on_segment_finalized(self, segment):
        # Must be synchronous - blocks streaming pipeline
        self.db.insert(segment)
```

**Future (v2.0): Async callback support planned**

```python
class AsyncCallbacks:
    async def on_segment_finalized(self, segment):
        # Non-blocking database insert
        await self.db.insert_async(segment)
        await self.notify_websocket_clients(segment)
```

**Workaround for v1.9: Use background queue**

```python
import queue
import threading

class QueuedCallbacks:
    def __init__(self):
        self.segment_queue = queue.Queue()
        self.worker_thread = threading.Thread(target=self._worker, daemon=True)
        self.worker_thread.start()

    def on_segment_finalized(self, segment):
        # Non-blocking enqueue
        self.segment_queue.put(segment)

    def _worker(self):
        while True:
            segment = self.segment_queue.get()
            # Async-like processing in background thread
            self.db.insert(segment)
            self.segment_queue.task_done()
```

---

### Running the Demo

See the complete working example in `examples/streaming/callback_demo.py`:

```bash
# Basic demo with sample transcript
uv run python examples/streaming/callback_demo.py

# With custom audio and prosody enrichment
uv run python examples/streaming/callback_demo.py \
    --audio input_audio/conversation.wav \
    --enable-prosody

# Verbose mode (show full audio_state)
uv run python examples/streaming/callback_demo.py \
    --audio input_audio/conversation.wav \
    --enable-prosody \
    --verbose
```

---

### Async Callback Support (Future: v2.0.0)

Async callback support is planned for v2.0.0 to enable non-blocking downstream processing:

```python
import asyncio
from typing import Protocol

class AsyncStreamCallbacks(Protocol):
    """Async variant for non-blocking callbacks (v2.0.0+)."""

    async def on_segment_finalized(self, segment: StreamSegment) -> None: ...
    async def on_semantic_update(self, payload: SemanticUpdatePayload) -> None: ...
    async def on_error(self, error: StreamingError) -> None: ...

class AsyncProcessor:
    async def on_segment_finalized(self, segment):
        # Non-blocking database insert
        await self.db.insert(segment)
        # Non-blocking WebSocket broadcast
        await self.ws_manager.broadcast(segment)

# Async session wrapper (v2.0.0+)
async with AsyncStreamingSession(config, AsyncProcessor()) as session:
    async for chunk in audio_stream:
        await session.ingest_chunk(chunk)
```

---

## WebSocket Protocol (v2.0.0)

The service owns one [ASR runtime](WEBSOCKET_REAL_ASR_CONTRACT.md) and one `StreamingSessionRegistry` per application. The registry is started and stopped by FastAPI lifespan. Each session owns a controller, frame residual, utterance state, event sequence and delivered replay ledger. A connection owns one bounded writer for the duration of an attachment.

```text
REST reservation or direct START_SESSION
  -> single live attachment
  -> PCM framing and incremental ASR
  -> ordered event queue
  -> one WebSocket writer
  -> successful deliveries recorded in the session ledger
```

A disconnect stops the writer and releases admission. The session keeps its ASR state until reattachment, explicit close, capacity exhaustion or expiry. An epoch check prevents delayed teardown from releasing a new owner. The server cannot resume after process restart.

The [streaming API reference](STREAMING_API.md) describes every request, error, response and configuration option. Run the [Python client](../examples/streaming/websocket_client_demo.py) for direct streaming or the [JavaScript demo](../examples/streaming/resume_session.mjs) to reserve, disconnect and resume.

## Performance Characteristics

### Latency Targets

| Operation | Target (P50) | Target (P95) | Current (v1.8) |
|-----------|--------------|--------------|----------------|
| Chunk ingestion | < 1ms | < 5ms | ~0.5ms |
| Prosody extraction | < 10ms | < 30ms | ~15ms |
| Emotion extraction | < 100ms | < 200ms | ~150ms |
| Full enrichment | < 120ms | < 250ms | ~170ms |
| Semantic annotation | < 20ms | < 50ms | ~25ms |
| End-to-end (with enrichment) | < 150ms | < 300ms | ~200ms |

### Memory Usage

| Component | Per-Session | Notes |
|-----------|-------------|-------|
| StreamingSession | ~10 KB | Base state machine |
| StreamingEnrichmentSession | ~50 MB | Audio extractor + models |
| LiveSemanticSession | ~5 KB + context | Context window scales with turns |
| Emotion model (loaded) | ~2 GB | Shared across sessions |

### Throughput

| Metric | Target | Current (v1.8) |
|--------|--------|----------------|
| Concurrent sessions (GPU) | > 10 | ~8 |
| Concurrent sessions (CPU) | > 3 | ~3 |
| Chunks per second per session | > 10 | ~20 |
| Audio real-time factor | < 0.3x | ~0.25x |

### Scaling Recommendations

**Horizontal Scaling:**
- One session per audio stream
- Use message queue (Redis Streams, Kafka) for distribution
- Stateless design enables load balancing

**Vertical Scaling:**
- GPU-accelerated ASR and emotion (CUDA)
- CPU-only prosody extraction
- Separate GPU instances for high-throughput LLM

**Memory Management:**
- Use `context_window_turns` to bound context memory
- Call `session.reset()` between streams for same audio file
- Lazy model loading reduces cold start memory

---

## Examples

### Example 1: Basic Streaming

```python
"""Minimal streaming example without enrichment."""

from transcription.streaming import (
    StreamChunk,
    StreamConfig,
    StreamingSession,
    StreamEventType,
)

# Simulate ASR output chunks
chunks: list[StreamChunk] = [
    {"start": 0.0, "end": 1.5, "text": "Hello", "speaker_id": "spk_0"},
    {"start": 1.5, "end": 3.0, "text": "world", "speaker_id": "spk_0"},
    {"start": 4.5, "end": 6.0, "text": "How are you?", "speaker_id": "spk_1"},
]

# Initialize session
session = StreamingSession(StreamConfig(max_gap_sec=1.0))

# Process chunks
for chunk in chunks:
    events = session.ingest_chunk(chunk)
    for event in events:
        if event.type == StreamEventType.PARTIAL_SEGMENT:
            print(f"[PARTIAL] {event.segment.speaker_id}: {event.segment.text}")
        elif event.type == StreamEventType.FINAL_SEGMENT:
            print(f"[FINAL] {event.segment.speaker_id}: {event.segment.text}")

# Finalize
for event in session.end_of_stream():
    print(f"[FINAL] {event.segment.speaker_id}: {event.segment.text}")
```

Output:
```
[PARTIAL] spk_0: Hello
[PARTIAL] spk_0: Hello world
[FINAL] spk_0: Hello world
[PARTIAL] spk_1: How are you?
[FINAL] spk_1: How are you?
```

### Example 2: Streaming with Audio Enrichment

```python
"""Streaming with real-time prosody and emotion extraction."""

from pathlib import Path
from transcription.streaming_enrich import (
    StreamingEnrichmentSession,
    StreamingEnrichmentConfig,
)
from transcription.streaming import StreamConfig, StreamEventType

# Configuration
config = StreamingEnrichmentConfig(
    base_config=StreamConfig(max_gap_sec=1.0),
    enable_prosody=True,
    enable_emotion=True,
)

# Initialize with audio file
wav_path = Path("conversation.wav")
session = StreamingEnrichmentSession(wav_path, config)

# Simulate chunks from ASR
chunks = [
    {"start": 0.0, "end": 2.5, "text": "This is exciting!", "speaker_id": "spk_0"},
    {"start": 3.0, "end": 5.0, "text": "I agree completely.", "speaker_id": "spk_1"},
]

for chunk in chunks:
    events = session.ingest_chunk(chunk)
    for event in events:
        if event.type == StreamEventType.FINAL_SEGMENT:
            seg = event.segment
            audio = seg.audio_state or {}

            print(f"\n[FINAL] {seg.speaker_id}: {seg.text}")
            print(f"  Rendering: {audio.get('rendering', 'N/A')}")

            if prosody := audio.get("prosody"):
                print(f"  Pitch: {prosody.get('pitch', {}).get('level', 'N/A')}")
                print(f"  Energy: {prosody.get('energy', {}).get('level', 'N/A')}")

            if emotion := audio.get("emotion"):
                print(f"  Valence: {emotion.get('valence', {}).get('level', 'N/A')}")

# Finalize and get stats
for event in session.end_of_stream():
    seg = event.segment
    print(f"\n[FINAL] {seg.speaker_id}: {seg.text}")

stats = session.get_stats()
print(f"\n--- Stats ---")
print(f"Chunks: {stats['chunk_count']}")
print(f"Segments: {stats['segment_count']}")
print(f"Errors: {stats['enrichment_errors']}")
```

### Example 3: Live Semantic Annotation

```python
"""Turn-aware semantic annotation for action item detection."""

from transcription.streaming_semantic import (
    LiveSemanticSession,
    LiveSemanticsConfig,
)
from transcription.streaming import StreamChunk, StreamEventType

# Configuration
config = LiveSemanticsConfig(
    turn_gap_sec=2.0,
    context_window_turns=10,
    enable_action_detection=True,
)

session = LiveSemanticSession(config)

# Conversation chunks
chunks: list[StreamChunk] = [
    {"start": 0.0, "end": 3.0, "text": "Can you review the proposal?", "speaker_id": "spk_0"},
    {"start": 3.5, "end": 5.0, "text": "Sure, I'll do it by Friday.", "speaker_id": "spk_1"},
    {"start": 8.0, "end": 11.0, "text": "Great, also schedule a follow-up meeting.", "speaker_id": "spk_0"},
]

action_items = []

for chunk in chunks:
    events = session.ingest_chunk(chunk)

    for event in events:
        if event.type == StreamEventType.SEMANTIC_UPDATE:
            payload = event.semantic
            print(f"\nTurn: {payload.turn.speaker_id}: {payload.turn.text}")
            print(f"  Keywords: {payload.keywords}")
            print(f"  Questions: {payload.question_count}")

            if payload.actions:
                for action in payload.actions:
                    action_items.append({
                        "speaker": payload.turn.speaker_id,
                        "action": action,
                        "timestamp": payload.turn.start,
                    })
                    print(f"  ACTION: {action}")

# Finalize
for event in session.end_of_stream():
    if event.type == StreamEventType.SEMANTIC_UPDATE:
        for action in event.semantic.actions:
            action_items.append({
                "speaker": event.semantic.turn.speaker_id,
                "action": action,
            })

# Get LLM-ready context
llm_context = session.render_context_for_llm()
print(f"\n--- LLM Context ---\n{llm_context}")
print(f"\n--- Action Items ---")
for item in action_items:
    print(f"  - {item}")
```

### Example 4: Full Pipeline Integration

```python
"""Complete streaming pipeline with all layers."""

from pathlib import Path
from transcription.streaming import StreamConfig, StreamChunk, StreamEventType
from transcription.streaming_enrich import (
    StreamingEnrichmentSession,
    StreamingEnrichmentConfig,
)
from transcription.streaming_semantic import (
    LiveSemanticSession,
    LiveSemanticsConfig,
)

class StreamingPipeline:
    """Unified streaming pipeline combining enrichment and semantics."""

    def __init__(self, wav_path: Path):
        # Enrichment layer
        self.enrich_session = StreamingEnrichmentSession(
            wav_path,
            StreamingEnrichmentConfig(
                base_config=StreamConfig(max_gap_sec=1.0),
                enable_prosody=True,
                enable_emotion=True,
            )
        )

        # Semantic layer
        self.semantic_session = LiveSemanticSession(
            LiveSemanticsConfig(
                turn_gap_sec=2.0,
                context_window_turns=15,
            )
        )

        self.finalized_segments = []
        self.semantic_updates = []

    def process_chunk(self, chunk: StreamChunk) -> dict:
        """Process a single chunk through all layers."""
        result = {"partial": None, "finalized": [], "semantic": []}

        # Layer 1: Enrichment
        enrich_events = self.enrich_session.ingest_chunk(chunk)

        for event in enrich_events:
            if event.type == StreamEventType.PARTIAL_SEGMENT:
                result["partial"] = event.segment

            elif event.type == StreamEventType.FINAL_SEGMENT:
                self.finalized_segments.append(event.segment)
                result["finalized"].append(event.segment)

                # Layer 2: Semantic (process finalized segments)
                semantic_events = self.semantic_session.ingest_chunk(chunk)
                for sem_event in semantic_events:
                    if sem_event.type == StreamEventType.SEMANTIC_UPDATE:
                        self.semantic_updates.append(sem_event.semantic)
                        result["semantic"].append(sem_event.semantic)

        return result

    def finalize(self) -> dict:
        """End stream and get final results."""
        result = {"finalized": [], "semantic": []}

        # Finalize enrichment
        for event in self.enrich_session.end_of_stream():
            self.finalized_segments.append(event.segment)
            result["finalized"].append(event.segment)

        # Finalize semantics
        for event in self.semantic_session.end_of_stream():
            if event.type == StreamEventType.SEMANTIC_UPDATE:
                self.semantic_updates.append(event.semantic)
                result["semantic"].append(event.semantic)

        return result

    def get_summary(self) -> dict:
        """Get pipeline summary."""
        return {
            "segments": len(self.finalized_segments),
            "semantic_updates": len(self.semantic_updates),
            "enrich_stats": self.enrich_session.get_stats(),
            "context_window": self.semantic_session.get_context_window(),
        }

# Usage
pipeline = StreamingPipeline(Path("meeting.wav"))

for chunk in stream_of_chunks:
    result = pipeline.process_chunk(chunk)

    if result["partial"]:
        update_live_display(result["partial"].text)

    for segment in result["finalized"]:
        persist_segment(segment)

    for semantic in result["semantic"]:
        if semantic.risk_tags:
            trigger_alert(semantic)

final = pipeline.finalize()
summary = pipeline.get_summary()
```

---

## Integration Patterns

### Pattern 1: Streaming + LLM Routing

Route finalized segments to different LLM workflows based on intent.

```python
from enum import Enum
from transcription.streaming import StreamingSession, StreamEventType
from transcription.semantic import KeywordSemanticAnnotator

class WorkflowType(Enum):
    QUESTION = "question"
    ACTION_ITEM = "action"
    ESCALATION = "escalation"
    GENERAL = "general"

def route_segment(segment, annotator) -> WorkflowType:
    """Classify segment intent for routing."""
    # Quick keyword-based classification
    text_lower = segment.text.lower()

    if "?" in segment.text:
        return WorkflowType.QUESTION
    if any(kw in text_lower for kw in ["will do", "i'll", "by friday"]):
        return WorkflowType.ACTION_ITEM
    if any(kw in text_lower for kw in ["escalate", "manager", "unacceptable"]):
        return WorkflowType.ESCALATION
    return WorkflowType.GENERAL

# Process and route
session = StreamingSession()
annotator = KeywordSemanticAnnotator()
workflow_queues = {wf: [] for wf in WorkflowType}

for chunk in chunks:
    for event in session.ingest_chunk(chunk):
        if event.type == StreamEventType.FINAL_SEGMENT:
            workflow = route_segment(event.segment, annotator)
            workflow_queues[workflow].append(event.segment)

            if workflow == WorkflowType.ESCALATION:
                trigger_immediate_review(event.segment)
```

### Pattern 2: Progressive Context Building

Build rolling context for incremental LLM summarization.

```python
from collections import deque
from transcription.streaming import StreamingSession, StreamEventType

class ContextWindow:
    def __init__(self, max_turns: int = 10, max_age_sec: float = 120.0):
        self.max_turns = max_turns
        self.max_age_sec = max_age_sec
        self.turns = deque(maxlen=max_turns)

    def add(self, segment):
        self.turns.append(segment)
        self._prune_old()

    def _prune_old(self):
        if not self.turns:
            return
        cutoff = self.turns[-1].end - self.max_age_sec
        while self.turns and self.turns[0].end < cutoff:
            self.turns.popleft()

    def render_for_llm(self) -> str:
        lines = ["Recent conversation:"]
        for seg in self.turns:
            speaker = seg.speaker_id or "Unknown"
            lines.append(f"[{seg.start:.1f}s] {speaker}: {seg.text}")
        return "\n".join(lines)

# Usage
context = ContextWindow(max_turns=15, max_age_sec=180.0)
session = StreamingSession()

for chunk in chunks:
    for event in session.ingest_chunk(chunk):
        if event.type == StreamEventType.FINAL_SEGMENT:
            context.add(event.segment)

            # Trigger summary every 5 segments
            if len(context.turns) % 5 == 0:
                llm_prompt = f"{context.render_for_llm()}\n\nSummarize:"
                # summary = call_llm(llm_prompt)
```

### Pattern 3: Real-Time Metrics

Track streaming performance metrics.

```python
import time
from dataclasses import dataclass, field

@dataclass
class StreamMetrics:
    chunks_ingested: int = 0
    segments_finalized: int = 0
    segments_partial: int = 0
    semantic_updates: int = 0
    errors: int = 0
    start_time: float = field(default_factory=time.time)

    def record_event(self, event_type: str):
        if event_type == "partial":
            self.segments_partial += 1
        elif event_type == "finalized":
            self.segments_finalized += 1
        elif event_type == "semantic":
            self.semantic_updates += 1
        elif event_type == "error":
            self.errors += 1
        self.chunks_ingested += 1

    def report(self) -> dict:
        elapsed = time.time() - self.start_time
        return {
            "elapsed_sec": round(elapsed, 2),
            "chunks_per_sec": round(self.chunks_ingested / max(elapsed, 0.001), 2),
            "segments_finalized": self.segments_finalized,
            "error_rate": round(self.errors / max(self.chunks_ingested, 1), 4),
        }

# Usage with session
metrics = StreamMetrics()
session = StreamingSession()

for chunk in chunks:
    try:
        events = session.ingest_chunk(chunk)
        for event in events:
            if event.type == StreamEventType.FINAL_SEGMENT:
                metrics.record_event("finalized")
            else:
                metrics.record_event("partial")
    except Exception as e:
        metrics.record_event("error")
        logger.error(f"Stream error: {e}")

print(metrics.report())
```

---

## Monitoring and Metrics

### Key Metrics to Track

| Metric | Description | Alert Threshold |
|--------|-------------|-----------------|
| `stream.chunk_rate` | Chunks ingested per second | < 5/s (stalled) |
| `stream.latency_p95` | End-to-end latency (P95) | > 500ms |
| `stream.error_rate` | Errors per chunk | > 1% |
| `stream.context_size` | Context window turns | > 50 (memory) |
| `enrichment.duration_ms` | Enrichment time per segment | > 300ms |
| `semantic.turn_rate` | Turns finalized per minute | N/A (informational) |

### Prometheus Metrics Example

```python
from prometheus_client import Counter, Histogram, Gauge

# Counters
chunks_total = Counter('stream_chunks_total', 'Total chunks ingested')
segments_total = Counter('stream_segments_total', 'Total segments finalized',
                         ['type'])  # partial, finalized
errors_total = Counter('stream_errors_total', 'Total stream errors',
                       ['error_type'])

# Histograms
latency_histogram = Histogram(
    'stream_latency_seconds',
    'End-to-end latency',
    buckets=[0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
)
enrichment_histogram = Histogram(
    'enrichment_duration_seconds',
    'Enrichment processing time',
    buckets=[0.01, 0.05, 0.1, 0.2, 0.5]
)

# Gauges
active_sessions = Gauge('stream_active_sessions', 'Number of active sessions')
context_window_size = Gauge('stream_context_window_size', 'Context window size')

# Usage in session
class InstrumentedSession:
    def ingest_chunk(self, chunk):
        chunks_total.inc()
        start = time.time()

        try:
            events = self._session.ingest_chunk(chunk)
            for event in events:
                segments_total.labels(type=event.type.value).inc()
            latency_histogram.observe(time.time() - start)
            return events
        except Exception as e:
            errors_total.labels(error_type=type(e).__name__).inc()
            raise
```

### Logging Configuration

```python
import logging

# Configure streaming logger
logging.getLogger("transcription.streaming").setLevel(logging.INFO)
logging.getLogger("transcription.streaming_enrich").setLevel(logging.DEBUG)
logging.getLogger("transcription.streaming_semantic").setLevel(logging.INFO)

# Structured logging format
handler = logging.StreamHandler()
handler.setFormatter(logging.Formatter(
    '%(asctime)s %(levelname)s [%(name)s] %(message)s'
))
```

---

## Event Envelope Specification (v2.0.0)

### Event envelope structure

The [wire reference](STREAMING_API.md#event-envelope-specification) shows a complete example. Use the [packaged JSON schema](../transcription/schemas/stream_event.schema.json) to validate events. The broader [extension event catalog](EVENT_ENVELOPE_SPEC.md) includes direct Python features outside the mounted service.

### ID contracts

- `stream_id` identifies a logical session, including all its attachments.
- `attachment_epoch` increases on each successful claim.
- `event_id` orders events in one logical session. Replayed events retain their original IDs.
- `segment_id` links the changing partial text to one immutable final transcript.
- `revision` increases on replacement. Use the half-open sample range for timing.

### Event types specification

The mounted route emits `SESSION_STARTED`, `PARTIAL`, `FINALIZED`, `PONG`, `ERROR` and `SESSION_ENDED`. The live speaker label is null. `/stream/config` is the runtime capability declaration.

### Ordering guarantees

Zero or more partial revisions precede each final. Replace hypotheses by segment ID. Finalized segments remain immutable. An explicit end emits remaining finalized revisions before `SESSION_ENDED`. A terminal error may prevent clean end. A reconnect can deliver earlier missed revisions before its new `SESSION_STARTED` control. The cursor is the highest event accepted on the logical stream.

### Backpressure contract

The [transport controller](WEBSOCKET_TRANSPORT_CONTRACT.md) bounds pending messages and bytes. It may coalesce a partial, pause reads, or close with a typed failure on durable overflow. Every successful write advances the delivered cursor. Eligible delivered events enter the ledger. A missed first write of a final revision stays in a separate bounded backlog until a new writer can attempt delivery.

### Resume contract

The [resume protocol](STREAMING_API.md#resume-protocol) carries the current token, session ID and accepted cursor. An arriving writer sends eligible replay, then any outstanding first deliveries, then a credential-bearing acknowledgement. The reference client has one reader and independent control futures. Cancellation of a ping leaves the reader and public stream intact. Client PCM awaiting confirmation is bounded and replayed only above the server's audio cursor.

### Security posture

The server stores a digest of the current opaque token. Each successful attachment rotates it. No token appears in the WebSocket URL, replay or public client callbacks. REST status and close require the current bearer. Requests need transport encryption, access control and rate limiting at the deployment boundary. Anonymous callers can otherwise create reservations.

### JSON schema reference

The service includes `schema_version` in the envelope. [Wire integration tests](../tests/test_streaming_reconnect.py) validate actual messages against the schema installed with the wheel.

## Incremental Diarization (v2.0.0)

The following hook is for direct Python experimentation with `WebSocketStreamingSession`. It produces separate intervals without a proven join to finalized transcript text. The mounted `/stream` route rejects `enable_diarization=true` before audio processing. Use batch diarization for an attributed transcript. No live diarization spool is created, retained or replayed by the service.

### Overview

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    INCREMENTAL DIARIZATION FLOW                          │
└─────────────────────────────────────────────────────────────────────────┘

 Audio           WebSocket              Diarization           Speaker
 Chunks          Session                Hook                  Assignments
   │                │                      │                      │
   │  AUDIO_CHUNK   │                      │                      │
   │───────────────▶│                      │                      │
   │                │                      │                      │
   │                │  accumulate audio    │                      │
   │                │──────┐               │                      │
   │                │      │               │                      │
   │                │◀─────┘               │                      │
   │                │                      │                      │
   │                │ (interval reached)   │                      │
   │                │  audio_buffer        │                      │
   │                │─────────────────────▶│                      │
   │                │                      │                      │
   │                │                      │  run diarization     │
   │                │                      │───────┐              │
   │                │                      │       │              │
   │                │                      │◀──────┘              │
   │                │                      │                      │
   │                │  speaker_assignments │                      │
   │                │◀─────────────────────│                      │
   │                │                      │                      │
   │                │  DIARIZATION_UPDATE  │                      │
   │◀───────────────│                      │                      │
   │                │                      │                      │
```

### Hook Architecture

Diarization hooks implement the `DiarizationHookProtocol`:

```python
from collections.abc import Awaitable

class DiarizationHookProtocol(Protocol):
    """Protocol for incremental diarization hooks."""

    def __call__(
        self,
        audio_buffer: bytes,
        sample_rate: int,
    ) -> Awaitable[list[SpeakerAssignment]]:
        """
        Run diarization on accumulated audio.

        Args:
            audio_buffer: Raw audio bytes (PCM format).
            sample_rate: Audio sample rate in Hz.

        Returns:
            List of SpeakerAssignment objects covering the audio duration.
        """
        ...
```

### Available Hooks

The `streaming_diarization` module provides three hook implementations:

#### 1. PyAnnoteIncrementalDiarizer (Production)

Full-featured diarization using pyannote.audio. Re-runs diarization on accumulated audio at each interval.

```python
from transcription.streaming_diarization import create_pyannote_hook

# Create hook with GPU acceleration
hook = create_pyannote_hook(
    device="cuda",
    min_speakers=2,
    max_speakers=4,
    min_audio_duration_sec=5.0,
)
```

**Requirements:**
- Install with: `uv sync --extra diarization`
- Set `HF_TOKEN` environment variable
- Accept pyannote model license

**Configuration:**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `device` | "auto" | Inference device ("cuda", "cpu", "auto") |
| `min_speakers` | None | Minimum expected speakers |
| `max_speakers` | None | Maximum expected speakers |
| `min_audio_duration_sec` | 5.0 | Minimum audio before running |
| `use_sliding_window` | False | Only process recent audio window |
| `window_duration_sec` | 60.0 | Sliding window duration |

#### 2. EnergyVADDiarizer (Lightweight)

Simple energy-based voice activity detection. Detects speech regions but does not identify speakers (all assigned to spk_0).

```python
from transcription.streaming_diarization import create_energy_vad_hook

hook = create_energy_vad_hook(
    energy_threshold=0.01,
    min_speech_duration_sec=0.3,
)
```

Use cases:
- Testing without pyannote dependency
- Single-speaker scenarios
- Very low-latency requirements

#### 3. MockDiarizationHook (Testing)

Generates deterministic alternating speaker assignments for testing.

```python
from transcription.streaming_diarization import create_mock_hook

hook = create_mock_hook(
    segment_duration=3.0,  # Alternates every 3 seconds
    num_speakers=2,
    latency_ms=50.0,       # Simulated processing time
)
```

### Integration with WebSocketStreamingSession

```python
from transcription.streaming_ws import (
    WebSocketStreamingSession,
    WebSocketSessionConfig,
    ServerMessageType,
)
from transcription.streaming_diarization import create_pyannote_hook

# Create diarization hook
diarization_hook = create_pyannote_hook(device="cuda")

# Configure session with diarization enabled
config = WebSocketSessionConfig(
    enable_diarization=True,
    diarization_interval_sec=30.0,  # Update every 30 seconds
)

# Create session with hook
session = WebSocketStreamingSession(
    config=config,
    diarization_hook=diarization_hook,
)

# Start session
await session.start()

# Process audio chunks
audio_data = get_audio_chunk()
events = await session.process_audio_chunk(audio_data, sequence=1)

# Handle diarization updates
for event in events:
    if event.type == ServerMessageType.DIARIZATION_UPDATE:
        payload = event.payload
        print(f"Detected {payload['num_speakers']} speakers")
        for assignment in payload['assignments']:
            print(f"  [{assignment['start']:.1f}s - {assignment['end']:.1f}s] "
                  f"{assignment['speaker_id']}")

# Get current speaker assignments at any time
assignments = session.get_speaker_assignments()

# End session (triggers final diarization)
final_events = await session.end()
```

### Update Behavior

Diarization updates are triggered when:

1. **Interval reached:** New audio exceeds `diarization_interval_sec` since last update
2. **Session end:** Final diarization always runs on `session.end()`

Updates are only emitted when speaker assignments change meaningfully:
- Different number of assignments
- Different speaker IDs
- Timestamp changes > 0.1 seconds

### Graceful Degradation

The diarization hook follows the codebase invariant "Callbacks never crash pipeline":

- Hook exceptions are caught and logged
- No DIARIZATION_UPDATE is emitted on failure
- Pipeline continues with transcription unaffected
- Missing pyannote dependency → graceful skip with warning

### Performance Characteristics

| Hook Type | Latency (P50) | Memory | Notes |
|-----------|---------------|--------|-------|
| PyAnnote (GPU) | ~2s per 30s audio | ~2 GB | Full re-diarization |
| PyAnnote (CPU) | ~8s per 30s audio | ~1 GB | Slower but functional |
| EnergyVAD | <10ms | <1 MB | No speaker identification |
| Mock | <1ms | <1 KB | Testing only |

### Sliding Window Mode

For long streams, sliding window mode processes only recent audio to bound memory and latency:

```python
hook = create_pyannote_hook(
    use_sliding_window=True,
    window_duration_sec=60.0,  # Only process last 60 seconds
)
```

Note: Sliding window mode adjusts timestamps to absolute audio time (adds offset).

---

## Related Documentation

- [ROADMAP.md](/ROADMAP.md) - v1.9.0 and v2.0.0 streaming features
- [API_QUICK_REFERENCE.md](API_QUICK_REFERENCE.md) - Public API summary
- [LLM_PROMPT_PATTERNS.md](LLM_PROMPT_PATTERNS.md) - LLM integration patterns
- [CONFIGURATION.md](CONFIGURATION.md) - Configuration management
- [PERFORMANCE.md](PERFORMANCE.md) - Performance benchmarks

---

## Changelog

| Version | Changes |
|---------|---------|
| v1.7.0 | Initial streaming enrichment and live semantics |
| v1.8.0 | Word-level alignment support in segments |
| v1.9.0 | Event callback API with StreamCallbacks protocol, StreamingError dataclass, invoke_callback_safely helper |
| v2.0.0 | WebSocket protocol, LLM-backed semantics, async callbacks (planned) |
| v2.0.0 (#133) | Event Envelope Specification: ID contracts, ordering guarantees, backpressure contract, resume protocol, security posture |
| v2.0.0 (#86) | Incremental diarization hooks: PyAnnoteIncrementalDiarizer, EnergyVADDiarizer, MockDiarizationHook, DIARIZATION_UPDATE event type |
