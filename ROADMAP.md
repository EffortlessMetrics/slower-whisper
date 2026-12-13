# slower-whisper roadmap

**Current status** — `main` is an unreleased v2 candidate. Release recovery is tracked in [#620](https://github.com/EffortlessMetrics/slower-whisper/issues/620). The version in project metadata identifies the code under test. Qualification and publication are separate steps.

## Quick Status

| Track | Status | Next Action |
|-------|--------|-------------|
| Release recovery | Open | #620 |
| Persistent speaker identity | Open | #647 |
| Benchmark evidence | ✅ Complete | — |
| Dataset coverage | ✅ Complete | — |

[Release qualification](docs/releases/RECOVERY.md) tracks the checks for [#620](https://github.com/EffortlessMetrics/slower-whisper/issues/620). [#647](https://github.com/EffortlessMetrics/slower-whisper/issues/647) needs consented cross-session measurements before stable use.

The completed tracks cover [benchmark receipts](docs/BENCHMARKS.md#output-format) and [dataset support](docs/BENCHMARKS.md#supported-datasets). Quality claims still need results on a named corpus. See the [candidate review](docs/releases/CANDIDATES.md) for the chosen implementations and deferred proposals.

## Candidate scope

- **Batch transcription** covers files, bytes, directories, the CLI and complete REST uploads. Verify [installed profiles](docs/INSTALLED_PRODUCT.md) before relying on optional features. The [migration wrapper](docs/FASTER_WHISPER_MIGRATION.md) implements a documented subset.
- **Live WebSocket** covers mono 16 kHz PCM S16LE, revision replacement, immutable finals, bounded delivery and process-local reconnect. Use the [wire reference](docs/STREAMING_API.md) and the service's `/stream/config`.
- **Deferred live features** include speaker attribution, prosody, emotion, semantics and cross-process resume. File-based analysis and direct Python experiments have their own interfaces.
- **Experimental batch SSE** is deprecated. It emits results after the uploaded file has been processed.
- **Release work** must identify the candidate commit, qualify the wheel and source archive, and pass the same distribution bytes through container checks and publication. A source checkout or green smoke test alone cannot establish release readiness.

Performance and model-quality measurements depend on the corpus, model, device, software stack and operation. See [benchmarks](docs/BENCHMARKS.md) and the [performance guide](docs/PERFORMANCE.md). Dataset expansion and quality targets remain open work.

## Execution Standards

**Quality bar:** Every PR must pass `./scripts/ci-local.sh` with receipts pasted.

### Definition of Done

- **Code** — merged with tests passing
- **Artifacts** — outputs exist (schemas, baselines, receipts)
- **Validation** — `./scripts/ci-local.sh` proves it works
- **Scope** — explicit boundaries documented

### Local Gate (CI may be off)

```bash
./scripts/ci-local.sh        # full gate
./scripts/ci-local.sh fast   # quick check
nix-clean flake check        # Nix checks
```

---

## Later: v3.0 (2027+)

| Feature | Issue | Notes |
|---------|-------|-------|
| Intent detection (prosody + text fusion) | [#60](https://github.com/EffortlessMetrics/slower-whisper/issues/60) | Multimodal intent from acoustic + text signals |
| Clinical speech domain pack | [#61](https://github.com/EffortlessMetrics/slower-whisper/issues/61) | Healthcare-specific models and vocabulary |
| Acoustic scene analysis | [#62](https://github.com/EffortlessMetrics/slower-whisper/issues/62) | Environment and noise classification |
| Discourse structure analysis | [#65](https://github.com/EffortlessMetrics/slower-whisper/issues/65) | Conversation structure beyond turns |
| Domain pack plugin architecture | — | Pluggable vertical packs |

---

## How We Execute

### Issues

Every issue needs:
- **Problem** — what's broken or missing
- **DoD** — testable acceptance criteria
- **Files touched** — help reviewers orient
- **Validation** — commands to verify

### PRs

- Keep PRs coherent; stacking is fine
- Include "review map" when > 5 files
- Paste receipts in PR body

### Quality Gate

```bash
./scripts/ci-local.sh        # full gate
./scripts/ci-local.sh fast   # quick check
nix-clean flake check        # Nix checks
```

---

## Links

| Document | Purpose |
|----------|---------|
| [CHANGELOG.md](CHANGELOG.md) | Release history |
| [VISION.md](VISION.md) | Strategic positioning |
| [CLAUDE.md](CLAUDE.md) | Repo guide + invariants |
| [docs/STREAMING_ARCHITECTURE.md](docs/STREAMING_ARCHITECTURE.md) | Streaming model |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Contribution guide |
| [GitHub Issues](https://github.com/EffortlessMetrics/slower-whisper/issues) | Bug reports + features |


## Historical design notes

These early design drafts describe proposals. For current behavior use the candidate scope and linked contracts above. In particular, session identifiers now survive a socket and the service supports an explicitly limited subset of the component event catalog.

<details>
<summary><strong>Design Notes: Receipt Contract Specification</strong></summary>

Every transcript and benchmark artifact includes `meta.receipt`:

```json
{
  "meta": {
    "receipt": {
      "tool_version": "1.9.2",
      "schema_version": 2,
      "model": "large-v3",
      "device": "cuda",
      "compute_type": "float16",
      "config_hash": "sha256:abc123...",
      "run_id": "run-20260108-123456-xyz",
      "created_at": "2026-01-08T12:00:00Z",
      "git_commit": "abc1234"
    }
  }
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `tool_version` | string | yes | Package version (from metadata) |
| `schema_version` | int | yes | JSON schema version |
| `model` | string | yes | Whisper model name |
| `device` | string | yes | Resolved device (cuda/cpu) |
| `compute_type` | string | yes | Resolved compute type |
| `config_hash` | string | yes | SHA256 of serialized config |
| `run_id` | string | yes | Unique run identifier (`run-{YYYYMMDD}-{HHMMSS}-{random6}`) |
| `created_at` | string | yes | ISO 8601 timestamp (UTC) |
| `git_commit` | string | no | Git HEAD when run from checkout |

</details>

<details>
<summary><strong>Design Notes: Dataset Manifest Contract</strong></summary>

#### Manifest File Location

`benchmarks/datasets/<track>/<dataset>/manifest.json`

#### Required Fields

```json
{
  "schema_version": 1,
  "id": "librispeech-test-clean",
  "track": "asr",
  "split": "test",
  "samples": [
    {
      "id": "sample-001",
      "audio": "audio/sample-001.wav",
      "sha256": "abc123...",
      "duration_s": 12.5,
      "language": "en",
      "reference_transcript": "the quick brown fox",
      "license": "CC-BY-4.0",
      "source": "librispeech"
    }
  ],
  "meta": {
    "created_at": "2026-01-07T12:00:00Z",
    "total_duration_s": 3600,
    "sample_count": 100
  }
}
```

#### Field Definitions

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Unique dataset identifier |
| `track` | string | yes | Benchmark track (asr, diarization, streaming) |
| `split` | string | yes | Dataset split (train, dev, test, smoke) |
| `samples[].audio` | string | yes | Relative path or URL to audio |
| `samples[].sha256` | string | yes | SHA256 hash of audio file |
| `samples[].reference_transcript` | string | ASR | Ground truth text (ASR track) |
| `samples[].reference_rttm` | string | Diarization | Path to RTTM file (diarization track) |
| `license` | string | yes | License identifier |
| `source` | string | yes | Data provenance |

#### Staging Policy

- **Smoke sets:** Committed to repo (small, fast, always available)
- **Full sets:** Downloaded via script with hash verification
- **Invalid provenance:** Explicitly rejected (no unverified datasets)

</details>

<details>
<summary><strong>Design Notes: Benchmark Results & Baselines</strong></summary>

#### Result File Location

`benchmarks/results/<track>/<dataset>-<run_id>.json`

#### Required Schema

```json
{
  "schema_version": 1,
  "track": "asr",
  "dataset": "librispeech-test-clean",
  "created_at": "2026-01-07T12:00:00Z",
  "run_id": "run-20260107-143022-xyz",
  "metrics": {
    "wer": {"value": 0.045, "unit": "ratio"},
    "cer": {"value": 0.012, "unit": "ratio"},
    "rtf": {"value": 0.15, "unit": "ratio"}
  },
  "receipt": {
    "tool_version": "1.9.2",
    "model": "large-v3",
    "device": "cuda",
    "compute_type": "float16",
    "config_hash": "sha256:abc123...",
    "git_commit": "abc1234",
    "dataset_manifest_sha256": "def456..."
  },
  "valid": true,
  "samples": []
}
```

#### Track-Specific Required Metrics

| Track | Required Metrics |
|-------|------------------|
| ASR | `wer`, `cer` |
| Diarization | `der`, `jer`, `speaker_count_accuracy` |
| Streaming | `p50_ms`, `p95_ms`, `p99_ms`, `first_token_ms`, `rtf` |

#### Baseline File Format

Location: `benchmarks/baselines/<track>/<dataset>.json`

```json
{
  "schema_version": 1,
  "track": "asr",
  "dataset": "librispeech-test-clean",
  "created_at": "2026-01-07T12:00:00Z",
  "metrics": {
    "wer": {"value": 0.045, "unit": "ratio", "threshold": 0.05},
    "cer": {"value": 0.012, "unit": "ratio", "threshold": null}
  },
  "receipt": {
    "tool_version": "1.9.2",
    "model": "large-v3",
    "device": "cuda",
    "compute_type": "float16"
  }
}
```

#### Regression Policy

```
regression = (current_value - baseline_value) / baseline_value
fail_if: regression > threshold_percent (default: 10%)
```

</details>

<details>
<summary><strong>Design Notes: Event Envelope Specification</strong></summary>

#### Event Envelope (v2 Stable Contract)

All streaming events share this envelope:

```json
{
  "event_id": 42,
  "stream_id": "str-abc123",
  "segment_id": "seg-007",
  "type": "FINALIZED",
  "ts_server": "2026-01-07T12:00:00.123Z",
  "ts_audio_start": 10.5,
  "ts_audio_end": 14.2,
  "payload": { /* type-specific */ }
}
```

#### ID Contracts

| ID | Format | Scope | Guarantees |
|----|--------|-------|------------|
| `stream_id` | `str-{uuid4}` | per connection | Unique across all streams |
| `event_id` | monotonic int | per stream | Never reused within stream |
| `segment_id` | `seg-{seq}` | per stream | Stable reference for partials → finalized |

#### Event Types

| Type | When Emitted | Payload |
|------|--------------|---------|
| `PARTIAL` | ASR partial result | `{text, confidence?}` |
| `FINALIZED` | Segment finalized | `StreamSegment` |
| `SPEAKER_TURN` | Turn boundary | `Turn` dict |
| `SEMANTIC_UPDATE` | Semantic annotation | `SemanticUpdatePayload` |
| `ERROR` | Recoverable error | `StreamingError` |

#### Ordering Guarantees

1. `event_id` is monotonically increasing per stream
2. `PARTIAL` for a segment arrives before its `FINALIZED`
3. `FINALIZED` events are monotonic in `ts_audio_start`
4. `SPEAKER_TURN` arrives after the `FINALIZED` that closed the turn
5. No event arrives with `event_id` < previously received `event_id`

#### Backpressure Contract

| Parameter | Default | Configurable | Description |
|-----------|---------|--------------|-------------|
| `buffer_size` | 100 | yes | Max events buffered before drop policy |
| `drop_policy` | `partial_first` | yes | What to drop when full |
| `finalized_drop` | `never` | no | FINALIZED events block producer, never dropped |

**Drop priority (when buffer full):**
1. Drop oldest `PARTIAL` events first
2. Drop oldest `SEMANTIC_UPDATE` events second
3. `FINALIZED` and `ERROR` are never dropped

#### Resume Contract (v2.0 — best effort)

- Client sends `last_event_id` on reconnect
- Server replays from buffer if `last_event_id` is in buffer
- If `last_event_id` not in buffer: server sends `RESUME_GAP` error with `{missing_from, missing_to}`
- Client must handle gaps gracefully (re-request audio window or accept loss)

#### Security Posture (v2.0)

- No authentication in v2.0 skeleton
- Future: Bearer token header or WS subprotocol auth
- Rate limiting: 10 streams/IP default (configurable)

</details>

<details>
<summary><strong>Design Notes: Semantics Contract</strong></summary>

#### Annotation Schema v0

```json
{
  "annotations": {
    "semantic": {
      "schema_version": "0.1.0",
      "provider": "local",
      "model": "qwen2.5-7b",
      "raw_model_output": { /* provider-specific */ },
      "normalized": {
        "topics": ["pricing", "contract_terms"],
        "intent": "objection",
        "sentiment": "negative",
        "action_items": [],
        "risk_tags": ["churn_risk"]
      },
      "confidence": 0.85,
      "latency_ms": 420
    }
  }
}
```

#### Provider Interface Contract

```python
class SemanticProvider(Protocol):
    """All semantic backends implement this interface."""

    def annotate_chunk(
        self,
        text: str,
        context: ChunkContext
    ) -> SemanticAnnotation:
        """Annotate a single chunk (60-120s of conversation)."""
        ...

    def health_check(self) -> ProviderHealth:
        """Return provider status and quota remaining."""
        ...
```

#### Guardrails Contract

| Guardrail | Default | Configurable | Description |
|-----------|---------|--------------|-------------|
| `rate_limit_rpm` | 60 | yes | Requests per minute |
| `cost_budget_usd` | 1.00 | yes | Max spend per session |
| `pii_warning` | true | yes | Warn if PII detected in chunk |
| `timeout_ms` | 30000 | yes | Per-request timeout |

#### Golden Files Contract

- Location: `tests/fixtures/semantic_golden/`
- Each golden file: input chunk + expected normalized output
- Tests verify: missing provider → graceful skip (not crash)
- Tests verify: deterministic fields match golden output

</details>

<details>
<summary><strong>Design Notes: Post-Processing Architecture</strong></summary>

#### PostProcessor Execution Order

1. Safety processing (PII + moderation + formatting)
2. Environment classification
3. Extended prosody analysis
4. Turn-taking evaluation

Turn-level processors (roles, topics) run separately via `process_turn()`.

#### Topic Boundary Detection

```python
# Similarity-based boundary detection
similarity = cosine_similarity(prev_window_tfidf, curr_window_tfidf)
should_split = (
    similarity < config.similarity_threshold  # default: 0.35
    or topic_duration >= config.max_topic_duration_sec  # default: 300s
)
```

#### Turn-Taking Confidence Calculation

```python
# Weighted signal aggregation
confidence = (
    silence_strength * policy.silence_weight    # default: 0.40
    + punct_strength * policy.punctuation_weight # default: 0.35
    + prosody_strength * policy.prosody_weight   # default: 0.25
)
```

#### Reason Codes

| Code | Description |
|------|-------------|
| `SILENCE_THRESHOLD` | Silence exceeded configured threshold |
| `TERMINAL_PUNCT` | Period, exclamation, or question mark detected |
| `FALLING_INTONATION` | Prosodic boundary tone falling |
| `COMPLETE_SENTENCE` | Heuristic sentence completion |
| `QUESTION_DETECTED` | Question mark with question semantics |
| `LONG_PAUSE` | Forced end due to max silence |

</details>
