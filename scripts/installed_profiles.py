"""Installed test inventory. Run the capability probe first for every profile."""

PROFILES = {
    "compat": ("base",),
    "service": (
        "api",
        "semantic-openai",
        "semantic-anthropic",
        "integrations",
        "enrich-basic",
        "enrich-prosody",
    ),
    "models": ("semantic-local", "emotion", "diarization", "full", "enrich"),
}
TOOLING = {"dev", "docs", "security", "profiling"}

_BASE = (
    "test_public_llm_provider_contract.py",
    "test_llm_guardrails.py",
    "test_provider_limits.py",
    "test_semantic_async_bridge.py",
    "test_semantic_context.py",
    "test_semantic_responses.py",
    "test_semantic.py",
    "test_keyword_matching.py",
    "test_topic_segmentation.py",
    "test_topic_statistics.py",
    "test_compat_contract.py",
    "test_api.py",
    "test_redacted_files.py",
    "test_redaction_spans.py",
    "test_redaction_example.py",
    "test_asr_engine.py",
    "test_asr_vad_negotiation.py",
    "test_streaming_pcm.py",
    "test_audio_health.py",
    "test_audio_work.py",
    "test_prosody_extended.py",
    "test_exporters.py",
    "test_readable_exports.py",
    "test_rag_command.py",
    "test_chunk_passages.py",
    "test_schema_migration.py",
    "test_schema_validator.py",
    "test_diarization_stub.py",
    "test_validation_roundtrip.py",
    "test_outcomes.py",
    "test_outcome_requests.py",
    "test_outcome_groups.py",
    "test_store_action_links.py",
    "test_store_action_status.py",
    "test_store_blank_text.py",
    "test_store_ingestion.py",
    "test_store_queries.py",
    "test_store_exports.py",
    "test_store_snapshots.py",
    "test_speaker_registry.py",
    "test_speaker_lifecycle_cli.py",
    "test_cli_model_imports.py",
    "test_cli_confirmations.py",
    "test_cli_commands.py",
    "test_cli_cache.py",
    "test_cli_device.py",
    "test_config_sources.py",
    "test_config_files.py",
    "test_device_precedence.py",
    "test_samples.py",
    "test_sample_commands.py",
    "test_dogfood_workflow.py",
    "test_voice_scores.py",
    "test_voice_evaluation.py",
    "test_benchmark_receipts.py",
    "test_benchmark_inventory.py",
    "test_benchmark_timing.py",
)

_API = (
    # Runtime readiness, REST and the public result surfaces.
    "test_service_lifecycle.py",
    "test_service_runtime.py",
    "test_streaming_runtime_asr.py",
    "test_service_health.py",
    "test_service_metrics.py",
    "test_service_runtime_transcribe.py",
    "test_service_serialization.py",
    "test_service_transcript_validation.py",
    "test_service_source_identity.py",
    "test_sse_batch_contract.py",
    "test_cli_surface_parity.py",
    "test_pipeline_surface_parity.py",
    "test_normalization_recovery.py",
    "test_cli_dry_run.py",
    "test_transcript_only.py",
    "test_provenance_surfaces.py",
    "test_surface_parity.py",
    # VAD, one-writer transport, replay, reconnect and the client.
    "test_incremental_asr.py",
    "test_streaming_packetization.py",
    "test_streaming_energy.py",
    "test_streaming_asr.py",
    "test_direct_streaming_session.py",
    "test_streaming_ws.py",
    "test_public_streaming_real_asr.py",
    "test_streaming_reconnect.py",
    "test_streaming_delivery_edges.py",
    "test_streaming_heartbeat.py",
    "test_streaming_rest.py",
    "test_streaming_client.py",
    "test_streaming_transport.py",
    "test_websocket_streaming.py",
    "test_websocket_real_asr_source_policy.py",
)

_BASIC = (
    "test_prosody_frames.py",
    "test_session_observation.py",
    "test_enrichment_writes.py",
    "test_audio_readers.py",
)
_PROSODY = _BASIC + (
    "test_enrichment_parallel.py",
    "test_enrichment_cache.py",
    "test_textgrid_roundtrip.py",
)
_EMOTION = ("test_emotion_checkpoints.py",)
_DIARIZATION = ("test_diarization_io.py",)
_FULL = _EMOTION + _DIARIZATION + _PROSODY

# Empty tuples use only the first-use probe with controlled provider responses.
TEST_MODULES = {
    "base": _BASE,
    "api": _API,
    "semantic-local": (),
    "semantic-openai": (),
    "semantic-anthropic": (),
    "integrations": (
        "test_document_readers.py",
        "test_webhook_delivery.py",
        "test_webhook_replay.py",
    ),
    "enrich-basic": _BASIC,
    "enrich-prosody": _PROSODY,
    "emotion": _EMOTION,
    "diarization": _DIARIZATION,
    "full": _FULL,
    "enrich": _FULL,
}

REAL_CPU_TESTS = {
    "base": ("test_smoke_compat.py", "test_smoke_pcm.py"),
    "api": ("test_smoke_live_stream.py",),
}
