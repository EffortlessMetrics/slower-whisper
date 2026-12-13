# Current status

`main` is an unreleased v2 candidate. A version in project metadata identifies
the build under test. Check the [published packages](https://pypi.org/project/slower-whisper/#history)
and [GitHub releases](https://github.com/EffortlessMetrics/slower-whisper/releases)
for what users can install from those channels.

| Task | Current boundary |
| --- | --- |
| Transcribe a recording | Use the [CLI](CLI_REFERENCE.md), [Python API](API_QUICK_REFERENCE.md) or [complete HTTP upload](API_SERVICE.md). A decoder failure is an error. Silence may produce an empty transcript. |
| Review or share output | Follow [one recording](ADVANTAGE_LAYER_QUICKSTART.md) through the store, outcomes and export. Keep old redacted copies and reports private. [Regenerate and inspect new files](PRIVACY.md) before sharing. |
| Use optional packages | Check the [installed profiles](INSTALLED_PRODUCT.md) for Linux on Python 3.12 and 3.13. The [Python 3.14 check](DEV_ENV_NIX.md) covers the base installation and dependency resolution. GPU inference, gated models and paid providers require separate evidence. |
| Manage disk use | Inspect [cache locations](MODEL_CACHE.md) before clearing them. Older releases could delete shared directories. |
| Tag conversation text | Use local rules or choose a [model provider](LLM_SEMANTIC_ANNOTATOR.md). To omit prior text on older cloud adapters, leave `previous_chunks` empty even with `context_window=0`. |
| Migrate a faster-whisper application | Check the [supported arguments and result fields](FASTER_WHISPER_MIGRATION.md). The wrapper supports a subset. |
| Stream microphone audio | Use [WebSocket streaming](STREAMING_API.md) with mono 16 kHz PCM. Reconnect works within the same process. Live diarization and enrichment are deferred. Upload SSE is experimental and deprecated. |
| Interpret speaker labels | [Batch diarization](SPEAKER_DIARIZATION.md) assigns local labels. [Cross-recording speaker matching](SPEAKER_IDENTITY.md) is experimental and requires consent. |
| Measure quality or performance | Use [benchmarks](BENCHMARKS.md) with a named dataset, model and runtime. A synthetic smoke test checks execution and regression behavior. |
| Evaluate a release | Follow the [qualification guide](releases/RECOVERY.md) and the [release playbook](releases/RELEASE.md). Retain the accepted files and verify the public downloads. |

## Track the work

- [Open issues](https://github.com/EffortlessMetrics/slower-whisper/issues?q=is%3Aissue+is%3Aopen)
  show current work, including [release recovery](https://github.com/EffortlessMetrics/slower-whisper/issues/620)
  and [speaker evaluation](https://github.com/EffortlessMetrics/slower-whisper/issues/647).
- [Candidate review](releases/CANDIDATES.md) lists decisions on older proposals.
- [Roadmap](../ROADMAP.md) describes upcoming work. The [changelog](../CHANGELOG.md)
  separates the current candidate from earlier milestones.

The roadmap's Quick Status table uses live issue states. From a checkout with
an authenticated GitHub CLI, run `python scripts/generate-roadmap-status.py --check`.
Use `--write` to refresh the table and review the diff before committing it.
