# Review of overlapping pull requests

This [#620](https://github.com/EffortlessMetrics/slower-whisper/issues/620)
review covers 384 proposals through #736 that were open on
2026-12-12 at 18:21 UTC. Of the 353 contributor proposals, 341 were drafts.
Dependabot opened the other 31. The snapshot groups the proposals into
36 families by the behavior they address. It records technical decisions
without changing pull request states.

[Look up a pull request by number](candidates.csv) to find its family and the
related merges. The first column contains the original PR number. The last
column contains one or more merged PR numbers, separated by spaces.
A related merge can explain why an idea was set aside.

- **Reference (193)** means the selected implementation draws on the
  idea. The original diff may have different behavior.
- **Superseded (54)** means the current implementation or dependency
  selection replaces the proposal.
- **Defer (135)** records missing evidence, a dependency conflict or a
  decision that belongs outside this change.
- **Reject (2)** means the proposed behavior conflicts with the current
  public interface or workflow.

The linked implementations on `main` are canonical for their respective
changes. Review any new work against them. Classification is by family,
without an assertion that every older branch was independently run or that
every detail of its patch belongs in the product.

## Decisions

| Family | PRs | Decision | Related merges | Reason |
| --- | ---: | --- | --- | --- |
| Batch outputs and HTTP errors | 11 | superseded | [#681](https://github.com/EffortlessMetrics/slower-whisper/pull/681) | Use the tested handling of unreadable resume files, nested turns, cue boundaries, timestamp rounding, invalid requests and batch shutdown. |
| Test collection | 1 | superseded | [#680](https://github.com/EffortlessMetrics/slower-whisper/pull/680), [#749](https://github.com/EffortlessMetrics/slower-whisper/pull/749) | Use the locked development set and explicit collection before the heavy suite runs. |
| Streaming writer | 1 | reference | [#682](https://github.com/EffortlessMetrics/slower-whisper/pull/682), [#683](https://github.com/EffortlessMetrics/slower-whisper/pull/683) | One bounded writer owns delivery and replay. Resume checks exercise the same session on a new connection. |
| Installed capabilities | 1 | reference | [#684](https://github.com/EffortlessMetrics/slower-whisper/pull/684) | Test both archives with independent environments and first-use checks for the advertised extras. |
| Audio test isolation | 1 | reference | [#756](https://github.com/EffortlessMetrics/slower-whisper/pull/756) | Enrichment consumes an existing WAV. Raw conversion scenarios need FFmpeg. Permission tests reproduce a denied operation even under privileged test users. |
| HTTP descriptions | 2 | reference | [#755](https://github.com/EffortlessMetrics/slower-whisper/pull/755) | Keep a single set of tag descriptions and check the generated OpenAPI document. |
| Frame energy and VAD | 28 | reference | [#719](https://github.com/EffortlessMetrics/slower-whisper/pull/719) | Use bounded NumPy work in the adapter and exact integer frame energy on the live route. Preserve the last short frame. |
| Sparse topic similarity | 2 | reference | [#744](https://github.com/EffortlessMetrics/slower-whisper/pull/744) | Probe the larger vector, update document frequencies once per turn and compare against the prior results. |
| Keyword matching | 23 | reference | [#746](https://github.com/EffortlessMetrics/slower-whisper/pull/746) | Use an ASCII rejection check and retain the original case-insensitive matcher for Unicode. |
| Audio measurements | 29 | reference | [#747](https://github.com/EffortlessMetrics/slower-whisper/pull/747) | Share frame and percentile work when the original dtype and reduction behavior can be preserved. |
| Engine creation and resume | 4 | superseded | [#688](https://github.com/EffortlessMetrics/slower-whisper/pull/688) | Reuse a single engine when work exists and return the paths of successful results. |
| Normalization | 12 | superseded | [#688](https://github.com/EffortlessMetrics/slower-whisper/pull/688), [#756](https://github.com/EffortlessMetrics/slower-whisper/pull/756) | Select work before scheduling it, cap conversion concurrency, preserve the last complete WAV and reject duplicate destinations. |
| Segment reads | 2 | reference | [#760](https://github.com/EffortlessMetrics/slower-whisper/pull/760) | Reuse a WAV handle for sequential work. Each overlapping read needs its own seek position. |
| Executable lookup | 4 | defer | [#756](https://github.com/EffortlessMetrics/slower-whisper/pull/756) | Projects with only normalized audio can skip the probe. A process-wide cache could miss changes to the executable or PATH. |
| Regression arithmetic | 2 | defer | — | Show a reproducible benefit and compatible numeric results before switching the reduction order. |
| Energy diarization hook | 2 | defer | — | The VAD checks cover speech boundaries. A speaker change detector needs its own interval and attribution evaluation. |
| Imports and segment construction | 2 | defer | — | Measure these costs in the current CLI or decoder before changing validation and object construction. |
| HTML accessibility | 10 | reference | [#741](https://github.com/EffortlessMetrics/slower-whisper/pull/741) | One exporter owns language metadata, landmarks, viewport and readable, escaped transcript content. |
| Destructive prompts | 81 | reference | [#739](https://github.com/EffortlessMetrics/slower-whisper/pull/739) | Use the shared confirmation helper. Check cancellation, EOF and redirected input. The mixed HTML proposal also overlaps #741. |
| Sample actions | 6 | reference | [#748](https://github.com/EffortlessMetrics/slower-whisper/pull/748) | Generate the requested tone count, confirm overwrites and print the next command for the selected project. |
| Terminal decoration | 15 | defer | — | Keep output legible in plain text. Revisit styling with terminal, redirected output and accessibility cases. |
| Command suggestions | 2 | reference | [#761](https://github.com/EffortlessMetrics/slower-whisper/pull/761) | Use registered command names for an optional spelling hint. Leave flag values untouched and retain the parser exit code. |
| Empty cache prompts | 4 | reference | [#761](https://github.com/EffortlessMetrics/slower-whisper/pull/761) | Check for actual entries before prompting. Zero-byte files still require confirmation. Ignore unrelated files when reporting the measurement cache. |
| Download progress | 1 | reject | [#748](https://github.com/EffortlessMetrics/slower-whisper/pull/748) | Kaggle downloads happen outside the command. Report the required local destination and check cached files. |
| Namespace consolidation | 1 | reject | [#684](https://github.com/EffortlessMetrics/slower-whisper/pull/684) | Retain the public imports used by existing clients and verified by the distribution tests. |
| Third-party review service | 1 | defer | — | Enabling a new service needs a separate repository decision. |
| Policy proposals | 104 | defer | — | Keep the existing checks in place. The release owner still needs to record the policy decision for #620. |
| Dependency age | 1 | superseded | [#705](https://github.com/EffortlessMetrics/slower-whisper/pull/705), [#726](https://github.com/EffortlessMetrics/slower-whisper/pull/726) | Use the shared 14-day policy and update the resolver input first. |
| Earlier dependency requests | 7 | superseded | [#725](https://github.com/EffortlessMetrics/slower-whisper/pull/725) | The qualified dependency graph includes the requested versions or their successors. |
| Actions and image tools | 10 | superseded | [#686](https://github.com/EffortlessMetrics/slower-whisper/pull/686), [#687](https://github.com/EffortlessMetrics/slower-whisper/pull/687), [#737](https://github.com/EffortlessMetrics/slower-whisper/pull/737), [#740](https://github.com/EffortlessMetrics/slower-whisper/pull/740) | Use the current workflow pins. Some prior actions have been removed from the release and image jobs. |
| Pytest and Ruff | 1 | reference | [#783](https://github.com/EffortlessMetrics/slower-whisper/pull/783) | Take the pytest and plugin updates together. The proposed Ruff version changes formatting and enum checks. Keep the versions used by the existing Nix and hosted checks until those changes have a separate review. |
| Torch and torchaudio | 1 | defer | [#786](https://github.com/EffortlessMetrics/slower-whisper/pull/786) | The proposed Torch 2.15.0 and torchaudio 2.11.1 do not form a matched pair. Use the tested 2.8.0 pair on Python 3.12 and 3.13, and the 2.9.1 pair on 3.14. |
| Development and evaluation dependencies | 7 | superseded | [#783](https://github.com/EffortlessMetrics/slower-whisper/pull/783) | Resolve mypy, pytest-bdd, IPython, MyST, build, line-profiler and pyannote.metrics together. Regenerate the pip exports and check the documentation, types, BDD suite and overlapping speaker scores. |
| Service dependencies | 1 | superseded | [#784](https://github.com/EffortlessMetrics/slower-whisper/pull/784) | Take the FastAPI and Starlette changes together with the tested route registration check, service lifecycle and installed API tests. |
| Incompatible dependency ranges | 3 | defer | — | Keep Hugging Face Hub below 1 with Transformers 4.57.6 and docutils below 0.23 with the locked Sphinx release. Upgrade each stack together. |
| CUDA libraries | 1 | defer | — | Qualify the complete accelerator stack with a matching runtime before adopting an isolated solver library update. |

## Reviewing a fresh dependency proposal

The ten proposals #727 through #736 use a placeholder cutoff of
`0001-01-01T00:00:00Z` alongside the relative age setting in `uv.lock`.
None includes the generated pip exports. The placeholder alone cannot establish
which uploads were old enough when the graph was resolved.

Follow the [review procedure](../DEV_ENV_NIX.md#review-a-dependency-proposal)
to refresh the cutoff and exports, compare the selected versions with the
proposal and run the installed profiles. Keep the 14-day policy intact.
A change to a compressor, math library or model runtime can affect more than
the package that requested it.

For the separate release requirements, see [Qualifying a v2 candidate](RECOVERY.md).
