# Qualifying a v2 candidate

`main` is under qualification. Use this page to check a specific revision
against [#620](https://github.com/EffortlessMetrics/slower-whisper/issues/620).
For the supported installation profiles, see [Installed product checks](../INSTALLED_PRODUCT.md).
For an authorized publication, use the [release playbook](RELEASE.md).

Record the full commit SHA, Actions run and attempt, the distribution manifest
digest and both package hashes. Compare the commit recorded in
`input-receipt.json` with the revision under review. Each new build needs its
own evidence. A successful run on a parent commit cannot qualify a later build.

## Find the evidence

The first column uses the names in the issue. Some are covered by several
checks or by tests inside a matrix job. They need not appear as individual
GitHub status names. Start with the workflow or job in the second column.
Inspect failed **and skipped** cases before interpreting the result.

| Requirement | Where to look | What to verify |
| --- | --- | --- |
| `artifact-installed` | Artifact Integrity | Both the wheel and the sdist install with their package data, public entry points and matching versions. |
| `artifact-installed-public-surface` | Installed Public Surface | Each distribution completes the compat, service and models groups on Linux with Python 3.12 and 3.13. Check the individual profile results, including first use. |
| `asr-truth` | ASR Truth | Missing models, invalid decoder results and failed inference never produce substitute text. Silence may produce zero segments. |
| `runtime-lifecycle` | Runtime Lifecycle | The service owns startup, readiness, model reuse and shutdown. A failed startup is observable. |
| `rest-runtime-contract` | REST Runtime Contract | Requests use the process runtime and expose the documented errors. Check both the source and installed jobs. |
| `receipt-contract` | Provenance Receipt Contract | Installed package and build information reach the transcript. Inspect the materialized JSON as well as the Python result. |
| `surface-parity` | Surface Parity Contract | Compare file, bytes, directory, CLI and REST outputs for source identity, segments, words and the stable receipt fields. |
| `store-query-safety` | Store Query Safety | Check the existing Python and installed results for the public query contract. |
| `websocket-real-asr` | WebSocket Real ASR Contract and installed service group | Verify the production route, then inspect `test_smoke_live_stream.py` for tiny CPU inference. Controlled backends alone cannot show that speech was decoded. |
| `websocket-vad-invariance` | Incremental ASR Contract and installed service group | In `test_streaming_packetization.py` vary packet boundaries while preserving PCM content. Check final text, segment identity, timing and tail handling. |
| `websocket-transport` | Installed service group | Inspect `test_streaming_transport.py` and `test_streaming_delivery_edges.py` for bounded queues, coalescing, one writer and ordered durable delivery. |
| `websocket-resume` | Installed service group | In `test_streaming_reconnect.py` compare resumed and uninterrupted sessions, including a lost final response. Check expiry and ownership changes. |
| `client-live-contract` | Installed service group | Inspect `test_streaming_client.py` and the live smoke test for one reader, control replies, replay and visible final events. |
| `compat-contract` | Installed Public Surface → compat-contract | Compare the [migration subset](../FASTER_WHISPER_MIGRATION.md) against the wrapper tests and the real CPU smoke. Unsupported options must fail clearly. |
| `public-claim-audit` | Installed Public Surface → public-claim-audit and CI | Check the verified base wheel against published examples and run `tests/test_public_claims.py` for the support matrix, schemas and guide examples. |
| `container-acceptance` | Installed Public Surface → images | The six variants use the accepted wheel. Check CPU inference, GPU library loading, Compose and Kubernetes. Hardware execution needs its own evidence. |
| `security-policy` | CI and repository policy | The existing CI report is informational. Leave this decision open until the release owner has recorded the policy and its disposition for the candidate. |
| `release-rehearsal` | Release → release-rehearsal | Requires an authorized TestPyPI upload, independently downloaded bytes and clean installs. A dry run skips this step. |

[Installed Public Surface](../../.github/workflows/artifact-installed-public-surface.yml)
passes a single pair of distributions and an independent manifest digest to
its checks. The [installed test runner](../../scripts/check_installed_surface.py)
uses the [test modules by profile](../../scripts/installed_profiles.py).
Pull request and push workflows can have separate
builds. Use the inputs from the **same Release run** to verify a publication.

[CI](../../.github/workflows/ci.yml) runs the shared non-heavy suite once.
The incremental, WebSocket and parity workflows keep their dedicated tests.
Their duplicate full suites are available on manual runs. For the integration,
behavior and heavy suites, inspect the separate reports from the combined job.
A gated model skip supplies no result for that model.

## Decide what can ship

- **Batch and live boundaries.** Use [batch HTTP](../API_SERVICE.md) for complete
  recordings. The [live route](../STREAMING_API.md) takes 16 kHz mono signed
  16-bit little-endian PCM. Reconnect requires the same process. Live speaker
  attribution and enrichment remain deferred. Batch SSE is deprecated.
- **Quality claims.** Synthetic fixtures check behavior and regressions. Keep
  performance and accuracy statements tied to a [benchmark receipt](../BENCHMARKS.md)
  and its dataset. [Persistent speaker matching](../SPEAKER_IDENTITY.md) stays
  experimental pending consented cross-session evaluation under
  [#647](https://github.com/EffortlessMetrics/slower-whisper/issues/647).
- **Publication.** Check index availability, publisher access and approval
  before consuming a version. After TestPyPI, compare PyPI downloads, GitHub
  Release assets and the published image identities against the accepted
  manifests. Record the public links and hashes. A merge to `main` does not
  publish anything.

See the [candidate review](CANDIDATES.md) for the decisions on older overlapping
proposals and the [roadmap](../../ROADMAP.md) for work beyond the candidate.
