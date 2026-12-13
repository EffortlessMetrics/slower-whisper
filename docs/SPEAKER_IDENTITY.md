# Experimental speaker identity

Anonymous diarization answers who spoke when **within one recording**. The IDs `spk_0` and `spk_1` can refer to different people in another file. Diarization, streaming and speaker analytics never enroll anyone in a registry.

The optional `speakers` tools compare voices across recordings. Use them only for authorized recordings with informed consent and a retention plan. A match can be wrong. Check suggestions with the people involved before using or sharing them. Do not use this feature for authentication or access decisions.

## Storage and retention

Each profile contains a name, a random ID, optional descriptive fields, timestamps, a sample count and a reusable biometric template. The template is one normalized vector plus its aggregation length and embedding space. The registry does not copy the input recording.

- The SQLite file defaults to `~/.slower-whisper/speaker_registry.db`. Use `--registry PATH` on each command to select a dedicated private database. Keep it separate from the conversation store.
- **The database is unencrypted.** The operator controls storage encryption, keys, backups and access. On POSIX the registry requests mode 0700 for its new directory and sets its files to 0600. Protect existing parent directories yourself. On other systems restrict access with OS permissions.
- Profiles, including inactive and unmatched ones, persist until explicitly deleted. Matching cannot create or update profiles. The registry has no automatic retention period.
- Ordinary listing, `Speaker.to_dict()`, match results, `get_speaker` and exports omit the vector. Names, user-supplied metadata, speaker IDs, match scores and links to recordings can still identify people. Never put template material in names or metadata.
- After deletion only the random ID, operation names and timestamps remain in the audit history. These events persist for the lifetime of the database. The registry cannot revoke prior exports, annotated transcripts or arrays held in memory by other applications.

## Enroll and match

Registry management works in the base installation. Audio commands need SoundFile and a compatible backend. From a checkout, use a Python 3.12 virtual environment for this CPU example.

```bash
python -m pip install '.[emotion]' 'speechbrain==1.0.3' 'hyperpyyaml==1.2.2' 'ruamel.yaml==0.18.17' 'torchaudio==2.8.0' 'torch==2.8.0' 'huggingface-hub<1'
```

SpeechBrain downloads the public ECAPA model on first use. Select one backend explicitly so that installing another package cannot change the choice. Automatic selection tries SpeechBrain first.

For Resemblyzer on Python 3.12, use a C compiler for its WebRTC dependency. Resemblyzer requires the legacy `typing` distribution. Its latest version declares Python below 3.5. This installation pins a compatible distribution in that environment only. Python continues to import its standard library `typing` module.

```bash
python -m pip install '.[emotion]' 'resemblyzer==0.1.4' 'setuptools<81' 'typing==3.7.4.3'
python -m pip check
```

Replace `--backend speechbrain` with `--backend resemblyzer` in these commands to use that backend.

```bash
slower-whisper speakers register "Reader" --from-clip introduction.wav --start 2 --end 9 \
  --backend speechbrain --device cpu
slower-whisper speakers list --format json
slower-whisper speakers match excerpt.wav --backend speechbrain --device cpu --top-k 3
slower-whisper speakers apply meeting.json --audio meeting.wav --backend speechbrain \
  --device cpu --output suggested.json
```

Choose a clean passage you have checked for a single voice. Enrollment requires at least three seconds, including two seconds of activity in 20 ms windows at an RMS of 0.005 or higher. It rejects nonfinite audio and clips where more than one percent of samples reach 0.999 in absolute value. These are input checks. Noise may pass them and quiet speech may fail.

Pass `--transcript introduction.json` to screen the enrollment interval against diarization for the same recording and time origin. One speaker's segments must cover the active audio. Unlabelled silence is allowed. The screen checks gaps for activity, including short gaps and the end of the clip. It rejects missing or conflicting labels, intersecting segments and overlap flags. Unlabelled background voices within a labelled segment can still escape detection.

For matching a diarized transcript, the tool takes the longest eligible segment of at least one second per local speaker. It skips intersecting segments and ambiguous assignments. In Python, apply suggestions to the original transcript object before changing its timing, segment order or speaker assignments. Generate a new mapping for a different recording or an edited transcript.

To add a description, pass `--metadata '{"role":"reader"}'` to `register`. Use a JSON object with strings, booleans, finite numbers or null values. Omit the flag if there is no metadata. A blank name, invalid metadata or a template field stops registration before opening the database or reading audio.

### Interpret the result

The `match` command lists candidates. Only a unique leader reaching `--threshold` is marked `MATCH`. An exact tie above or at the threshold is `AMBIGUOUS`, even with `--top-k 1`. The registry and `apply` abstain in that case. The default 0.7 is an **uncalibrated cosine similarity**. It has no universal error rate. Choose an operating point on separate, consented development recordings from the intended environment. Validate unknown speakers, different devices, sessions, noise and similar voices on held-out data. The repository has no retained corpus establishing a production threshold.

`apply` needs the original audio. A missing backend or failed extraction leaves the input alone and reports failure. With no acceptable matches it writes nothing. With matches it writes to `--output`, or atomically replaces the input when that option is omitted. Keep the anonymous original.

The mapping is in `annotations.speaker_identity` keyed by recording-local ID. Each matched entry contains `registry_id`, `name` and `evidence` with the source segment ID, cosine score, threshold and embedding space. Summary rows also get `registry_id` and `registry_name`. IDs and confidence on the segments remain the diarization result. Word, turn and chunk references keep working. A missing entry means no assignment.

Each match must cite one passage by the corresponding local speaker.
Segment IDs can have gaps and appear out of order. A repeated ID makes the
citation ambiguous, so matching stops before extracting voices. If you
have an older conversion with repeated zeros, [migrate the original
transcript](SCHEMA.md) again and repeat the match on the corrected copy.

A correction to the registry never rewrites saved transcripts. Reapply to an anonymous copy and review the result. In Python, `clear_identity_mapping(transcript)` removes registry fields in place while retaining the original labels. Update any other copies, conversation stores and search indexes separately.

## Evaluate a threshold locally

Use `speakers evaluate` to compare known and unknown voices without opening a registry. It builds temporary profiles from the recordings you select. It never changes a threshold, writes a template or enrolls anyone. Pick the maximum acceptable fraction of unknown probes accepted **before** running the experiment.

### Check the installation

From a checkout with FFmpeg including the Flite filter, use a new directory and report path. The example uses four synthetic voices and intentionally includes only one unknown voice per split.

```bash
python benchmarks/generate_voice_smoke.py /tmp/voice-smoke
uv run --locked --extra dev --with 'resemblyzer==0.1.4' --with 'setuptools<81' --with 'typing==3.7.4.3' \
  slower-whisper speakers evaluate /tmp/voice-smoke/manifest.json \
  --backend resemblyzer --device cpu --max-unknown-far 0.05 --output /tmp/voice-smoke/report.json
uv run --locked slower-whisper speakers verify-evaluation /tmp/voice-smoke/report.json
```

This checks the wiring with a real model. Three probes from one synthetic unknown voice provide no estimate of performance on new people. `bash scripts/check_speaker_models.sh` exercises both CPU backends. The second command above can exit 1 after saving a valid report if the target fails.

### Prepare a private evaluation

Obtain informed consent for this use and plan deletion of recordings, manifests and reports. The generated `manifest.json` is a complete example of the format. For authorized local recordings, use `"version": 1`, `"source": "consented"` and a `clips` array. The following are individual entries.

```json
[
  {"path":"enroll/a.wav","speaker":"p01","session":"s01","split":"enrollment","condition":"clean","reviewed_single_speaker":true},
  {"path":"dev/a.wav","speaker":"p01","session":"s02","split":"development","condition":"room","known":true},
  {"path":"test/x.wav","speaker":"p09","session":"s03","split":"test","condition":"codec","known":false}
]
```

- Use pseudonymous speaker and recording-session IDs consistently across the entire manifest. Each whole audio file must be under the manifest directory. Keep all excerpts from the same session in the same split. Exact duplicates of decoded mono samples at the same rate are rejected. Check near-duplicates and shared source recordings yourself.
- Enroll at least two speakers. Multiple reviewed clips per speaker contribute equally to a normalized centroid. The same duration, activity and clipping checks apply as for registration. The reviewer must check for overlapping voices. The command rejects declared overlap in enrollment and cannot detect undeclared overlap or verify consent.
- In **each** of development and test, supply a new probe for every enrolled person and at least one unknown person. Unknown people must be different between splits. Use enough independent speakers, sessions and conditions to estimate the error rates you care about.
- Choose one condition per clip from `clean`, `microphone`, `room`, `codec`, `date`, `noise`, `similar_voice` or `overlap`. Include the conditions that matter in deployment. For overlapping probes document your intended target in your private study notes.

### Read the result

The development set selects the lowest cosine threshold on a 0.001 grid from 0 to 1 that satisfies the unknown false acceptance bound and still accepts at least one correct identification. A unique maximum must reach the threshold. Test scores never select it. Evaluate a fresh holdout if you tune settings after observing the result.

- Open-set measures count one attempt per probe. Check unknown accepts, correct accepts, incorrect identifications and known rejections, including counts by test condition. Closed-set top-1 counts unique correct leaders on known probes without a threshold.
- Verification measures count all query/profile pairs. The false acceptance rate uses different-speaker pairs and the false rejection rate uses same-speaker pairs. The report includes points for ROC and DET plots and an interpolated equal error rate on the binned curve. Pair rates and unknown-person acceptance answer different questions.
- Exit 0 means the observed held-out unknown acceptance fraction met the target. Review known-speaker coverage and errors separately. Exit 1 with a report means the target failed or no development threshold qualified. In the latter case the receipt is partial and threshold-dependent scores are absent. Fix input or model errors before retrying with a new report path.

Keep the report private. It contains aggregate score histograms, counts, the embedding space, model weight digest, runtime, and hashes of the manifest and ordered decoded inputs. The manifest, names, recording paths, raw audio and vectors are excluded. Small groups and stable hashes can still be identifying. The output is unencrypted, uses file mode 0600 on POSIX and requires a filesystem supporting hard links. No existing file is replaced.

`verify-evaluation` replays all reported decisions and checks internal consistency without the model or audio. It cannot attest the source, consent, authenticity or representativeness of the inputs. Synthetic runs carry `synthetic_smoke` evidence and private runs remain `unverified`. Repeat evaluation for different weights, preprocessing, enrollment sizes or populations.

## Inspect, delete and recover

Use the ID returned by `register` or `list`. The export contains a redacted profile and audit events. After deletion the profile is null.

```bash
slower-whisper speakers export "$SPEAKER_ID"
slower-whisper speakers delete "$SPEAKER_ID"
slower-whisper speakers stats --format json
```

Check the speaker name and ID before confirming deletion. Enter keeps the speaker. Ctrl+C or EOF at the prompt keeps the speaker and returns 130. Noninteractive deletion requires `--force`. See [Confirming changes](CLI_REFERENCE.md#confirming-changes).

SQLite secure deletion clears obsolete template data inside the active database. The registry also requests a truncating checkpoint of any write-ahead log after updates, migration and deletion. If a reader still holds an old snapshot, the operation can **commit before cleanup finishes**. Close other readers, resolve any storage errors and retry cleanup on the same file.

```bash
slower-whisper speakers finish-purge
```

Do not repeat an enrollment update just to retry cleanup. A successful database purge cannot erase prior backups, snapshots, filesystem journals, swap or copies on other devices. Manage those separately under the same retention policy.

### Migrate a version 1 registry

Old audit rows can contain templates for previously deleted people. Opening that file normally stops with a migration instruction. Before migrating, close readers and decide how to handle existing backup copies. The operation permanently removes template history and may require extra disk space to compact the database.

```bash
slower-whisper speakers migrate --registry ./voices.db --purge-history-vectors
slower-whisper speakers stats --registry ./voices.db --format json
```

Names and active templates survive. Old template provenance is unknown. These profiles are excluded from comparisons, even at matching dimensions. Delete and enroll again, or explicitly replace the sample in Python. Use `SpeakerRegistry(path, purge_history_vectors=True)` for the same migration in code.

## Python access

```python
from transcription import SpeakerEmbedder, SpeakerRegistry

model = SpeakerEmbedder(backend="speechbrain", device="cpu")
with SpeakerRegistry("voices.db") as registry:
    sample = model.extract_enrollment("introduction.wav", 2, 9)
    speaker_id = registry.register_speaker("Reader", sample)
    second = model.extract_enrollment("another-introduction.wav")
    registry.update_speaker(speaker_id, second, strategy="average")
    match = registry.match_speaker(model.extract_embedding("excerpt.wav"), threshold=0.7)
    if match is not None:
        print(match.speaker.name, match.similarity)
```

The extractor tags each array with its backend, model, digest of loaded parameters, dimension, preprocessing version and normalization contract. Comparison and averaging require matching spaces. Equal weighting sums the normalized samples and records the direction and length of that sum. `strategy="replace"` resets the sample count to one. The absence of old vectors prevents individual sample removal. Delete or replace the profile when withdrawing a sample.

Extracted vectors are read-only. Pass them directly to the registry. Derived arrays, including slices and arithmetic results, lose the extractor's model tag. For a custom model, provide the same `space=EmbeddingSpace(...)` on every call. Unlabelled arrays use an isolated, unverified caller space with a warning. They cannot match a recognized backend. Within that caller space the application is responsible for ensuring a single model and preprocessing. Direct array input bypasses audio screening.

`get_speaker(id).embedding` is now `None`. Only an explicit `registry.read_template(id, purpose="verification")` or `purpose="migration"` returns one sensitive in-memory template. The call warns and records the purpose in the audit history. Do not log or serialize that array.

For contributors, `bash scripts/check_speaker_models.sh` checks both CPU backends against the same synthetic recording. It verifies enrollment, matching with a freshly loaded model, an update and deletion. This fixture cannot establish recognition quality or calibrate rejection of strangers.
