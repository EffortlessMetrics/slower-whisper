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

SpeechBrain downloads the public ECAPA model on first use. The other tested backend is `resemblyzer==0.1.4` with `setuptools<81` and a C compiler for its WebRTC dependency. Select one backend explicitly so that installing another package cannot change the choice. Automatic selection tries SpeechBrain first.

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

### Interpret the result

The `match` command lists candidates and marks scores reaching `--threshold`. The default 0.7 is an **uncalibrated cosine similarity**. It has no universal error rate. Choose an operating point on separate, consented development recordings from the intended environment. Validate unknown speakers, different devices, sessions, noise and similar voices on held-out data. The repository has no retained corpus establishing a production threshold.

`apply` needs the original audio. A missing backend or failed extraction leaves the input alone and reports failure. With no acceptable matches it writes nothing. With matches it writes to `--output`, or atomically replaces the input when that option is omitted. Keep the anonymous original.

The mapping is in `annotations.speaker_identity` keyed by recording-local ID. Each matched entry contains `registry_id`, `name` and `evidence` with the source segment ID, cosine score, threshold and embedding space. Summary rows also get `registry_id` and `registry_name`. IDs and confidence on the segments remain the diarization result. Word, turn and chunk references keep working. A missing entry means no assignment.

A correction to the registry never rewrites saved transcripts. Reapply to an anonymous copy and review the result. In Python, `clear_identity_mapping(transcript)` removes registry fields in place while retaining the original labels. Update any other copies, conversation stores and search indexes separately.

## Inspect, delete and recover

Use the ID returned by `register` or `list`. The export contains a redacted profile and audit events. After deletion the profile is null.

```bash
slower-whisper speakers export "$SPEAKER_ID"
slower-whisper speakers delete "$SPEAKER_ID"
slower-whisper speakers stats --format json
```

Noninteractive deletion requires `--force`. SQLite secure deletion clears obsolete template data inside the active database. The registry also requests a truncating checkpoint of any write-ahead log after updates, migration and deletion. If a reader still holds an old snapshot, the operation can **commit before cleanup finishes**. Close other readers, resolve any storage errors and retry cleanup on the same file.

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
