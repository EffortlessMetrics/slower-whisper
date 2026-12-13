# Model downloads and cache management

Whisper downloads a model on first use unless the selected files are
already available locally. Emotion analysis and speaker diarization use
separate models. Allow space for each selected checkpoint and for the
packages in the virtual environment. The base Whisper download is about
150 MB. Large models and their dependencies can take several gigabytes.

## Choose a location

The default application cache is `~/.cache/slower-whisper`. You can reuse
it across virtual environments. Set `SLOWER_WHISPER_CACHE_ROOT` to a dedicated
directory **before** starting the CLI or importing the package. Keep source
recordings, transcripts and project files outside this directory.

```bash
export SLOWER_WHISPER_CACHE_ROOT="$HOME/.cache/slower-whisper"
slower-whisper cache --show
slower-whisper doctor --json
```

The application respects existing `HF_HOME`, `HF_HUB_CACHE`, `TORCH_HOME`
and `SLOWER_WHISPER_SAMPLES` settings. A shared model cache can be useful
across applications. Use a private root for [enrichment measurements](CONFIGURATION.md#reuse-segment-measurements)
and other data derived from recordings.

## Inspect downloads

`cache --show` lists the configured locations and estimates the size of the
data this command can clear. A location marked `shared, excluded` is left
out of the total. The estimate counts a model blob once per cache, even
if several snapshots link to it. It ignores symlinks. Actual free space
can differ if a file also has a hard link outside the cache.

| CLI selection | Default location under the root | Contents |
| --- | --- | --- |
| `whisper` | `whisper/` | faster-whisper model downloads |
| `emotion` | `emotion/` | Emotion model snapshots |
| `diarization` | `diarization/` | Speaker diarization downloads |
| `hf` | `hf/hub/` | Hugging Face Hub downloads |
| `torch` | `torch/hub/` | Torch Hub downloads |
| `samples` | `samples/` | Downloaded or generated samples |
| `enrichment` | `enrichment/measurements.sqlite3` | Reusable measurements and their SQLite side files |

`doctor --json` checks for the expected files together in a model snapshot.
A partial transfer can use space without registering as a complete file set.
For an offline check, run a short transcription with your selected model
after downloading it. For example, put a WAV in `project/raw_audio/` and run

```bash
HF_HUB_OFFLINE=1 slower-whisper transcribe --root project --model tiny --device cpu
```

Use a fresh project so an existing transcript cannot satisfy the request.
If the model is missing, reconnect and run the command without
`HF_HUB_OFFLINE=1`. A [gated diarization model](SPEAKER_DIARIZATION.md)
also requires access to its repository.

## Clear caches

Stop jobs that use the selected files. Inspect the paths and start with
the specific cache you want to remove. The next run may need to download
the files again.

```bash
slower-whisper cache --show
slower-whisper cache --clear whisper
```

The interactive prompt accepts `y` or `yes`. For unattended use,
`--force` skips confirmation. `--clear all` clears all managed locations in
the table. Download and sample directories are cleared in full. Enrichment
cleanup is limited to the database and its side files.

The command leaves configuration files outside the two Hub directories
alone. It skips nonstandard paths, linked cache directories and managed
directories containing a shared override. A direct request to clear an
excluded path returns an error, even with `--force`. Use the owning
application to manage shared data. See the [CLI reference](CLI_REFERENCE.md)
for confirmation behavior.

## CI and Docker

[Source CI](../.github/actions/test-models/action.yml) caches the named
public model snapshots, verifies the pinned hashes, and runs model tests
offline. Keep private downloads, samples and enrichment data out of shared
build caches. See [Docker](DOCKER.md) for the image checks, runtime cache
volume and working directory permissions.

## Python access

Read the paths without creating any directories.

```python
from transcription.cache import CachePaths, hub_cache_path

paths = CachePaths.from_env()
print(paths.root)
print(paths.whisper_root)
print(hub_cache_path(paths))
```
