# AMI directory layout

Run `uv run --locked python scripts/setup_benchmark_datasets.py status` to inspect the cache. Set `SLOWER_WHISPER_BENCHMARKS` to the directory containing `ami` and `diarization`. The default is `$SLOWER_WHISPER_CACHE_ROOT/benchmarks`, normally `~/.cache/slower-whisper/benchmarks`.

## Choose a layout

```text
<benchmark root>/
  diarization/ami-headset/
    audio/ES2002a.Mix-Headset.wav
    rttm/ES2002a.rttm
    splits/test.txt
  ami/
    audio/ES2002a.wav
    annotations/ES2002a.json
    splits/test.txt
```

Each example shows one meeting. A split file contains one ID per line. Specify `ES2002a` for the files above. The reader keeps split order. A directory without any split lists is a single local test selection. Explicitly request `--split all` to select all staged recordings. Avoid maintaining an `all.txt` file unless you intend to override the sorted file selection.

| Command | Data selected |
| --- | --- |
| `./scripts/verify_ami_setup.sh --track diarization` | Mixed headset audio and reference turns. With no staged headset audio, looks in `ami` for RTTM or JSON speaker turns. |
| `./scripts/verify_ami_setup.sh --track streaming` | The same audio selection as diarization. Speaker references are optional. |
| `./scripts/verify_ami_setup.sh --track semantic` | Annotated meetings in `ami` even when the headset corpus is present. Requires transcript and summary text. |

Each check reads the entire requested selection. Use `--split dev` to check a development selection. No command in this table sends meeting content to a provider.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Missing audio directory | Print the resolved benchmark root and check that it points one level above the dataset directories. |
| No selection for a split | Add the missing `splits/<split>.txt` to the selected layout. A different split cannot substitute for it. |
| Empty or duplicate selection | Remove repeated IDs and blank selections. For a small evaluation, keep a separate split rather than modifying the catalog list. |
| Ambiguous audio | Keep one of `<id>.wav` and `<id>.Mix-Headset.wav` in each audio directory. |
| Missing speaker references | Supply RTTM for each ID or follow the [annotation guide](AMI_ANNOTATION_SCHEMA.md) for JSON turns. |
| Missing transcript or summary | Check every selected annotation in `ami/annotations`. Each reference must contain text. |
| Setup is available but evaluation fails | Listing checks a sample of external data. Run the full selection check above and confirm model availability separately. |

Read [AMI setup](AMI_SETUP.md) for reference conventions and [data access](AMI_DOWNLOAD_GUIDE.md) for licensing and collection.
