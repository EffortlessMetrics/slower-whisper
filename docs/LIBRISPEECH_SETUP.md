# LibriSpeech setup

Use these English audiobook recordings to measure offline recognition or incremental processing. The [OpenSLR release](https://www.openslr.org/12/) is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Retain attribution when sharing results. Keep the recordings outside the repository.

## Quick start

Run these commands from a checkout using Python 3.12 or 3.13. The dataset installer uses the standard library. The scoring command needs the locked development environment, including `jiwer`. Initial use of an ASR model can download weights.

```bash
uv sync --locked --extra dev
python scripts/setup_benchmark_datasets.py setup librispeech-test-clean
python scripts/setup_benchmark_datasets.py verify librispeech-test-clean
uv run --locked slower-whisper benchmark run --track asr \
  --dataset librispeech --split test-clean --limit 5 --dry-run
./scripts/ci-benchmarks.sh --track asr --dataset librispeech --split test-clean --limit 5
```

The preview prints the selected split and the first few matching utterance IDs. It can describe a manifest before downloading audio. Run `verify` separately to check the entire installation. A limit of five exercises the setup. Use the full split for any split-level accuracy claim.

The shell entry point `./scripts/download_librispeech.sh` selects `dev-clean` by default. Use `./scripts/download_librispeech.sh --subset test-clean` or pass `test-clean` as the first positional argument. Both use the same verified installer. An existing directory alone cannot establish that the split is intact.

## Available splits

| Manifest | Recordings | Speakers | Hours | Compressed bytes |
| --- | ---: | ---: | ---: | ---: |
| [test-clean](../benchmarks/datasets/asr/librispeech-test-clean/manifest.json) | 2,620 | 40 | 5.4 | 346,663,984 |
| [test-other](../benchmarks/datasets/asr/librispeech-test-other/manifest.json) | 2,939 | 33 | 5.1 | 328,757,843 |
| [dev-clean](../benchmarks/datasets/asr/librispeech-dev-clean/manifest.json) | 2,703 | 40 | 5.4 | 337,926,286 |
| [dev-other](../benchmarks/datasets/asr/librispeech-dev-other/manifest.json) | 2,864 | 33 | 5.3 | 314,305,928 |

Use the development splits while choosing settings. Keep the test splits for held-out evaluation and report clean and other separately. Each recording has mono 16 kHz FLAC audio and a normalized English reference. The four archives together require about 1.33 GB for download. Allow additional space for extraction and any previous copies.

## Download checksums

Each linked manifest contains its archive URL, exact size and SHA-256. We cross-checked all four digests with [TorchAudio 2.8.0](https://github.com/pytorch/audio/blob/v2.8.0/src/torchaudio/datasets/librispeech.py) and [TensorFlow Datasets 4.9.9](https://github.com/tensorflow/datasets/blob/v4.9.9/tensorflow_datasets/datasets/librispeech/checksums.tsv). Updating a source requires a fresh review of its size, digest, licence and resulting selection.

The installer counts bytes and hashes the archive before extraction. In a temporary directory it checks speaker and recording counts and requires each reference to have exactly one matching FLAC file. It records file hashes, attribution and the archive identity in `.slower-whisper-index.json` under the split. Later verification reads all chapter references and recordings. A changed file or a missing index fails the check.

## Cache and recovery

The reader and all three setup commands use `$SLOWER_WHISPER_BENCHMARKS/librispeech/LibriSpeech/<split>`. If unset, the benchmark root is `$SLOWER_WHISPER_CACHE_ROOT/benchmarks` or `~/.cache/slower-whisper/benchmarks`. A typical chapter contains the following files.

```text
librispeech/LibriSpeech/test-clean/1089/134686/
  1089-134686.trans.txt
  1089-134686-0000.flac
  1089-134686-0001.flac
```

Use the first example to import an archive you already have. The other commands verify the same installation.

```bash
python scripts/setup_benchmark_datasets.py setup librispeech-test-clean --archive /path/to/test-clean.tar.gz
python scripts/fetch_datasets.py verify --dataset librispeech-test-clean
python scripts/download_datasets.py --dataset librispeech-test-clean --verify
```

An existing split is rechecked and reused. If the original directory was manually unpacked or fails verification, add `--force` to the setup command with a verified source. The installer stages a complete replacement first and retains the old directory under a separate name. Inspect the printed backup path before deciding when to remove it. An older download under `asr/librispeech-<split>` can be kept while installing the verified copy. The runner reads the canonical location above.

## Running benchmarks

```bash
export SLOWER_WHISPER_MODEL=base
export SLOWER_WHISPER_DEVICE=cpu
export SLOWER_WHISPER_COMPUTE_TYPE=float32
export SLOWER_WHISPER_LANGUAGE=en
uv run --locked slower-whisper benchmark run --track asr \
  --dataset librispeech-test-clean --output benchmark-results/test-clean.json
uv run --locked slower-whisper benchmark run --track streaming \
  --dataset librispeech --split dev-other --limit 5 --output benchmark-results/dev-other.json
```

The benchmark CLI accepts either `--dataset librispeech-test-clean` or `--dataset librispeech --split test-clean`. The short splits `test` and `dev` refer to their clean variants. The result includes the split, the manifest digest when staged and a digest of the ordered selection. Refer to the [benchmark guide](BENCHMARKS.md) for normalization, timing, metrics and reference requirements. Smoke and LibriSpeech scores are separate.

From GitHub Actions, select the manual **Benchmark** workflow, set the dataset to `librispeech`, choose a split and select `asr`, `streaming` or `all`. That run downloads one verified archive and processes five recordings by default. Regular PRs use only the small synthetic selection.

## Citation

If you use LibriSpeech in your research, cite:

```bibtex
@inproceedings{panayotov2015librispeech,
  title={Librispeech: an ASR corpus based on public domain audio books},
  author={Panayotov, Vassil and Chen, Guoguo and Povey, Daniel and Khudanpur, Sanjeev},
  booktitle={2015 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  pages={5206--5210},
  year={2015},
  organization={IEEE}
}
```
