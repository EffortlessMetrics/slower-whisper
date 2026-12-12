# CUDA setup and device checks

The [installed candidate matrix](INSTALLED_PRODUCT.md) covers Linux on Python 3.12 and 3.13 with CPU speech recognition. GPU execution needs separate verification on your target host. A CUDA image build checks packaging. It does not run inference on a GPU.

## Verify the backend

Install a compatible NVIDIA driver and the CUDA and cuDNN libraries required by your installed CTranslate2 build. See the [CTranslate2 installation guide](https://opennmt.net/CTranslate2/installation.html) for version requirements. Inspect the same Python environment that runs transcription.

```bash
nvidia-smi
python -c 'import ctranslate2 as ct; print(ct.__version__, ct.get_cuda_device_count())'
```

For PyTorch-based optional features, check their runtime separately after installing the corresponding extra.

```bash
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
```

Device discovery and model loading are separate steps. Try a small recording under `raw_audio/` in a fresh project directory. Reusing existing output can skip inference.

```bash
slower-whisper transcribe --root . --model base --device cuda --compute-type float16
```

Inspect the preflight banner and the run metadata. With `--device auto`, the CLI selects a device based on backend availability. A fallback to the CPU may change the compute type. For a deliberate CPU control, use a fresh copy of the same input.

```bash
slower-whisper transcribe --root . --model base --device cpu --compute-type int8
```

For the [service](API_SERVICE.md), use `SLOWER_WHISPER_DEVICE=cuda` and a compatible `SLOWER_WHISPER_COMPUTE_TYPE` at startup. Inspect `checks.runtime.selected` and `checks.runtime.attempts` at `/health/ready` before benchmarking. Compare a real file upload with the CPU control.

## Model cache location

Inspect cache paths with `slower-whisper cache --show`. To share model downloads across runs, set `SLOWER_WHISPER_CACHE_ROOT` to a directory writable by the service account. Keep gated weights private. For containers, follow the [Docker guide](DOCKER.md) and ensure the runtime exposes an actual GPU to the process.

## Troubleshooting

- If the host sees the GPU and the container cannot, check the NVIDIA container runtime and device assignment.
- If PyTorch detects CUDA but CTranslate2 cannot load the model, check the CUDA libraries required by the installed CTranslate2 version.
- For out-of-memory failures, measure the peak during transcription. Try a smaller model, fewer concurrent inferences or a supported lower-precision compute type. Each worker can load its own copy of the model.
- If a request fails with 409, compare its settings with the service profile. Change the worker configuration at startup to use a different model or device.

Record the model revision, backend, selected compute type and input duration with each measurement. See [performance guidance](PERFORMANCE.md).
