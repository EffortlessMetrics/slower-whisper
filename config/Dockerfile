# Build through scripts/accept_containers.py from a verified wheel and uv.lock.
FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64 AS python
FROM python AS tools
RUN pip install --no-cache-dir uv==0.12.23

FROM python AS base
RUN apt-get update -o APT::Update::Error-Mode=any && apt-get install -y --no-install-recommends ffmpeg libsndfile1 libgomp1 ca-certificates && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --uid 1000 --user-group appuser && \
    install -d -o appuser -g appuser /cache /data /data/raw_audio
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 \
    SLOWER_WHISPER_CACHE_ROOT=/cache SLOWER_WHISPER_MODEL=base
WORKDIR /data

ARG WHEEL_SHA256
ARG VERSION
ARG SOURCE_COMMIT
LABEL org.opencontainers.image.source="https://github.com/EffortlessMetrics/slower-whisper" \
      org.opencontainers.image.licenses="Apache-2.0 OR MIT" \
      org.opencontainers.image.version=$VERSION \
      org.opencontainers.image.revision=$SOURCE_COMMIT \
      org.effortlessmetrics.wheel.sha256=$WHEEL_SHA256

# Local source development only. Deployment targets have no project checkout.
FROM base AS dev
COPY --from=tools /usr/local/bin/uv /usr/local/bin/uv
RUN apt-get update -o APT::Update::Error-Mode=any && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
USER 1000:1000

FROM base AS api
ARG INSTALL_MODE=api-min
RUN --mount=type=bind,target=/input \
    --mount=type=bind,from=tools,source=/usr/local/bin/uv,target=/usr/local/bin/uv \
    --mount=type=cache,target=/root/.cache/uv \
    sh /input/config/install-wheel.sh api "$INSTALL_MODE" "$WHEEL_SHA256"
ENV SLOWER_WHISPER_DEVICE=cpu SLOWER_WHISPER_COMPUTE_TYPE=int8
USER 1000:1000
EXPOSE 8000
HEALTHCHECK --interval=20s --timeout=6s --start-period=2m --retries=3 \
    CMD ["python", "-I", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/ready', timeout=5).close()"]
ENTRYPOINT ["uvicorn", "transcription.service:app"]
# Reconnect credentials, replay and inference state belong to this process.
CMD ["--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--timeout-graceful-shutdown", "60"]

FROM base AS runtime
ARG INSTALL_MODE=base
ARG DEVICE=cpu
RUN --mount=type=bind,target=/input \
    --mount=type=bind,from=tools,source=/usr/local/bin/uv,target=/usr/local/bin/uv \
    --mount=type=cache,target=/root/.cache/uv \
    sh /input/config/install-wheel.sh "$DEVICE" "$INSTALL_MODE" "$WHEEL_SHA256"
ENV SLOWER_WHISPER_DEVICE=$DEVICE
USER 1000:1000
HEALTHCHECK CMD ["slower-whisper", "--version"]
ENTRYPOINT ["slower-whisper"]
CMD ["--help"]

FROM runtime AS gpu
ENV NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    LD_LIBRARY_PATH=/usr/local/lib/python3.12/site-packages/nvidia/cublas/lib:/usr/local/lib/python3.12/site-packages/nvidia/cudnn/lib:/usr/local/lib/python3.12/site-packages/nvidia/cuda_runtime/lib
RUN test "$SLOWER_WHISPER_DEVICE" = cuda

# The unqualified target stays CPU-only.
FROM runtime AS cli
