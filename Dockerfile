# camlog CLI, CPU only. Build and use: docs/DOCKER.md.
#
#   docker build -t camlog .
#   docker run --rm camlog --help
#   docker run --rm -p 7860:7860 camlog demo --host 0.0.0.0      # the web demo at http://localhost:7860
#
# The specialist checkpoint is NOT in the image: mount it and pass --ckpt or set CAMLOG_CKPT.
# Builder: a venv with CPU-only PyTorch, the official cameralogbench package and camlog. Runtime: the venv, the
# source tree and a non-root user; no compiler, git or pip cache.

ARG PYTHON_VERSION=3.12

FROM python:${PYTHON_VERSION}-slim AS builder

# The stack of the recorded runs (docs/REPRODUCE.md), from the CPU wheel index so no CUDA libraries are pulled in.
ARG TORCH_VERSION=2.15.0
ARG TORCHVISION_VERSION=0.29.2
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
# Commit of github.com/MediaStorm-Tech/MediaStormBench the recorded numbers were computed with (Makefile BENCH_REF).
ARG BENCH_REF=baf2ab1fcbf7f78cb845ac20c30e55b6b1f30459
# camlog extras to install (pyproject.toml [project.optional-dependencies]); `model` = PyTorch for `predict`,
# `demo` = gradio + matplotlib for `camlog demo`. Build with CAMLOG_EXTRAS=model for a CLI-only image.
ARG CAMLOG_EXTRAS=model,demo

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PATH=/opt/venv/bin:$PATH

# git: cameralogbench is not on PyPI and is installed from its repository at BENCH_REF.
# hadolint ignore=DL3008
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv \
    && pip install --index-url "${TORCH_INDEX}" "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}" \
    && pip install "cameralogbench @ git+https://github.com/MediaStorm-Tech/MediaStormBench.git@${BENCH_REF}#subdirectory=CameraLogBench"

WORKDIR /app
COPY pyproject.toml LICENSE ./
COPY camlog ./camlog
# `predict --abstain-threshold auto` reads the dev-calibrated threshold from this report, located relative to the
# package source; the editable install below keeps that layout (a wheel would ship without docs/).
COPY docs/stats/selective_test.md docs/stats/selective_test.json ./docs/stats/
RUN pip install -e ".[${CAMLOG_EXTRAS}]" \
    && python -m compileall -q /app/camlog \
    && camlog --help > /dev/null


FROM python:${PYTHON_VERSION}-slim

LABEL org.opencontainers.image.title="camlog" \
      org.opencontainers.image.description="Identify a camera's Log curve from a few frames (CPU, no LLM)" \
      org.opencontainers.image.licenses="Apache-2.0"

RUN groupadd --gid 1000 camlog \
    && useradd --create-home --uid 1000 --gid 1000 --shell /usr/sbin/nologin camlog

# Same base image and paths as the builder, so the venv's interpreter link and the editable install stay valid.
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /app /app

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# numeric, so runtimes that check runAsNonRoot can verify it without reading /etc/passwd
USER 1000:1000
# Mount the frames here: relative frame names on the command line then resolve inside the mount.
WORKDIR /data
# `camlog demo` (bind it with --host 0.0.0.0 inside the container); no analytics calls from gradio.
ENV GRADIO_ANALYTICS_ENABLED=False
EXPOSE 7860
ENTRYPOINT ["camlog"]
CMD ["--help"]
