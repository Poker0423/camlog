# Docker

One CPU-only image runs the `camlog` CLI ([cli.md](cli.md)), so you can try it without installing Python or
PyTorch. It has no GPU support and cannot train. To reproduce the training, use `make reproduce`
([REPRODUCE.md](REPRODUCE.md)).

## Build

```bash
docker build -t camlog .
docker run --rm camlog --help
```

The `Dockerfile` has two stages:

- **Builder** (`python:3.12-slim` with git): creates a venv in `/opt/venv` and installs PyTorch 2.15.0 and
  torchvision 0.29.2 from the PyTorch CPU wheel index. This is the stack of the recorded runs, minus CUDA. It then
  installs `cameralogbench` from its repository at the pinned commit (`BENCH_REF`, the same as in the Makefile)
  and `camlog[model,demo]`.
- **Runtime** (`python:3.12-slim`): holds the venv and `/app` (the package and `pyproject.toml`). It runs as
  the non-root user `camlog` (uid 1000, home `/home/camlog`), with `ENTRYPOINT ["camlog"]` and working
  directory `/data`.

Build arguments: `PYTHON_VERSION` (default `3.12`), `TORCH_VERSION`, `TORCHVISION_VERSION`, `TORCH_INDEX`,
`BENCH_REF` and `CAMLOG_EXTRAS` (default `model,demo`, comma-separated extras from `pyproject.toml`; use
`--build-arg CAMLOG_EXTRAS=model` for a CLI-only image without gradio).
`tests/test_docker.py` checks that these values and every `COPY` path agree with the repository.

camlog is installed in editable mode from `/app`. The dev-calibrated abstain threshold ships inside the package
(`camlog/weights.json`), so `predict --abstain-threshold auto` behaves as outside Docker: it applies when the
three published checkpoints are loaded ([cli.md](cli.md#abstaining)).

When the install was replayed in a plain venv on 2026-12-01, the venv took about 1.4 GB on disk. About 0.8 GB of
that is the CPU build of torch. That figure is for `CAMLOG_EXTRAS=model`. The `demo` extra (gradio, matplotlib and the packages they pull
in) added about 0.25 GB to the site-packages of the development venv on the same day; the image with the new
default has not been built here (no Docker daemon), so its total size is unmeasured.

## Run `predict`

**The checkpoints are not in the image.** They are assets of the GitHub release v0.1.0
([model card](MODEL_CARD.md#download)). The simplest way is to download them once on the host and mount the
cache read-only at the container user's cache directory (`/home/camlog/.cache/camlog`), where `predict` and
`demo` look by default:

```bash
camlog fetch-weights --all          # on the host, into ~/.cache/camlog (or run it in the container, below)
cd my_frames/                       # p25.png p50.png p75.png, or a video
docker run --rm \
    -v "$PWD:/data:ro" \
    -v ~/.cache/camlog:/home/camlog/.cache/camlog:ro \
    camlog predict *.png
```

Without camlog on the host, let the container download them into a host directory (it runs as uid 1000, so the
directory must be writable for that user):

```bash
mkdir -p ~/.cache/camlog
docker run --rm -v ~/.cache/camlog:/home/camlog/.cache/camlog camlog fetch-weights --all
```

Any other checkpoint works too: mount it and point `CAMLOG_CKPT` at it, or pass `--ckpt`
(`-v /path/to/checkpoints:/models:ro -e CAMLOG_CKPT=/models/camera_both.pt`).

The frames directory is mounted at `/data`, the container's working directory. Your shell expands `*.png` to
relative names on the host, and those names then resolve inside the mount. An absolute pattern such as
`/data/*.png` would not work: the host shell expands it on the host, where `/data` does not exist, and `camlog`
receives the pattern unexpanded.

For the seed ensemble, list several checkpoints, separated by `:`:
`-e CAMLOG_CKPT=/models/camera_both.pt:/models/camera_both_s1.pt:/models/camera_both_s2.pt`. Add `--json` for
machine-readable output.

Commands that need no checkpoint:

```bash
docker run --rm camlog curves                   # supported curves and their code values
docker run --rm camlog predict --help
```

## Run the web demo

`camlog demo` ([cli.md](cli.md#camlog-demo)) serves a local web page on port 7860. Inside the container it must
bind to all interfaces (`--host 0.0.0.0`); publish the port on the host's loopback only:

```bash
docker run --rm -p 127.0.0.1:7860:7860 \
    -v ~/.cache/camlog:/home/camlog/.cache/camlog:ro \
    camlog demo --host 0.0.0.0
# then open http://localhost:7860
```

Without a checkpoint the demo still starts and runs the formula check only. The image sets
`GRADIO_ANALYTICS_ENABLED=False`.

## Not included

- **GPU or training.** There is no CUDA, and the image has no training data.
- **The LLM agents** (`camlog agent`). They call the Claude Code / Codex CLIs, which the image does not contain.
