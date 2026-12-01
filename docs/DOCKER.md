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
  and `camlog[model]`.
- **Runtime** (`python:3.12-slim`): holds the venv and `/app` (the package, `pyproject.toml`, and the
  abstain-threshold report `docs/stats/selective_test.{md,json}`). It runs as the non-root user `camlog`
  (uid 1000), with `ENTRYPOINT ["camlog"]` and working directory `/data`.

Build arguments: `PYTHON_VERSION` (default `3.12`), `TORCH_VERSION`, `TORCHVISION_VERSION`, `TORCH_INDEX`,
`BENCH_REF` and `CAMLOG_EXTRAS` (default `model`, comma-separated extras from `pyproject.toml`).
`tests/test_docker.py` checks that these values and every `COPY` path agree with the repository.

camlog is installed in editable mode from `/app`, so `predict --abstain-threshold auto` finds the dev-calibrated
threshold in `docs/stats/`, as it does in a repo checkout. A plain wheel install has no `docs/` and never
abstains ([cli.md](cli.md#abstaining)).

When the install was replayed in a plain venv on 2026-12-01, the venv took about 1.4 GB on disk. About 0.8 GB of
that is the CPU build of torch.

## Run `predict`

**The checkpoint is not in the image**, and the weights are not published yet ([REPRODUCE.md](REPRODUCE.md)).
Mount a checkpoint read-only and point `CAMLOG_CKPT` at it, or pass `--ckpt`:

```bash
cd my_frames/                       # p25.png p50.png p75.png, or a video
docker run --rm \
    -v "$PWD:/data:ro" \
    -v /path/to/checkpoints:/models:ro -e CAMLOG_CKPT=/models/camera_both.pt \
    camlog predict *.png
```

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

## Not included

- **The web demo.** It does not exist yet (task 10). When it is added, the image needs its extra
  (`--build-arg CAMLOG_EXTRAS=model,demo`), an `EXPOSE`d port, and a `docker run -p` example here
  ([TODO.md](TODO.md)).
- **GPU or training.** There is no CUDA, and the image has no training data.
- **The LLM agents** (`camlog agent`). They call the Claude Code / Codex CLIs, which the image does not contain.
