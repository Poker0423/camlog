## What and why

<!-- One or two sentences: what changes, and the problem it solves. Link the issue if there is one. -->

## How it was verified

- [ ] `ruff check camlog tests scripts` and `pytest -q` pass (CPU, no dataset)
- [ ] New behaviour has a test (tiny synthetic fixture; `@pytest.mark.data` / `@pytest.mark.gpu` if it needs either)
- [ ] Every new number in the docs is produced by code in the repo from a recorded run (file cited)

## Checklist

- [ ] No benchmark frames, annotations or split files (CameraLogBench is CC BY-NC 4.0), checkpoints or secrets
  are committed
- [ ] Paths are configurable (CLI argument or environment variable), not hard-coded
- [ ] The official test slice was not used for tuning (dev split only)
