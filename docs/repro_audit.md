# Fresh-clone reproducibility audit (2026-12-01)

The question: can a newcomer who has only the repository and the README get from `git clone` to the small-slice
check, using only commands from `README.md` and `docs/REPRODUCE.md`? The steps below were followed literally,
in a fresh clone with a fresh venv and empty pip and Hugging Face caches, without the project's environment
variables (`CAMLOG_DATA_ROOT` and friends were unset). Every friction point was fixed in the repository. A second
fresh clone, made after the fixes, was then taken through the same path.

**Result: yes.** Both fresh clones passed `make reproduce-small` with documented commands only. The second clone
used the corrected commands and a dataset copy that the first clone had downloaded with the documented script.

Machine: Xeon Gold 6530 (128 logical CPUs; no CPU limit was set, `WORKERS=8`), Linux, Python 3.12.3 from the
system. The GPU was not used. Timings are wall-clock times from `time`, from single runs, and depend on the
network and the CPU.

## Steps and timings

Clone 1 is the repository before the fixes (commit `7bdc775`). Clone 2 includes them.

| step | command | clone 1 | clone 2 |
|---|---|---|---|
| clone + venv | `git clone`, `python -m venv .venv` | 3 s | 3 s |
| install | `make setup` (clone 1: PyPI's default PyTorch) / `make setup TORCH_INDEX=https://download.pytorch.org/whl/cpu` (clone 2) | 3 min 13 s, venv 6.1 GB, OpenCV downloaded twice | 1 min 21 s, venv 1.6 GB |
| tests | `make test` | 296 passed, 3 deselected, 16 s | 298 passed, 3 deselected, 15 s |
| lint | `make lint` | pass | pass |
| dataset | clone 1: `scripts/download_data.py --data-root data/CameraLogBench` (what `make data-bench` now runs) / clone 2: `make data-bench DATA_ROOT=<clone 1's copy>` | DOWNLOAD_TIME | VERIFY_TIME |
| split | `make split` | PASS (sha256 of both files) | (inside reproduce-small) |
| small slice | `make reproduce-small` (no checkpoint) | PASS, 9 s | NOCKPT2 |
| small slice + specialist | `make reproduce-small CKPT=…/camera_both/ckpt.pt` | PASS, 39 s, agreement 1.000 | CKPT2 |
| predict | `camlog predict frames/real/R002/p{25,50,75}.webp --ckpt …` | 5 s, output identical to the example in `docs/cli.md` | |
| demo | `camlog demo` | page served (HTTP 200) within 30 s; formula-only mode without a checkpoint | |
| docs tables | `make agent-results analysis figures report-tables` | 17 s; `docs/stats/*.{md,json}` and the four PNGs in `docs/figures/` byte-identical | |

Notes on the rows:

- **Checkpoint.** The recorded checkpoints are not published yet, so a real newcomer can run only the first
  `reproduce-small` row. The audit used the recorded `camera_both` checkpoint, read from the experiment folder, to
  check the specialist row as well; it passed with every answer identical (specialist inference 25.9 s on the
  CPU in bf16).
- **predict.** On dev clip R002 (gold ARRI LogC3) the CLI abstains with best guess `fuji_flog2`, p = 0.408 against
  the threshold 0.438, the same table as in `docs/cli.md`. With all three seeds (`--json`) it also abstains
  (confidence 0.433). Without a checkpoint it exits with code 2 and a message naming the three ways to supply
  one.
- **Docs tables.** The analysis needs the formula baseline on real_test and the specialist predictions, which are
  not in the repository (see Problem 4). The audit copied the recorded files into the clone's `runs/` and
  rebuilt the tables from them; nothing was rerun on the test slice.
- The 3 deselected tests are the `data` / `gpu` ones, which the default run skips by design.

## Problems found and fixes

1. **`make setup` downloaded OpenCV twice.** The `setup` target ran two `pip install` commands. The first
   installed `cameralogbench`, whose `opencv-python-headless>=4.9` pulled OpenCV 5.1; the second installed camlog,
   whose `<5` pin uninstalled it again for 4.14. *Fix:* one `pip install` call for both, so pip resolves them
   together (`Makefile`). Clone 2 installed OpenCV 4.14 once and uninstalled nothing.
2. **A CPU-only newcomer got a 6 GB venv.** PyPI's default PyTorch wheel brings the CUDA libraries, even though
   `reproduce-small`, `predict` and the tables run on the CPU. The workaround (install CPU PyTorch first) was in
   CI and CONTRIBUTING but not in the README. *Fix:* `make setup TORCH_INDEX=https://download.pytorch.org/whl/cpu`
   (new `TORCH_INDEX` variable), documented in the README, `docs/REPRODUCE.md` and CONTRIBUTING. 1.6 GB instead of
   6.1 GB, and less than half the install time.
3. **No documented way to get only the benchmark.** `reproduce-small` needs CameraLogBench (3.3 GB), but the only
   documented download, `make data`, also fetches the Poly Haven HDRIs and cuts the training crops (about 11 GB
   more, plus CPU time). *Fix:* a `make data-bench` target (CameraLogBench only, verified), used in the setup and
   `reproduce-small` instructions.
4. **`make analysis` ended in a Python traceback** (`FileNotFoundError: runs/test/test__formula.jsonl`) when its
   inputs were missing, and the docs did not say which inputs the tables need. *Fix:* `analysis` and `figures`
   now check their inputs first and list the missing files with the targets that create them (`make baseline`,
   `make train eval`); a new section "Rebuilding the docs tables" in `docs/REPRODUCE.md` explains the inputs.
   Test: `tests/test_reproduce.py::test_analysis_names_its_missing_inputs_instead_of_a_traceback`.
5. **README quick start had no runnable example.** `camlog predict p25.png p50.png p75.png` named files a
   newcomer does not have. *Fix:* the command now uses the three CC0 example frames shipped in
   `camlog/demo/examples/`; `make test` was added to the quick start, and the redundant `PYTHON=python` dropped.

Not fixed here (in `docs/TODO.md`):

- Without published weights, a newcomer can check only the split and the formula baseline, and `camlog predict`
  refuses to run (the demo falls back to the formula check). The TODO proposes the same fallback for `predict`.
- Rebuilding the specialist rows of `docs/stats/` needs GPU training until the checkpoints, or their label-free
  predictions, are published.
- `sync.sh` at the repository root is a personal deploy helper that a newcomer cannot use.

Harmless messages a newcomer will see: Hugging Face warns about unauthenticated requests during the download
(an `HF_TOKEN` is optional; the download worked without one), and `make split` ends with
`reproduce-small: PASS (not checked: formula, specialist)`, because it runs only the split check.

## How to repeat this audit

```bash
git clone <repo> camlog && cd camlog
python -m venv .venv && . .venv/bin/activate
make setup TORCH_INDEX=https://download.pytorch.org/whl/cpu
make test
make data-bench
make reproduce-small                              # + CKPT=path/to/camera_both/ckpt.pt once the weights are out
```

The scratch folder of this audit (both clones, venvs, caches and the downloaded dataset) was deleted afterwards.
The logs behind the numbers above (install, tests, download, `reproduce-small` with its `check.json`, tables) were
kept in `runs/repro_audit_20261201/` next to the other experiment outputs (not shipped).
