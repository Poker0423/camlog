# Fresh-clone reproducibility audit (2026-12-01)

The question: can a newcomer who has only the repository and the README get from `git clone` to the small-slice
check, using only commands from `README.md` and `docs/REPRODUCE.md`? The steps below were followed literally,
in a fresh clone with a fresh venv and empty pip and Hugging Face caches, without the project's environment
variables (`CAMLOG_DATA_ROOT` and friends were unset). Every friction point was fixed in the repository. A second
fresh clone, made after the fixes, was then taken through the same path.

**Result: yes.** The second clone went from `git clone` to a passing `make reproduce-small` with documented
commands only, on a copy of CameraLogBench freshly downloaded by the documented script. It also rebuilt the docs
tables and figures byte for byte. The first clone passed `reproduce-small` too, but hit five friction points on
the way (and the second clone one more); all six are fixed below.

Machine: Xeon Gold 6530 (128 logical CPUs; no CPU limit was set, `WORKERS=8`), Linux, Python 3.12.3 from the
system. The GPU was not used. Times are wall-clock times from `time`, from single runs; they depend on the
network and the CPU. Logs: `runs/repro_audit_20261201/{clone1,clone2}/` (next to the other experiment outputs,
not shipped).

## Steps and timings

Clone 1 is the repository before the fixes (commit `7bdc775`); clone 2 includes them. A dash means the step was
not timed in that clone.

| step | command | clone 1 | clone 2 |
|---|---|---|---|
| clone + venv | `git clone`, `python -m venv .venv` | 3 s | - |
| install | clone 1: `make setup` (PyPI's default PyTorch); clone 2: `make setup TORCH_INDEX=https://download.pytorch.org/whl/cpu` | 3 min 13 s, venv 6.1 GB, OpenCV installed twice | 1 min 21 s, venv 1.6 GB |
| tests | `make test` | 296 passed, 3 deselected, 16 s | 299 passed, 3 deselected, 14 s |
| lint | `make lint` | pass | pass |
| dataset | clone 1: `python scripts/download_data.py --data-root data/CameraLogBench` (what `make data-bench` now runs); clone 2: `make data-bench DATA_ROOT=<clone 1's copy>` | 10 min 16 s: 1997 files, sizes match the Hugging Face listing | 5 s: same check, nothing to download |
| small slice | `make reproduce-small` (no checkpoint) | PASS, 9 s (existing dataset copy) | PASS, 9 s (fresh copy) |
| small slice + specialist | `make reproduce-small CKPT=…/camera_both/ckpt.pt` | PASS, 39 s, agreement 1.000 | PASS, 39 s, agreement 1.000 |
| predict | `camlog predict …/frames/real/R002/p{25,50,75}.webp --ckpt …` | worked (not logged) | 5 s, table identical to the example in `docs/cli.md` |
| demo | `camlog demo` | page served (not logged) | page served (HTTP 200) 3 s after start; formula-only mode without a checkpoint |
| docs tables | `make agent-results analysis figures report-tables` | 17 s, identical (after a manual `make split`) | failed on the missing split (problem 6); after the fix 17 s, identical |

Notes on the rows:

- **Checkpoint.** The recorded checkpoints are not published yet, so a real newcomer can run only the first
  `reproduce-small` row. The audit used the recorded `camera_both` checkpoint, read from the experiment folder,
  to check the specialist row as well. Every answer was identical to the recorded GPU evaluation.
- **predict.** On dev clip R002 (gold ARRI LogC3) the CLI abstains with best guess `fuji_flog2`, p = 0.408 against
  the threshold 0.438. With all three seeds (`--json`) it abstains too (confidence 0.433). Without a checkpoint
  it exits with code 2 and a message naming the three ways to supply one.
- **Docs tables.** "Identical" means byte-identical: `docs/stats/{test,selective_test}.{md,json}`, the four PNGs
  in `docs/figures/`, and the official scorer's CSV against the recorded `runs/test/test_report_opus_med.csv`.
  The analysis needs the formula baseline on real_test and the specialist predictions, which are not in the
  repository (problem 4). The audit copied the recorded files into the clone's `runs/`; nothing was rerun on the
  test slice.
- The test count grew from 296 to 299 because of the three tests added for the fixes. The 3 deselected tests are
  the `data` / `gpu` ones, which the default run skips by design.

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

6. **`make report-tables` failed on a fresh clone** (found in clone 2): it scores `SPLITS/real_test.jsonl`,
   which only `make split` writes; `reproduce-small` writes its split under `SMALL`. *Fix:* a file rule builds
   (and checks) the split when `report-tables` or `baseline` needs it. Test:
   `tests/test_reproduce.py::test_report_tables_builds_a_missing_split_first`.

Not fixed here (in `docs/TODO.md`):

- Without published weights, a newcomer can check only the split and the formula baseline, and `camlog predict`
  refuses to run (the demo falls back to the formula check). The TODO proposes the same fallback for `predict`.
- Rebuilding the specialist rows of `docs/stats/` needs GPU training until the checkpoints, or their label-free
  predictions, are published.
- `sync.sh` at the repository root is a personal deploy helper that a newcomer cannot use (removed in task 13).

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
make reproduce-small                              # + CKPT=path/to/camera_both/ckpt.pt (since v0.1.0: camlog fetch-weights)
```

The scratch folder of this audit (both clones, venvs, caches and the downloaded dataset) was deleted afterwards.
The logs behind the numbers above (install, tests, download, `reproduce-small` with its `check.json`, predict,
demo, tables) are in `runs/repro_audit_20261201/`.
