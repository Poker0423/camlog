# Draft issue: `test_prep_one_normalises_to_key` fails with OpenCV 5 (no OpenEXR in the PyPI wheels)

Status: **draft, not submitted.** Target: MediaStorm-Tech/MediaStormBench, `CameraLogBench/`. Patch:
[`opencv5_exr.patch`](opencv5_exr.patch) (applies with `git apply` at the repository root).

---

**Title:** CameraLogBench: EXR test fails and `synth/` cannot read or write EXR with opencv-python-headless 5.x

**What happens**

With a fresh install, `pip install ./CameraLogBench` resolves `opencv-python-headless>=4.9` to the newest
release, 5.1.0. One test then fails:

```
tests/test_synth.py::test_prep_one_normalises_to_key
>       assert cv2.imwrite(str(src), img, [cv2.IMWRITE_EXR_TYPE, cv2.IMWRITE_EXR_TYPE_FLOAT])
E       cv2.error: OpenCV(5.1.0) /io/opencv/modules/imgcodecs/src/loadsave.cpp:1091: error: (-2:Unspecified error)
        could not find a writer for the specified extension in function 'imwrite_'
1 failed, 230 passed
```

**Cause**

The opencv-python-headless 5.0.0 and 5.1.0 wheels are built without OpenEXR. `cv2.getBuildInformation()` reports
`OpenEXR: NO`, and `cv2.haveImageWriter(".exr")` is `False` even with `OPENCV_IO_ENABLE_OPENEXR=1`. In the 4.x
wheels (checked: 4.14.0) the codec is compiled in and enabled by that variable, which `synth/generate.py` and
`synth/prep_linear.py` set before importing `cv2`.

This affects more than the test: `prep_linear` writes `.exr` files and `generate.load_linear_rgb` reads them, so
the synthetic-scene pipeline (`--source linear_dir`) cannot run on an OpenCV 5 wheel either.

**Environment**

Linux x86_64, Python 3.12.3, numpy 2.5.5, pytest 9.2.0, repository at commit `baf2ab1`.

| opencv-python-headless | `OpenEXR` in build info | `haveImageWriter(".exr")` | test suite |
|---|---|---|---|
| 4.14.0.94 | YES (enabled by `OPENCV_IO_ENABLE_OPENEXR=1`) | True | 231 passed |
| 5.0.0.93 | NO | False | not run |
| 5.1.0.95 | NO | False | 1 failed, 230 passed |

**Reproduce**

```bash
python -m venv /tmp/v && /tmp/v/bin/pip install "opencv-python-headless==5.1.0.95" numpy pytest imageio-ffmpeg
cd CameraLogBench && /tmp/v/bin/python -m pytest -q tests/test_synth.py::test_prep_one_normalises_to_key
```

**Proposed fix** (the attached patch)

1. Pin `opencv-python-headless>=4.9,<5` in `pyproject.toml` and `requirements.txt`, with a comment saying why,
   until an OpenCV 5 wheel ships the EXR codec again. With the pin, pip resolves 4.14.0.94 (checked with
   `pip install --dry-run` in an environment that already had 5.0).
2. Skip `test_prep_one_normalises_to_key` with a clear reason when `cv2.haveImageWriter(".exr")` is `False`, so
   an OpenCV build without EXR (a 5.x wheel, or a system OpenCV built without OpenEXR) shows a skip instead of
   a codec error.

Results with the patch: 231 passed on OpenCV 4.14.0; 230 passed and 1 skipped on OpenCV 5.1.0, with the skip
reason "this OpenCV build has no OpenEXR codec (e.g. the opencv-python-headless 5.x wheels)".

Not in the patch: to support OpenCV 5 for EXR I/O, the project could read and write EXR with a library other
than OpenCV. That adds a dependency, so the patch leaves the choice to the maintainers.
