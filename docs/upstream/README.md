# Upstream contributions (drafts)

Contributions prepared for the official benchmark code,
[MediaStorm-Tech/MediaStormBench](https://github.com/MediaStorm-Tech/MediaStormBench) (commit `baf2ab1`, the
`BENCH_REF` of the `Makefile`). **None of them has been submitted.** Opening the issue or PR is left to the
maintainer of camlog.

| draft | what | checked |
|---|---|---|
| [opencv5_exr_issue.md](opencv5_exr_issue.md) + [opencv5_exr.patch](opencv5_exr.patch) | the OpenCV 5 wheels have no OpenEXR, so an EXR test (and `synth/` EXR I/O) fails; pin `<5` and skip the test without the codec | the patch applies with `git apply --check` at `baf2ab1`; upstream suite: 231 passed on OpenCV 4.14.0, 230 passed + 1 skipped on 5.1.0 |
| [tools_tier_pr.md](tools_tier_pr.md) | implement the reserved `tools` tier by porting `camlog/toolloop.py` | design and porting notes only; no upstream code written yet |
