# `camlog` command line

`camlog` suggests which Log curve a camera recorded, using a few frames or a video. It makes no LLM calls and
runs on a CPU in a few seconds.

```bash
pip install -e '.[model]'          # in a clone; [model] adds PyTorch (cameralogbench: see the README)
camlog fetch-weights --all         # the 3 published checkpoints (Apache-2.0, sha256-checked) into ~/.cache/camlog
camlog predict p25.webp p50.webp p75.webp      # uses the cached checkpoints; or --ckpt PATH ...
camlog predict clip.mov            # uses the frames at 25 / 50 / 75 % of the clip
camlog predict clip.mov --formula-only   # no checkpoint or PyTorch needed: the formula check alone
camlog curves                      # supported curves with their code values for black, 18 % grey and 90 % white
camlog demo                        # local web app (pip install -e '.[model,demo]'), see below
camlog train | analyse | agent ... # run the module CLIs camlog.train / camlog.analysis / camlog.agent_cli
```

`python -m camlog ...` works the same as `camlog ...`. To run the CLI without installing it, use the CPU Docker
image: `docker build -t camlog .`, then `docker run --rm camlog --help` ([DOCKER.md](DOCKER.md)).

## `camlog predict`

All the inputs are treated as one clip from one camera. The output combines two independent checks:

- **Specialist probabilities.** The specialist is a classifier trained only on synthetic renders of the vendors'
  formulas. A clip's probability is the softmax of the mean per-frame log-probability, the same rule as
  `camlog.train`. If you pass several checkpoints (`--ckpt a.pt b.pt c.pt`), they act as a seed ensemble: the
  CLI averages the per-checkpoint clip probabilities, the same rule as `camlog.selective`. The table shows the
  top `--top K` classes, with each class's probability for every frame.
- **Formula check** (`camlog.measure.candidate_check`). Each frame is decoded with each published curve. A curve
  is *ruled out* if decoding puts the frame's shadows below that curve's black level, or gives negative or
  imaginary light. The table reports how many frames rule each curve out. A curve that passes is only *not
  excluded*; passing does not show it is the right curve. `--no-check` skips this step.

`--json` prints the same result as JSON. Its keys are `prediction`, `top_class`, `confidence`, `abstained`,
`abstain_threshold`, `threshold_source`, `frames`, `checkpoints`, `top`, `probs` and `formula_check`.
`tests/test_cli.py` checks this schema.

Example on a real dev clip (`frames/real/R002/p{25,50,75}.webp` of CameraLogBench, gold label ARRI LogC3), with
the three published checkpoints in the cache (`camlog fetch-weights --all`; the same files as
`runs/model/camera_both{,_s1,_s2}/ckpt.pt`):

```text
3 frame(s), specialist ensemble of 3 checkpoint(s)
Prediction: undetermined  (best guess fuji_flog2, p = 0.433 < abstain threshold 0.438)
Abstain threshold from camlog/weights.json: max softmax of the 3-checkpoint ensemble (camera_both, camera_both_s1, camera_both_s2), 80% dev coverage

rank  curve       vendor    p(clip)  per frame       formula check
1     fuji_flog2  Fujifilm  0.433    0.55 0.43 0.34  pass
2     arri_logc3  ARRI      0.185    0.09 0.19 0.27  pass
3     sony_slog3  Sony      0.095    0.07 0.10 0.11  pass
4     apple_log2  Apple     0.087    0.09 0.08 0.08  pass
5     apple_log   Apple     0.077    0.09 0.08 0.07  pass

Ruled out by the published formulas (frames): red_log3g10 (3/3)
```

On this clip the specialist is wrong (it ranks the gold curve second), and the reject option correctly abstains.
With seed 0 alone (`camlog fetch-weights` without `--all`) the top class is the same (p = 0.408), but `auto`
does not abstain, for the reason explained under [Abstaining](#abstaining).
That is typical. The specialist's accuracy on real footage is low (see [findings_test.md](findings_test.md)),
so treat its ranking as a hint, not an answer.

### Abstaining

`--abstain-threshold T` makes the CLI answer `undetermined` whenever the top probability is below `T`, for any
checkpoints. `none` turns abstention off. The default, `auto`, uses the max-softmax threshold for 80 % dev
coverage that was calibrated on real_dev in task 01 for the three-seed ensemble (`camera_both`, `_s1`, `_s2`).
It ships in the package as [`camlog/weights.json`](../camlog/weights.json), together with the sorted sha256
values of those three checkpoints; the value is copied from `docs/stats/selective_test.json` (the twin of
[selective_test.md](stats/selective_test.md)), and `tests/test_cli.py` checks that the two agree.

`auto` applies the threshold only if the loaded checkpoints are exactly those three files (compared by
sha256, in any order). Otherwise it never abstains, and the output says why (`Abstention off: ...`, and in
`--json` the `threshold_source` field). The reason: a single checkpoint is more confident than the ensemble
mean, so the ensemble's threshold would make it abstain less often than the 80 % target, and for other
checkpoints the number has no calibration at all. Run `camlog fetch-weights --all` (or pass the three files) to
get the calibrated behaviour. On test, even the calibrated threshold answers fewer questions than its target
(see [findings_selective.md](findings_selective.md)).

### Inputs

- **Images**: PNG, JPEG, WebP or TIFF, at 8 or 16 bits, grey or colour; an alpha channel is dropped. The
  specialist sees 8-bit values. For 16-bit files the CLI keeps the high byte, which is how the benchmark frames and
  the training renders were quantised. The formula check reads the full 16 bits. Float images are clipped to
  0..1.
- **Video** (`.mp4 .mov .m4v .mkv .avi .mxf .webm .mts .m2ts`): OpenCV decodes the frames at 25 / 50 / 75 % of
  the clip, which are the benchmark's frame positions. OpenCV decodes to 8 bits, so 10-bit sources lose
  precision.
- Every frame is resized to the model's 384x216 input with area averaging, the same way as in training and
  evaluation.

CPU inference runs in float32. The recorded evaluations (`runs/model/*/preds_*.jsonl`) ran on the GPU under
bfloat16 autocast, so their probabilities differ slightly from the CLI's.

### Checkpoints

The CLI looks for checkpoints in this order:

1. `--ckpt PATH [PATH ...]`
2. `$CAMLOG_CKPT` (separate several paths with `:` for an ensemble)
3. the cache, `~/.cache/camlog/` (or `$XDG_CACHE_HOME/camlog/`): all three seeds `camera_both.pt`,
   `camera_both_s1.pt`, `camera_both_s2.pt` if they are all there, else `camera_both.pt` alone

If none of these exists, the error message points to `camlog fetch-weights` and the other two options.
Checkpoints are loaded with `torch.load(weights_only=True)`, so opening a checkpoint cannot execute code. To
train your own instead, see `camlog train` and [REPRODUCE.md](REPRODUCE.md).

## `camlog fetch-weights`

```bash
camlog fetch-weights               # seed 0 only (camera_both.pt, 47 MB)
camlog fetch-weights --all         # all three seeds: the ensemble the `auto` abstain threshold belongs to
camlog fetch-weights --dest DIR    # somewhere else than the cache (then pass the files with --ckpt)
```

Downloads the specialist checkpoints from the assets of the GitHub release
[v0.1.0](https://github.com/Poker0423/camlog/releases/tag/v0.1.0) (licence Apache-2.0, see the
[model card](MODEL_CARD.md#download)) into the cache that `predict` and `demo` search. It uses only the Python
standard library (`urllib`). Each file is written to a temporary file in the target directory, its sha256 is
compared with the value pinned in `camlog/cli.py` (`WEIGHTS_SHA256`), and only then is it renamed into place;
on a mismatch the download is deleted and the command fails. Files already present with the right hash are
not downloaded again; a file with a wrong hash is replaced. Without a network connection the command fails with
the URL, the expected sha256 and the target path, so you can download the file by hand.

### Without a checkpoint: `--formula-only`

`camlog predict FRAME ... --formula-only` skips the specialist and runs only the formula check, so it needs
neither a checkpoint nor PyTorch. The formula check can rule curves out but cannot rank the ones that pass, so
the prediction is always `undetermined`; the output lists the ruled-out curves (with how many frames rule each
out) and the curves that are not excluded. The `--json` keys are `mode` (`"formula_only"`), `prediction`,
`frames`, `checkpoints` (empty), `not_excluded` and `formula_check`. `--formula-only` cannot be combined with
`--ckpt` or `--no-check`. How much it says depends on the footage: on the two Log demo examples
(`camlog/demo/examples/piazza_slog3_*`, `cafe_logc3_*`) it excludes nothing, while on the display-referred
`pines_display_*` it rules out 14 of the 15 curves on at least one frame.

## `camlog demo`

![camlog demo](demo/demo.gif)

A local web page around `predict` (gradio; `pip install -e '.[model,demo]'`):

```bash
camlog demo        # cached checkpoints (camlog fetch-weights --all); then open http://127.0.0.1:7860
camlog demo --ckpt camera_both.pt camera_both_s1.pt camera_both_s2.pt    # or name them
```

Upload 1-3 frames or one clip, or click one of the three shipped examples. The page shows:

- **the decision**: the specialist's top curve, or `undetermined` below the abstain threshold (same rule, same
  `--abstain-threshold` option and default as `predict`);
- **the specialist probabilities** as a bar chart. Curves that the formula check rules out are grey;
- **the formula evidence per curve**: frames that rule it out, and the check's three "must be ~0" numbers (black
  gap, share of blocks decoding to negative light, share outside the spectral locus);
- **a luma waveform and RGB histogram** in 10-bit code values, with the black, 18 % grey and 90 % white levels
  of the top curve at nominal exposure;
- **"decode with candidate curve"**: the middle frame decoded with each of the top-3 curves to linear light,
  converted to Rec.709 primaries and shown through one fixed display transform (exposure normalised to an 18 %
  log-average, a soft shoulder, sRGB). The caption gives the share of pixels that decode to negative light.

Without a checkpoint (none passed, no `$CAMLOG_CKPT`, nothing in the cache) the demo starts anyway and runs the
formula check only; a checkpoint that is passed but missing is an error. The server binds to `127.0.0.1` unless
you pass `--host` (use `--host 0.0.0.0` in Docker, see [DOCKER.md](DOCKER.md#run-the-web-demo)), and it never
creates a public share link.

The examples (`camlog/demo/examples/`) are camlog renders of three CC0 Poly Haven panoramas from the specialist's
validation split, made with `scripts/make_demo_examples.py`. They are not benchmark data
([LICENSE.md](../camlog/demo/examples/LICENSE.md)). The specialist gets two of the three wrong; the page shows
the curve each clip was rendered with, so you can see it.

A recorded walkthrough (`demo/demo.mp4`, 2:23: the app, then the test-slice results), a terminal recording of `predict` (`demo/terminal.gif`) and a
voice-over script are in [demo/](demo/SCRIPT.md).
