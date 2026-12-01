# Demo video: shot list and voice-over script

The media in this directory are recorded by code, with no voice-over:

| file | what | made by |
|---|---|---|
| `demo.mp4` | the web demo (`camlog demo`), 1920x1080, H.264, 81.6 s, burned-in captions | `scripts/record_demo.py` |
| `demo.gif` | the first example only (5.0 s to 46.8 s of the video), 960 px wide, for the README | `scripts/record_demo.py` |
| `terminal.gif` | `camlog predict` on two example clips, 17.9 s | `scripts/record_terminal.py` |
| `demo_manifest.json` | the shot list with start / end times and captions, and the app's decisions | `scripts/record_demo.py` |

Re-record all of them with `make demo-media` (needs `pip install -e ".[model,demo,record]"`,
`playwright install chromium` and ffmpeg). The specialist is the three-seed ensemble (`camera_both`, `_s1`,
`_s2`) with the dev-calibrated abstain threshold, as in `camlog predict`. Durations above are from `ffprobe`.

The clips shown are camlog's own renders of CC0 Poly Haven panoramas (`camlog/demo/examples/LICENSE.md`), not
CameraLogBench data. They were chosen before the specialist was run on them and were not re-rolled afterwards.
The specialist gets two of the three wrong; the script says so, because that is the point of the abstention and
formula evidence.

## Plan for a 2-minute cut

`demo.mp4` (0:00 to 1:22) + `terminal.gif` (1:22 to 1:40) + an end card held for 20 s (1:40 to 2:00). The
script below runs about 300 words, which is 2 minutes at a calm 150 words per minute. The times are from
`demo_manifest.json`; if you re-record, check them there. Every result named in the script (a decision, a
count of ruled-out curves) is in that manifest's `examples` block.

## Shot list and script

| time | on screen | voice-over |
|---|---|---|
| 0:00 to 0:05 | Title and intro text of the app. | "Log footage looks flat and grey, and to grade it you need to know which Log curve the camera used: S-Log3, LogC3, and so on. Metadata gets lost. camlog tries to tell from the pixels alone." |
| 0:05 to 0:12 | Upload panel; the `piazza_slog3` example is clicked and its three frames appear. | "You give it one to three frames, or a short clip. These examples are not benchmark data: camlog rendered them itself, from public-domain HDR panoramas, with the vendors' published formulas." |
| 0:12 to 0:22 | The decision for the first clip. | "This clip was rendered with Sony S-Log3. The specialist, a small network trained only on synthetic renders, says Canon C-Log2, above its abstain threshold. So it is confident, and wrong." |
| 0:22 to 0:30 | Probability chart and formula-evidence table. | "That is why camlog never shows the ranking alone. Next to it is a formula check: decode the frame with each curve, and see whether the shadows fall below that curve's black level, or the colours turn into negative or impossible light. Here, nothing is ruled out. Passing proves nothing." |
| 0:30 to 0:38 | Waveform and RGB histogram with the top curve's black, grey and white levels. | "The waveform shows what a colourist would look at: code values, with the black, 18 percent grey and 90 percent white levels the top curve predicts." |
| 0:38 to 0:47 | The middle frame decoded with each of the top three curves. | "And you can decode the frame with each candidate. Every preview goes through the same display transform, so differences in contrast and colour come from the curve alone." |
| 0:47 to 0:59 | The `pines_display` example: an image that is not Log. | "Second clip: a normal display image, not Log at all. The specialist says 'not Log', and the formulas back it up: they rule out 14 of the 15 Log curves, because decoded with those curves, its shadows fall below their black level or its colours become impossible." |
| 0:59 to 1:17 | The `cafe_logc3` example: decision, then the decoded previews. | "Third clip, ARRI LogC3. The specialist picks DJI D-Log, with LogC3 second, and the formula check rules out nothing. On real footage its accuracy is lower still. The specialist is a hint; the formulas are evidence; and when the evidence is thin, the honest answer is 'undetermined'." |
| 1:17 to 1:22 | End card of the app: install and launch command. | "All of this runs on a CPU, in seconds, with no language model." |
| 1:22 to 1:40 | `terminal.gif`: `camlog predict` on two of the clips. | "The same analysis is a command-line tool: camlog predict prints the ranking, the per-frame probabilities and the formula check, or JSON for scripts." |
| 1:40 to 2:00 | End card (your own): repository link, "Apache-2.0", "camlog demo". | "The code, the benchmark evaluation and the training recipe are in the repository. The data used to train the specialist is public domain; the benchmark itself is CC BY-NC and is never redistributed." |

## Recording notes

- The captions are burned in. If you prefer to subtitle the voice-over instead, set every caption in
  `scripts/record_demo.py` to an empty string and re-record.
- The hold time of each shot is the second argument of `rec.shot(...)` / `rec.hold(...)`. Lengthen the holds
  rather than speeding up the voice-over, but keep `demo.mp4` at 90 s or less (the script checks this).
