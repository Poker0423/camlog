# Demo video: shot list and voice-over script

The media in this directory are recorded by code, with no voice-over:

| file | what | made by |
|---|---|---|
| `demo.mp4` | 1920x1080, H.264, 143.3 s, burned-in captions: the web demo (`camlog demo`, 0:00 to 1:16), then the test results on the project page (1:16 to 2:23) | `scripts/record_demo.py` |
| `demo.gif` | the first example only (5.0 s to 46.8 s of the video), 960 px wide, for the README | `scripts/record_demo.py` |
| `terminal.gif` | `camlog predict` on two example clips, 18.1 s | `scripts/record_terminal.py` |
| `demo_manifest.json` | the shot list with start / end times and captions, every number a caption quotes with its `docs/numbers.yml` key, and the app's decisions and top-3 per example | `scripts/record_demo.py` |

Re-record all of them with `make demo-media` (needs `pip install -e ".[model,demo,record,dev]"`,
`playwright install chromium` and ffmpeg; it first checks that `docs/site/` is current, because the results
part films that page). The specialist is the three-seed ensemble (`camera_both`, `_s1`, `_s2`) with the
dev-calibrated abstain threshold, as in `camlog predict`. Durations above are from `ffprobe` and the manifest;
sizes: `demo.mp4` 8.3 MB, `demo.gif` 4.2 MB, `terminal.gif` 0.8 MB, all committed (the recorder refuses an MP4
above 10 MB or a GIF above 8 MB).

Nothing on screen is typed in by hand. Captions about an example quote the app's own output; captions with a
benchmark number are filled from `docs/stats/` through `docs/numbers.yml`, the same resolver as the project
page, and `tests/test_demo_media.py` fails when a regenerated statistic no longer matches the video. The agent
transcript is the `expert_win` case of `docs/stats/site_traces.json` (the first case of that category in the
seeded error gallery, not hand-picked); the frames the agent saw are not shown, because CameraLogBench is
CC BY-NC 4.0.

The clips in the app part are camlog's own renders of CC0 Poly Haven panoramas
(`camlog/demo/examples/LICENSE.md`), not CameraLogBench data. They were chosen before the specialist was run on
them and were not re-rolled afterwards. The specialist gets two of the three wrong; the script says so, because
that is the point of the abstention and formula evidence.

## Plan for a 3-minute cut

`demo.mp4` (0:00 to 2:23) + `terminal.gif` (2:23 to 2:41) + an end card held for 10 s (2:41 to 2:51). The
script below runs about 420 words, which fits at a calm 150 words per minute. The times are from
`demo_manifest.json`; if you re-record, check them there. Every result named in the script is in that manifest
(`examples` for the clips, `numbers` per shot for the benchmark), and the benchmark numbers carry
`num:` markers that `tests/test_docs_numbers.py` checks against `docs/stats/`.

## Shot list and script

| time | on screen | voice-over |
|---|---|---|
| 0:00 to 0:05 | Title and intro text of the app. | "Log footage looks flat and grey, and to grade it you need to know which Log curve the camera used: S-Log3, LogC3, and so on. Metadata gets lost. camlog tries to tell from the pixels alone." |
| 0:05 to 0:12 | Upload panel; the `piazza_slog3` example is clicked and its three frames appear. | "You give it one to three frames, or a short clip. These examples are not benchmark data: camlog rendered them itself, from public-domain HDR panoramas, with the vendors' published formulas." |
| 0:12 to 0:22 | The decision for the first clip. | "This clip was rendered with Sony S-Log3. The specialist, a small network trained only on synthetic renders, says Canon C-Log2, above its abstain threshold. So it is confident, and wrong." |
| 0:22 to 0:30 | Probability chart and formula-evidence table. | "That is why camlog never shows the ranking alone. Next to it is a formula check: decode the frame with each curve, and see whether the shadows fall below that curve's black level, or the colours turn into impossible light. Here, nothing is ruled out." |
| 0:30 to 0:38 | Waveform and RGB histogram with the top curve's black, grey and white levels. | "The waveform shows what a colourist would look at: code values, with the levels the top curve predicts." |
| 0:38 to 0:47 | The middle frame decoded with each of the top three curves. | "And you can decode the frame with each candidate, through the same display transform." |
| 0:47 to 0:59 | The `pines_display` example: an image that is not Log. | "A normal display image: the specialist says 'not Log', and the formulas rule out 14 of the 15 Log curves." |
| 0:59 to 1:16 | The `cafe_logc3` example: decision, then the decoded previews. | "ARRI LogC3: the specialist picks DJI D-Log, with LogC3 a close second, and the formula check rules out nothing. The specialist is a hint; the formulas are evidence." |
| 1:16 to 1:21 | Project page: headline tiles. | "How good is it on real cameras? We ran the held-out test slice of CameraLogBench once: 265<!-- num:test_n_log --> Log clips." |
| 1:21 to 1:31 | The approach diagram: the two tracks. | "Two tracks. The specialist never sees a real frame. The agents, Claude Opus 5.5 and GPT-6.2 Sol, get the official question and a hermetic tool server: first the frames only, then measurement tools, then the specialist as one more tool." |
| 1:31 to 1:40 | Accuracy chart with confidence intervals. | "The specialist alone gets 0.170<!-- num:acc_specialist --> of Log clips right, on a CPU, against 0.087<!-- num:acc_formula --> for fitting the formulas directly." |
| 1:40 to 1:49 | Headline table: the Opus rows. | "Opus with frames only: 0.104<!-- num:acc_opus_view -->. With measurement tools: 0.166<!-- num:acc_opus_full -->. With the specialist as a tool: 0.230 [0.185, 0.279]<!-- num:acc_opus_expert -->, its best arm." |
| 1:49 to 1:57 | Headline table: the Sol rows. | "GPT-6.2 Sol with the same tools: 0.223<!-- num:acc_sol_expert -->. On identical prompts the difference is +0.011 [-0.026, +0.049]<!-- num:r0_pair_sol_opus_expert -->: no difference detected between the two vendors' models, though the interval allows a small gap either way." |
| 1:57 to 2:10 | A recorded Opus transcript, tool call by tool call. | "Here is one recorded run. Opus measures the frame first, then asks the specialist, which says C-Log2. It looks at the frame, checks the formulas, measures again and answers Apple Log, correctly. Across the test slice, when Opus and the exact checkpoint it consulted disagree, Opus is right on 47<!-- num:expert_disagree_llm_right --> calls and the specialist on 9<!-- num:expert_disagree_specialist_right -->." |
| 2:10 to 2:19 | The findings list. | "The honest bottom line: the best system is right on fewer than a quarter of Log clips. The task is far from solved, and the report says where it fails." |
| 2:19 to 2:23 | Page top; install command in the caption. | "Everything you saw runs from the repository." |
| 2:23 to 2:41 | `terminal.gif`: `camlog predict` on two of the clips. | "The same analysis is a command-line tool: camlog predict prints the ranking, the per-frame probabilities and the formula check, or JSON for scripts." |
| 2:41 to 2:51 | End card (your own): repository link, "Apache-2.0", "camlog demo". | "Code, report and training recipe are in the repository. The training data is public domain; the benchmark is CC BY-NC and is never redistributed." |

## Recording notes

- The captions are burned in. If you prefer to subtitle the voice-over instead, set every caption in
  `scripts/record_demo.py` to an empty string and re-record; keep the `{{num:...}}` placeholders' numbers in the
  manifest, which `tests/test_demo_media.py` checks.
- The hold time of each shot is the second argument of `rec.shot(...)` / `rec.hold(...)`. Lengthen the holds
  rather than speeding up the voice-over, but keep `demo.mp4` at 150 s or less (the script checks this) so the
  narrated cut stays under 3 minutes.
- A caption must fit the 1920 px frame at 34 px; the recorder measures each one and stops if it does not.
