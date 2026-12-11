# Recorded agent results (model outputs only)

These are the recorded LLM-agent runs behind the report. With them, the analysis can be reproduced without paying
for model calls. Each run is stored as two files, written by `python -m camlog.results export`:

- `agent/NAME.jsonl` (plain text): one line per call to the `curve` question, in the official runner's record
  format (`cameralogbench.eval.runner`). Every clip has these calls, always with all 17 options. The lines are
  sorted by question, not by completion time, and carry no timestamp.
- `agent/NAME.sealed` (AES-256-GCM): the calls to the benchmark's `curve_absent` probe, plus the original order
  and the timestamps of all calls.

Why the split: CameraLogBench is CC BY-NC 4.0 and its labels are not redistributed here. The fields copied from
its annotations (`gold`, `accept_ids`, `twin_of`, `item_meta`, `correct`, `top2_hit`) are removed. The
`curve_absent` probe, however, exists only for Log clips, and its options are the curve options minus the clip's
true curve. Its records (option list, `request_hash`, image hashes, even their presence and timing) would
therefore reveal the label of every clip. They are encrypted with a key derived from the gold curves of the run's
clips (`camlog.results.derive_key`). Anyone with the dataset can decrypt them, and nobody without the labels can.
Also removed: the raw reply text when it parsed (`parsed` holds the same answer) and the nested parts of `usage`.
No benchmark image is included.

| run | model, effort | arms | calls (plain + sealed) | split |
|---|---|---|---|---|
| `test__opus_med` | Claude Opus 5.5, medium | view, full, expert | 3528 (1938 + 1590) | real_test (held out, run once) |
| `test__sol_med` | GPT-6.2 Sol, medium | expert, full, view (view incomplete) | 1607 (879 + 728) | real_test (held out, one option order) |
| `test__opus_high` | Claude Opus 5.5, high | expert, full, view | 3528 (1938 + 1590) | real_test (follow-up after the main evaluation, nothing selected) |
| `test__opus_low` | Claude Opus 5.5, low | expert | 2868 (1516 + 1352) | real_test (follow-up; valid answers to 464 of 1176 questions, the rest are rejected calls) |
| `test__opus_med_single` | Claude Opus 5.5, medium, middle frame only | expert | 1176 (646 + 530) | real_test (follow-up, frame-input ablation) |
| `chart_reencode__opus_med` | Claude Opus 5.5, medium | view, full, expert | 684 (684 + 0) | the benchmark's `real_chart` and `reencode` subsets (follow-up) |
| `chart_reencode__opus_high` | Claude Opus 5.5, high | expert | 228 (228 + 0) | `real_chart` and `reencode` (follow-up) |
| `dev__opus_med` | Claude Opus 5.5, medium | view, full, expert | 894 (504 + 390) | real_dev |
| `dev__opus` | Claude Opus 5.5, high | view, measure, full | 894 (504 + 390) | real_dev |
| `dev__sol_med` | GPT-6.2 Sol, medium | view, full, expert | 447 (252 + 195) | real_dev (one option order) |

Arms: `view` = frames only, `measure`/`full` = plus measurement tools, `expert` = plus the specialist as a tool.
31.3 MB in total. `test__sol_med` is a snapshot taken on 2026-12-11 while its `view` arm was still waiting for
subscription quota (answers for 233 of 323 clips); `make analysis` leaves that arm out (`TEST_EXCLUDE`).

Restore the full records from your own copy of the dataset (`make agent-results` does this for all ten runs;
needs `pip install 'camlog[results]'`):

```bash
python -m camlog.results restore results/agent/test__opus_med.jsonl \
    --annotations data/CameraLogBench/annotations/real.jsonl --out runs/test/test__opus_med.jsonl
```

The two `chart_reencode__*` runs need the annotations of their subsets (`real_chart.jsonl reencode.jsonl`); `make
agent-results` passes all three annotation files to every restore. Their `curve_absent` part is empty (these subsets
have no probe), so their sealed files hold only the original order and timestamps. `test__opus_low` keeps every
record the queue wrote, including the rejected calls (`error`: the model answered without viewing a frame) and
the records of later passes over the same question; the analysis scores the latest record of each question.

If the annotations' labels differ from the ones the runs were recorded with, decryption fails with a clear error.
`python -m camlog.results verify ORIGINAL EXPORTED --annotations ...` checks the round trip. All ten runs
restore to records equal to the originals, in their original order. The only exceptions are the dropped `raw`
text and nested `usage` parts (0 differences). `camlog.analysis` on the restored test runs reproduces
`docs/stats/test.{md,json}` and `docs/stats/test_r0.{md,json}` byte for byte, and `make followup` reproduces
`docs/stats/generalisation.*`, `docs/stats/effort_test.*` and `docs/stats/frames_test.*`. The per-call traces (tool calls with their outputs, about 5 GB) are not
shipped.
