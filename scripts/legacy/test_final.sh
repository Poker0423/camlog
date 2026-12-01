#!/bin/bash
# Final evaluation on the held-out test slice (323 clips). Everything here was frozen on the dev slice:
# specialist = camera_both (+ its seeds for spread), agent arms view / full / expert, Opus medium, prompts v5.
ROOT=${CAMLOG_ROOT:-/mnt/qiankun/camlog}
ST=$ROOT/STATUS.md
unset VIRTUAL_ENV; . $ROOT/.venv/bin/activate
export HOME=/root CAMLOG_CLI_PATH=${CAMLOG_CLI_PATH:-/mnt/qiankun/robodojo/home/miniconda3/envs/cli/bin}
export CAMLOG_CLAUDE=$CAMLOG_CLI_PATH/claude CAMLOG_CKPT=$ROOT/runs/model/camera_both/ckpt.pt
[ -f $ROOT/guard_off_until ] && export CAMLOG_GUARD_OFF_UNTIL=$(cat $ROOT/guard_off_until)
cd $ROOT; mkdir -p runs/test logs
note() { echo "- $(date '+%m-%d %H:%M') $*" >> "$ST"; }
A=data/CameraLogBench/annotations
note "START final test-slice evaluation (frozen system)"
# 1. formula baseline on the test slice (CPU)
python -m cameralogbench.evidence --annotations splits/real_test.jsonl --data-root data/CameraLogBench \
  --workers 16 --out runs/test/test__formula.jsonl >> logs/test_final.log 2>&1 \
  && python -m cameralogbench.eval.score --annotations splits/real_test.jsonl --results runs/test/test__formula.jsonl \
       --report runs/test/test_report_formula >> logs/test_final.log 2>&1 && note "OK   formula baseline on test"
# 2. specialist (3 seeds) on the test slice (GPU, no quota)
for m in camera_both camera_both_s1 camera_both_s2; do
  python -m camlog.train --crops data_train/crops --out runs/model/$m --eval-only \
    --eval real_dev=splits/real_dev.jsonl real_test=splits/real_test.jsonl synth_scene=$A/synth_scene.jsonl \
           real_chart=$A/real_chart.jsonl reencode=$A/reencode.jsonl \
    --data-root data/CameraLogBench >> logs/test_final.log 2>&1 \
    && note "OK   specialist $m on test: $(python -c "import json;m=json.load(open('runs/model/$m/metrics.json'))['real_test'];print({k:m.get(k) for k in ('acc','top2','macro_acc','not_log_detected')})")"
done
# 3. Opus agent arms on the test slice (interleaved per question)
for pass in 1 2 3; do
  python -m camlog.agent_cli --backend claude --annotations splits/real_test.jsonl --data-root data/CameraLogBench \
    --model claude-opus-5-5 --effort medium --arms view full expert --tasks curve curve_absent --rotations 2 \
    --workers 6 --traces runs/test/traces_opus_med --out runs/test/test__opus_med.jsonl >> logs/test_opus.log 2>&1
done
python -m cameralogbench.eval.score --annotations splits/real_test.jsonl --results runs/test/test__opus_med.jsonl \
  --report runs/test/test_report_opus_med >> logs/test_final.log 2>&1
note "OK   Opus test arms -> runs/test/test_report_opus_med.md ($(grep -c '"error": null' runs/test/test__opus_med.jsonl) answered)"
{ echo; echo '```'; grep -A8 -m1 '^| model' runs/test/test_report_opus_med.md; echo '```'; } >> "$ST"
note "DONE final test queue"
