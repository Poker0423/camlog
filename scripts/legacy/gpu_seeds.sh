#!/bin/bash
# GPU-only queue (no model quota): two more seeds of the frozen specialist config (camera_both, 20k steps) so the
# report can quote a 5-seed spread, then eval-only on the same sets as test_final.sh (fixed config, not tuning).
ROOT=${CAMLOG_ROOT:-/mnt/qiankun/camlog}
ST=$ROOT/STATUS.md
unset VIRTUAL_ENV; . $ROOT/.venv/bin/activate
export PYTHONPATH=$ROOT/repo  # the frozen copy of the repo that the running queues imported
cd $ROOT
note() { echo "- $(date '+%m-%d %H:%M') $*" >> "$ST"; }
A=data/CameraLogBench/annotations
EV="real_dev=splits/real_dev.jsonl synth_scene=$A/synth_scene.jsonl real_chart=$A/real_chart.jsonl reencode=$A/reencode.jsonl"
for s in 3 4; do
  name=camera_both_s$s
  if [ ! -f runs/model/$name/ckpt.pt ]; then
    note "START model $name (GPU seed queue)"
    python -m camlog.train --crops data_train/crops --arm camera --branches both --seed $s --steps 20000 \
      --out runs/model/$name --eval $EV --data-root data/CameraLogBench > logs/train_$name.log 2>&1 \
      || { note "FAIL model $name - logs/train_$name.log"; continue; }
  fi
  python -m camlog.train --crops data_train/crops --out runs/model/$name --eval-only \
    --eval $EV real_test=splits/real_test.jsonl --data-root data/CameraLogBench >> logs/train_$name.log 2>&1 \
    && note "OK   model $name: $(python -c "import json;m=json.load(open('runs/model/$name/metrics.json'));print({k:m[k].get('acc') for k in ('real_dev','real_test')})")"
done
note "DONE GPU seed queue (camera_both_s3, _s4)"
