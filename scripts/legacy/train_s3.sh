#!/bin/bash
# Session-3 GPU queue (no model quota): seed repeats of the best arm and a longer run, evaluated on every
# real-footage set we may tune on (dev slice) plus the benchmark's photographed charts and re-encodes.
ROOT=${CAMLOG_ROOT:-/mnt/qiankun/camlog}
ST=$ROOT/STATUS.md
unset VIRTUAL_ENV; . $ROOT/.venv/bin/activate
cd $ROOT
note() { echo "- $(date '+%m-%d %H:%M') $*" >> "$ST"; }
until grep -q "DONE model queue" "$ST"; do sleep 60; done
A=data/CameraLogBench/annotations
run() { # <name> <arm> <branches> <seed> <steps>
  local name=$1
  [ -f runs/model/$name/metrics.json ] && return
  note "START model $name"
  python -m camlog.train --crops data_train/crops --arm $2 --branches $3 --seed $4 --steps $5 --out runs/model/$name \
    --eval real_dev=splits/real_dev.jsonl synth_scene=$A/synth_scene.jsonl real_chart=$A/real_chart.jsonl reencode=$A/reencode.jsonl \
    --data-root data/CameraLogBench > logs/train_$name.log 2>&1 \
    && note "OK   model $name: $(python -c "import json;m=json.load(open('runs/model/$name/metrics.json'));print({k:m[k].get('acc') for k in ('real_dev','synth_scene','real_chart','reencode')}, 'macro', m['real_dev'].get('macro_acc'))")" \
    || note "FAIL model $name - logs/train_$name.log"
}
run camera_both_s1 camera both 1 20000
run camera_both_s2 camera both 2 20000
run camera_both_long camera both 0 40000
python -m camlog.summary > runs/summary.md 2>> logs/summary.log
note "DONE model queue s3"
