#!/bin/bash
# Task-15 data scaling (GPU, dev only): the frozen specialist config (camera arm, both branches, seed 0, 20 000
# steps) on 25 % and 50 % of the training panoramas (camlog.train --crop-fraction). Evaluated on real_dev and the
# synthetic sets only, never on the test slice. Ran in the foreground of a development session, from the repo.
ROOT=${CAMLOG_ROOT:-/mnt/qiankun/camlog}
D=$ROOT/data/CameraLogBench
for f in 25 50; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  if [ "$free" -lt 20480 ]; then echo "only $free MiB free, skip scale_$f"; continue; fi
  echo "- $(date +'%m-%d %H:%M') START model scale_$f (task 15, crop fraction 0.$f, seed 0, dev only)" >> $ROOT/STATUS.md
  $ROOT/.venv/bin/python -m camlog.train --crops $ROOT/data_train/crops --arm camera --branches both --seed 0 \
    --steps 20000 --crop-fraction 0.$f --out $ROOT/runs/model/scale_$f --data-root $D \
    --eval real_dev=$ROOT/splits/real_dev.jsonl synth_scene=$D/annotations/synth_scene.jsonl \
           real_chart=$D/annotations/real_chart.jsonl reencode=$D/annotations/reencode.jsonl \
    > $ROOT/logs/train_scale_$f.log 2>&1
  echo "- $(date +'%m-%d %H:%M') DONE model scale_$f (exit $?)" >> $ROOT/STATUS.md
done
