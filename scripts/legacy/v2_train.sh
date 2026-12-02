#!/bin/bash
# Specialist v2, part 1 (GPU, dev only): train one v2 variant of the frozen config (camera arm, both branches,
# seed 0, 20 000 steps) with extra camlog.train flags, evaluated on real_dev and the synthetic sets only. The test
# slice is never passed. Usage: scripts/legacy/v2_train.sh <name> [camlog.train flags...]
#   scripts/legacy/v2_train.sh v2_codec --codec-aug 0.5
# Outputs: $CAMLOG_ROOT/runs/model/<name>/, log: $CAMLOG_ROOT/logs/train_<name>.log. Refuses to overwrite a run.
set -euo pipefail
ROOT=${CAMLOG_ROOT:-/mnt/qiankun/camlog}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
D=$ROOT/data/CameraLogBench
name=$1; shift
case $name in v2_*) ;; *) echo "variant names start with v2_" >&2; exit 2 ;; esac
out=$ROOT/runs/model/$name
if [ -e "$out/ckpt.pt" ]; then echo "$out exists; refusing to overwrite" >&2; exit 1; fi
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
if [ "$free" -lt 20480 ]; then echo "only $free MiB free on the GPU, not starting $name" >&2; exit 1; fi
echo "- $(date +'%m-%d %H:%M') START model $name (task 22, seed 0, dev only: $*)" >> "$ROOT/STATUS.md"
set +e
PYTHONPATH=$REPO "$ROOT/.venv/bin/python" -m camlog.train --crops "$ROOT/data_train/crops" --arm camera \
  --branches both --seed 0 --steps 20000 --out "$out" --data-root "$D" "$@" \
  --eval real_dev="$ROOT/splits/real_dev.jsonl" synth_scene="$D/annotations/synth_scene.jsonl" \
         real_chart="$D/annotations/real_chart.jsonl" reencode="$D/annotations/reencode.jsonl" \
  > "$ROOT/logs/train_$name.log" 2>&1
rc=$?
echo "- $(date +'%m-%d %H:%M') DONE model $name (exit $rc)" >> "$ROOT/STATUS.md"
exit $rc
