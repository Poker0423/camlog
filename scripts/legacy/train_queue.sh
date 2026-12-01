#!/bin/bash
# Unattended: specialist-model ablations (synthetic-only training), each evaluated on our dev slice of the
# real footage and on the benchmark's synthetic scenes. Rerunnable: a finished run is skipped.
ROOT=${CAMLOG_ROOT:-/mnt/qiankun/camlog}
ST=$ROOT/STATUS.md
unset VIRTUAL_ENV; . $ROOT/.venv/bin/activate
cd $ROOT; mkdir -p logs runs/model
note() { echo "- $(date '+%m-%d %H:%M') $*" >> "$ST"; }
run() { # <name> <arm> <branches>
  local name=$1 arm=$2 br=$3
  if [ -f runs/model/$name/metrics.json ]; then note "SKIP model $name (already done)"; return; fi
  note "START model $name (arm=$arm branches=$br)"
  if python -m camlog.train --crops data_train/crops --arm $arm --branches $br --out runs/model/$name --steps 20000 \
       --eval real_dev=splits/real_dev.jsonl synth_scene=data/CameraLogBench/annotations/synth_scene.jsonl \
       --data-root data/CameraLogBench > logs/train_$name.log 2>&1; then
    note "OK   model $name: $(python - <<PY
import json; m=json.load(open("runs/model/$name/metrics.json"))
print("synth_val", {k: round(v["acc"],3) for k,v in m["synth_val"].items()},
      "| real_dev acc", m["real_dev"].get("acc"), "top2", m["real_dev"].get("top2"), "macro", m["real_dev"].get("macro_acc"), "not_log", m["real_dev"].get("not_log_detected"),
      "| synth_scene acc", m["synth_scene"].get("acc"))
PY
)"
  else
    note "FAIL model $name - see logs/train_$name.log"
  fi
}
run camera_both   camera   both
run formula_both  formula  both
run exposure_both exposure both
run camera_hist   camera   hist
run camera_image  camera   image
note "DONE model queue"
