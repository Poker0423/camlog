#!/bin/bash
# Unattended: agent arms on the development slice of the real footage, then score. Rerunnable (resumes).
ROOT=${CAMLOG_ROOT:-/mnt/qiankun/camlog}
ST=$ROOT/STATUS.md
unset VIRTUAL_ENV; . $ROOT/.venv/bin/activate
export CAMLOG_CLAUDE=${CAMLOG_CLAUDE:-/mnt/qiankun/robodojo/home/miniconda3/envs/cli/bin/claude}
cd $ROOT; mkdir -p logs runs/agent
note() { echo "- $(date '+%m-%d %H:%M') $*" >> "$ST"; }
run() { # <model> <tag> <arms...>
  local model=$1 tag=$2; shift 2
  local out=runs/agent/dev__$tag.jsonl
  note "START agent dev: $model arms=[$*]"
  for pass in 1 2 3; do   # later passes only retry failed calls
    python -m camlog.agent_cli --annotations splits/real_dev.jsonl --data-root data/CameraLogBench \
      --model "$model" --effort high --arms "$@" --tasks curve curve_absent --rotations 2 --workers 4 \
      --traces runs/agent/traces_dev_$tag --out "$out" >> logs/agent_dev_$tag.log 2>&1
  done
  python -m cameralogbench.eval.score --annotations splits/real_dev.jsonl --results "$out" \
      --report runs/agent/dev_report_$tag >> logs/agent_dev_$tag.log 2>&1 \
    && note "OK   agent dev $model -> runs/agent/dev_report_$tag.md" || note "FAIL scoring agent dev $model"
  { echo; echo '```'; grep -A8 -m1 '^| model' runs/agent/dev_report_$tag.md; echo '```'; } >> "$ST"
}
run claude-opus-5-5 opus view measure full
run claude-fable-5-2 fable view full
note "DONE agent dev queue"
