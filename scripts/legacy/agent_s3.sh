#!/bin/bash
# Session-3 agent queues (medium effort everywhere, usage guard on every call). Rerunnable: finished calls skip.
#   bash agent_s3.sh codex    ChatGPT (gpt-6.2-sol): full, expert, view arms, one option order
#   bash agent_s3.sh claude   Opus: full, expert, view (two option orders)
# One frontier model per vendor is enough for the tools-vs-no-tools comparison (2026-11-30 decision).
ROOT=${CAMLOG_ROOT:-/mnt/qiankun/camlog}
ST=$ROOT/STATUS.md
unset VIRTUAL_ENV; . $ROOT/.venv/bin/activate
export HOME=/root CAMLOG_CLI_PATH=${CAMLOG_CLI_PATH:-/mnt/qiankun/robodojo/home/miniconda3/envs/cli/bin}
export CAMLOG_CLAUDE=$CAMLOG_CLI_PATH/claude CAMLOG_CODEX=$CAMLOG_CLI_PATH/codex
export CAMLOG_CKPT=$ROOT/runs/model/camera_both/ckpt.pt
[ -f $ROOT/guard_off_until ] && export CAMLOG_GUARD_OFF_UNTIL=$(cat $ROOT/guard_off_until)
cd $ROOT; mkdir -p logs runs/agent
note() { echo "- $(date '+%m-%d %H:%M') $*" >> "$ST"; }
arm_run() { # <backend> <model> <tag> <rotations> <workers> <arm>
  local be=$1 model=$2 tag=$3 rot=$4 w=$5 arm=$6
  local out=runs/agent/dev__${tag}.jsonl
  note "START agent dev $be/$model arm=$arm (medium)"
  for pass in 1 2 3; do
    python -m camlog.agent_cli --backend $be --annotations splits/real_dev.jsonl --data-root data/CameraLogBench \
      --model $model --effort medium --arms $arm --tasks curve curve_absent --rotations $rot --workers $w \
      --traces runs/agent/traces_dev_$tag --out $out >> logs/agent_s3_$tag.log 2>&1
  done
  note "OK   agent dev $be/$model arm=$arm: $(grep -c '"error": null' $out) answered records in $out"
}
case "$1" in
  codex)
    for arm in full expert view; do arm_run codex gpt-6.2-sol sol_med 1 2 $arm; done
    note "DONE codex queue";;
  claude)
    for arm in full expert view; do arm_run claude claude-opus-5-5 opus_med 2 4 $arm; done
    note "DONE claude queue";;
esac
python -m camlog.summary > runs/summary.md 2>> logs/summary.log
