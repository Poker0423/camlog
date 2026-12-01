#!/bin/bash
# Unattended follow-up: when the model queue and the agent queue are both done, run the agent with the
# trained specialist as an extra tool on the dev slice, then write the summary. Rerunnable (resumes).
ROOT=${CAMLOG_ROOT:-/mnt/qiankun/camlog}
ST=$ROOT/STATUS.md
unset VIRTUAL_ENV; . $ROOT/.venv/bin/activate
export CAMLOG_CLAUDE=${CAMLOG_CLAUDE:-/mnt/qiankun/robodojo/home/miniconda3/envs/cli/bin/claude}
cd $ROOT
note() { echo "- $(date '+%m-%d %H:%M') $*" >> "$ST"; }
until grep -q "DONE model queue" "$ST" && grep -q "DONE agent dev queue" "$ST"; do sleep 60; done
CK=$ROOT/runs/model/camera_both/ckpt.pt
if [ -f "$CK" ]; then
  export CAMLOG_CKPT=$CK
  out=runs/agent/dev__opus_expert.jsonl
  note "START agent dev: claude-opus-5-5 arm=expert (specialist = camera_both)"
  for pass in 1 2 3; do
    python -m camlog.agent_cli --annotations splits/real_dev.jsonl --data-root data/CameraLogBench \
      --model claude-opus-5-5 --effort high --arms expert --tasks curve curve_absent --rotations 2 --workers 4 \
      --traces runs/agent/traces_dev_opus_expert --out "$out" >> logs/agent_dev_opus_expert.log 2>&1
  done
  python -m cameralogbench.eval.score --annotations splits/real_dev.jsonl \
      --results runs/agent/dev__opus.jsonl "$out" --report runs/agent/dev_report_opus_all >> logs/agent_dev_opus_expert.log 2>&1 \
    && note "OK   agent dev expert -> runs/agent/dev_report_opus_all.md" || note "FAIL scoring expert arm"
  { echo; echo '```'; grep -A12 -m1 '^| model' runs/agent/dev_report_opus_all.md; echo '```'; } >> "$ST"
else
  note "SKIP expert arm: no checkpoint at $CK"
fi
python -m camlog.summary >> "$ST" 2>> logs/summary.log
note "ALL DONE (session 2 queues)"
