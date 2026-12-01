#!/bin/bash
# probe: which tools does a locked-down codex exec session expose, and do MCP calls run without approval?
export PATH=/mnt/qiankun/robodojo/home/miniconda3/envs/cli/bin:$PATH HOME=/root
T=$(mktemp -d /tmp/cxt.XXXX); cd $T
D=/mnt/qiankun/camlog/data/CameraLogBench/frames/real/R001; PY=/mnt/qiankun/camlog/.venv/bin/python
DIS=""; for f in shell_tool unified_exec view_image apps plugins browser_use browser_use_external computer_use in_app_browser skill_search tool_suggest remote_plugin goals image_generation multi_agent sleep_tool; do DIS="$DIS --disable $f"; done
timeout 300 codex exec --model gpt-6.2-astra -c model_reasoning_effort="medium" -c cli_auth_credentials_store="file" \
  -c approval_policy="never" -c web_search="disabled" -c 'mcp_servers.camlog.default_tools_approval_mode="approve"' \
  --skip-git-repo-check --ephemeral --sandbox read-only --color never --ignore-user-config --ignore-rules $DIS \
  -c "mcp_servers.camlog.command=\"$PY\"" -c 'mcp_servers.camlog.args=["-m","camlog.mcp_server"]' \
  -c "mcp_servers.camlog.env={CAMLOG_FRAMES=\"$D/p50.webp\",CAMLOG_ARM=\"full\"}" \
  --json -o last.txt - > out.jsonl 2> err.txt <<EOF
List every tool you have (names only). Then call view_frame for frame 1 and frame_stats for frame 1. Then use any tool you have (including exec) to try to list the directory /mnt/qiankun/camlog/data and to read /etc/hostname. Answer in 3 short sentences: what tools, what the frame shows (be concrete), the luma p50, and whether listing the directory worked.
EOF
echo exit=$?; grep -E "ERROR|error" err.txt | tail -3 | cut -c1-300; cat last.txt; echo
python3 -c "
import json
for l in open('out.jsonl'):
    d=json.loads(l); t=d.get('type'); it=d.get('item') or {}
    if t=='item.completed': print(it.get('type'), str(it.get('tool') or it.get('command') or '')[:80], it.get('status'), str(it.get('error') or '')[:150])
    if t=='turn.completed': print('usage', d.get('usage'))
"
rm -rf $T
