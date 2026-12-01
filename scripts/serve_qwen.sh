#!/bin/bash
# Serve the open-weight model with vLLM (OpenAI-compatible, tool calling) on port 8000.
cd /mnt/qiankun/camlog; unset VIRTUAL_ENV; . .venv-vllm/bin/activate
exec vllm serve models/Qwen3.5-9B --served-model-name qwen3.5-9b --port 8000 --host 127.0.0.1 \
  --gpu-memory-utilization ${GPU_UTIL:-0.70} --max-model-len 32768 --max-num-seqs 8 \
  --limit-mm-per-prompt "{\"image\": 3, \"video\": 0}" --mm-processor-kwargs "{\"max_pixels\": 1048576}" \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3
