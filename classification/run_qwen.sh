#!/bin/bash
# RNGD 서버에서 실행. 앞 측정이 끝나면 Qwen3-8B를 켜서 분류하고 내가 켠 서버만 끈다.
cd "$(dirname "$0")"; M=furiosa-ai/Qwen3-8B-FP8; PORT=18478
while pgrep -f "[b]ench.py --configs" >/dev/null; do sleep 2; done; sleep 3
if furiosa-smi ps | grep -q npu7; then echo "npu7을 다른 프로세스가 쓰는 중이라 멈춤"; furiosa-smi ps; exit 1; fi
HF_HUB_OFFLINE=1 setsid furiosa-llm serve $M --devices npu:7 --host 127.0.0.1 --port $PORT --reasoning-parser qwen3 --default-chat-template-kwargs '{"enable_thinking": false}' --disable-uvicorn-access-log > server.log 2>&1 &
S=$!; trap 'kill -INT -$S 2>/dev/null; wait $S 2>/dev/null' EXIT
export RNGD_BASE_URL=http://127.0.0.1:$PORT/v1
for i in $(seq 120); do curl -fs $RNGD_BASE_URL/models >/dev/null && break; kill -0 $S 2>/dev/null || { tail -5 server.log; exit 1; }; sleep 1; done
head -20 inputs.jsonl > warm.jsonl; python3 ask.py warm.jsonl out_warm.jsonl $M 4
python3 ask.py inputs_check.jsonl results/qwen_check.jsonl $M 4     # API의 Gemma와 같은 조건(동시 4)
for r in 0 1 2; do python3 ask.py inputs.jsonl results/qwen_$r.jsonl $M 32; done
grep '"set": "last"' inputs.jsonl > inputs_last.jsonl
python3 ask.py inputs_last.jsonl results/qwen_think.jsonl $M 32 think
echo 끝
