#!/bin/bash
# gpt-oss-20b를 npu7에서 켜고 같은 분류 시험을 한다. 내가 켠 서버만 끈다.
cd "$(dirname "$0")"; PORT=18480; D=$(ls -d ${HF_HOME:-$HOME/.cache/huggingface}/hub/models--furiosa-ai--gpt-oss-20b/snapshots/b39a82d*)
if furiosa-smi ps | grep -q npu7; then echo "npu7 사용 중이라 멈춤"; exit 1; fi
HF_HUB_OFFLINE=1 setsid furiosa-llm serve $D --served-model-name oss --devices npu:7 --host 127.0.0.1 --port $PORT --disable-uvicorn-access-log > server_oss.log 2>&1 &
S=$!; trap 'kill -INT -$S 2>/dev/null; wait $S 2>/dev/null' EXIT; export RNGD_BASE_URL=http://127.0.0.1:$PORT/v1
for i in $(seq 200); do curl -fs $RNGD_BASE_URL/models >/dev/null && break; kill -0 $S 2>/dev/null || { tail -5 server_oss.log; exit 1; }; sleep 1; done
head -8 inputs_check.jsonl > warm.jsonl; EFFORT=low python3 ask.py warm.jsonl out_warm.jsonl oss 4; head -c 600 out_warm.jsonl; echo
EFFORT=low python3 ask.py inputs_check.jsonl results/oss_check.jsonl oss 4
EFFORT=low python3 ask.py inputs_last.jsonl results/oss_low.jsonl oss 32
EFFORT=medium python3 ask.py inputs_last.jsonl results/oss_medium.jsonl oss 32
echo 끝
