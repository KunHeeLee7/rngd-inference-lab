#!/bin/bash
# Llama 70B를 npu6,7에 켠다. 누가 쓰고 있으면 켜지 않는다. 최대 90분. 끄기: kill -INT -$(cat server.pid)
cd "$(dirname "$0")"
if furiosa-smi ps | grep -qE "npu[67]"; then echo "카드 사용 중이라 켜지 않음"; furiosa-smi ps; exit 1; fi
M=$(ls -d ${HF_HOME:-$HOME/.cache/huggingface}/hub/models--furiosa-ai--Llama-3.3-70B-Instruct-FP8-dynamic/snapshots/c3dddd6*)
HF_HUB_OFFLINE=1 setsid nohup timeout -s INT -k 30 5400 furiosa-llm serve $M --fxb ./llama70-tp16.fxb --served-model-name big --devices npu:6,npu:7 --host 127.0.0.1 --port 18490 --disable-uvicorn-access-log > serve.log 2>&1 < /dev/null &
echo $! > server.pid
for i in $(seq 100); do curl -fs http://127.0.0.1:18490/v1/models >/dev/null && { echo "켜짐 ${i}초"; exit; }; sleep 1; done; tail -3 serve.log
