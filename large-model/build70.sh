#!/bin/bash
# Llama 3.3 70B를 RNGD 2장(16코어)용으로 컴파일한다. CPU만 쓰고, 끝난 부품은 cache_llama에 남아 다시 쓴다.
cd "$(dirname "$0")"; rm -f done70
S=$(ls -d ${HF_HOME:-$HOME/.cache/huggingface}/hub/models--furiosa-ai--Llama-3.3-70B-Instruct-FP8-dynamic/snapshots/c3dddd6*)
date +%s > start70
HF_HUB_OFFLINE=1 nice -n 19 ionice -c3 fxb build -tp 16 --no-enable-sampler --max-model-len 8192 --concurrency 3 --no-fast-fail --build-report --compiler-cache-dir $PWD/cache_llama $S ./llama70-tp16 > build70.log 2>&1
echo "종료코드 $?" > done70; date +%s > end70
