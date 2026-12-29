#!/bin/bash
# 켜 둔 Llama 서버에 지시문 여러 개를 차례로 시험한다. 사용: SET=month ./run_prompts.sh v0 v5
# $SET.jsonl 은 한 줄에 {"set","id","user"} 하나이고, 기사 제목이 들어 있어 저장소에 없다.
cd "$(dirname "$0")"; export RNGD_BASE_URL=${RNGD_BASE_URL:-http://127.0.0.1:18490/v1} S=${SET:-month}
for v in "$@"; do python3 -c "
import json
s=open('prompts/$v.txt',encoding='utf8').read()
for l in open('$S.jsonl',encoding='utf8'): print(json.dumps(json.loads(l)|{'system':s},ensure_ascii=False))" > "in_$v.jsonl"
python3 ask.py "in_$v.jsonl" "results/llama70_${S}_$v.jsonl" big 16; done
