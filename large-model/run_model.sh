#!/bin/bash
# 사용: run_model.sh 이름 모델폴더 fxb(-면 폴더 안 파일) "카드번호들" 질문파일 "동시수들" 분류동시수 [기다릴파일]
# 카드가 하나라도 사용 중이면 올리지 않는다. 내가 켠 서버만 끈다.
N=$1 M=$2 F=$3 D=$4 Q=$5 C=$6 K=$7 W=$8; cd "$(dirname "$0")"; O=run_$N; mkdir -p $O; rm -f $O/끝; PORT=18490; U=http://127.0.0.1:$PORT/v1
exec > $O/log.txt 2>&1; trap 'touch $O/끝' EXIT
if [ -n "$W" ]; then while [ ! -f "$W" ]; do sleep 5; done; cat "$W"; grep -q "종료코드 0" "$W" || { echo "컴파일 실패라 멈춤"; exit; }; fi
A=(); [ "$F" = - ] || { [ -s "$F" ] || { echo "파일 없음 $F"; exit; }; ls -la "$F"; A=(--fxb "$F"); }
for d in $D; do if furiosa-smi ps | grep -q "npu$d"; then echo "npu$d 사용 중이라 올리지 않음"; furiosa-smi ps | cut -c1-140; exit; fi; done
DEV=$(for d in $D; do echo -n "npu:$d,"; done); s=$(date +%s)
HF_HUB_OFFLINE=1 setsid timeout -s INT -k 30 3600 furiosa-llm serve $M "${A[@]}" --served-model-name big --devices ${DEV%,} --host 127.0.0.1 --port $PORT --disable-uvicorn-access-log > $O/server.log 2>&1 &
S=$!; trap 'kill -INT -$S 2>/dev/null; sleep 8; kill -9 -$S 2>/dev/null; touch $O/끝' EXIT
for i in $(seq 900); do curl -fs $U/models >/dev/null && break; kill -0 $S 2>/dev/null || { echo "서버가 켜지지 않음"; sed "s/\x1b\[[0-9;]*m//g" $O/server.log | tail -25 | cut -c1-500; exit; }; sleep 1; done
curl -fs $U/models >/dev/null || { echo "15분 안에 켜지지 않음"; tail -5 $O/server.log; exit; }
echo "켜지는 데 $(( $(date +%s) - s ))초"; furiosa-smi info; python3 speed.py $U big $O/speed.csv $C
export RNGD_BASE_URL=$U; python3 ../classification/ask.py $Q $O/out_news.jsonl big $K
sed "s/\x1b\[[0-9;]*m//g" $O/server.log | grep -oE "KV cache usage: [0-9.]+%" | sort -t: -k2 -n | tail -1; echo 시험끝
