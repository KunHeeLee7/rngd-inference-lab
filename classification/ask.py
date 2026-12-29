"""질문 파일을 모델에 보내고 원래 답과 시간을 저장한다. 표준 라이브러리만 쓴다.
python3 ask.py 입력 출력 모델 동시수 [think]   (주소와 키는 RNGD_BASE_URL, RNGD_API_KEY)
입력은 한 줄에 {"set","id","system","user"} 하나인 JSONL이다. gpt-oss는 EFFORT=low|medium 을 함께 준다."""
import json, os, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
src, dst, model, n = sys.argv[1:4] + [int(sys.argv[4])]; think = "think" in sys.argv[5:]
URL, KEY = os.environ["RNGD_BASE_URL"].rstrip("/") + "/chat/completions", os.environ.get("RNGD_API_KEY", "EMPTY")
def ok(t):  # 관제탑과 같이 형식이 틀리면 온도를 올려 한 번만 다시 묻는다
    try:
        j = json.loads(re.search(r"(?s)\{.*\}", t)[0])
        return type(j["us_economy"]) is bool and j["type"] in ("발표", "예고", "시장", "해설") and isinstance(j["topic"], str) and isinstance(j["period"], str)
    except Exception: return False
def ask(r):
    out = {"set": r["set"], "id": r["id"], "tries": 0, "tokens": 0, "text": None}; t = time.perf_counter()
    for temp in (0, 0.3):
        body = {"model": model, "temperature": temp, "max_tokens": 3000 if think else 120, "messages": [{"role": "system", "content": r["system"]}, {"role": "user", "content": r["user"]}]}
        if os.environ.get("EFFORT"): body |= {"reasoning_effort": os.environ["EFFORT"], "max_tokens": 2000}
        elif think: body["chat_template_kwargs"] = {"enable_thinking": True}
        else: body["response_format"] = {"type": "json_object"}
        out["tries"] += 1
        try:
            q = urllib.request.Request(URL, json.dumps(body).encode(), {"Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
            with urllib.request.urlopen(q, timeout=180) as f: a = json.load(f)
            out["text"] = a["choices"][0]["message"]["content"] or ""; out["tokens"] += a["usage"]["completion_tokens"]; out.pop("error", None)
            if ok(out["text"]): break
        except Exception as e: out["error"] = f"{type(e).__name__} {getattr(e, 'code', '')}"
    out["sec"] = round(time.perf_counter() - t, 3); return out
rows = [json.loads(l) for l in open(src, encoding="utf8")]; t = time.time()
with ThreadPoolExecutor(n) as p: res = list(p.map(ask, rows))
w = time.time() - t; open(dst, "w", encoding="utf8").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in res))
s = sorted(r["sec"] for r in res); print(f"{dst}: {len(res)}개 {w:.1f}초, 초당 {len(res)/w:.1f}개, 하나 중앙 {s[len(s)//2]:.2f}초 p95 {s[int(len(s)*.95)]:.2f}초, 오류 {sum('error' in r for r in res)}, 형식실패 {sum(not ok(r['text'] or '') for r in res)}, 재시도 {sum(r['tries']>1 for r in res)}, 토큰 {sum(r['tokens'] for r in res)}")
