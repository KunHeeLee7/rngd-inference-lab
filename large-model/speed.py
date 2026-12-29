"""동시 요청 수별 속도. python3 speed.py 주소 모델 출력.csv 동시수...   (표준 라이브러리만 쓴다)"""
import csv, json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
url, model, dst, conc = sys.argv[1], sys.argv[2], sys.argv[3], list(map(int, sys.argv[4:]))
P = ["미국 중앙은행이 기준금리를 0.25%포인트 내렸다는 가상의 소식이다. 배경과 은행, 반도체 기업에 미칠 영향을 자세히 설명해줘.",
     "Write a complete Python LRU cache class with type hints, docstrings and unit tests.",
     "Explain in detail how a transformer decoder generates text and why the KV cache helps.",
     "반도체 수출 규제가 바뀌었을 때 기업이 확인할 점을 자세히 정리해줘."]
def ask(i):
    body = {"model": model, "temperature": 0, "max_tokens": 256, "stream": True, "stream_options": {"include_usage": True}, "messages": [{"role": "user", "content": f"({i}) " + P[i % 4]}]}
    t = time.perf_counter(); first = None; n = 0; text = ""
    try:
        q = urllib.request.Request(url + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer EMPTY"})
        with urllib.request.urlopen(q, timeout=400) as f:
            for l in f:
                if not l.startswith(b"data: {"): continue
                d = json.loads(l[6:]); n = (d.get("usage") or {}).get("completion_tokens", n)
                c = d["choices"][0]["delta"].get("content") if d.get("choices") else None
                if c: first = first or time.perf_counter(); text += c
        e = time.perf_counter(); return first - t, (e - first) / max(n - 1, 1), n, text
    except Exception as x: return type(x).__name__ + str(getattr(x, "code", ""))
rows = []; k = 0
for c in conc:
    m = max(4, c * 2); t = time.perf_counter()
    with ThreadPoolExecutor(c) as p: r = list(p.map(ask, range(k, k + m)))
    w = time.perf_counter() - t; k += m; g = [x for x in r if not isinstance(x, str)]; med = lambda j: sorted(x[j] for x in g)[len(g) // 2] if g else 0
    rows.append({"동시": c, "요청": m, "오류": m - len(g), "초당토큰": round(sum(x[2] for x in g) / w, 1), "첫글자_초": round(med(0), 2), "글자당_ms": round(med(1) * 1000, 1), "걸린초": round(w, 1)}); print(rows[-1], flush=True)
    if c == conc[0] and g: print("답 예:", g[0][3][:300].replace("\n", " "), flush=True)
    if not g: print("오류", r[:3]); break
with open(dst, "w", encoding="utf-8-sig", newline="") as f: o = csv.DictWriter(f, rows[0]); o.writeheader(); o.writerows(rows)
