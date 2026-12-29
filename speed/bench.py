"""RNGD 추론 최적화 실험. RNGD 서버에서 실행한다.

설정마다 furiosa-llm 서버를 새로 켜고, 동시 요청 수를 바꿔 가며 잰 뒤 끈다.
이 스크립트가 켠 서버만 끈다. 카드를 다른 프로세스가 쓰고 있으면 시작하지 않는다.

예) python3 bench.py --configs base spec_k4 --conc 1 8 --repeats 1
"""
import argparse, asyncio, csv, json, os, re, signal, statistics as st, subprocess, sys, threading, time, urllib.request
from pathlib import Path

import aiohttp

HERE = Path(__file__).resolve().parent
TARGET, DRAFT = "furiosa-ai/Qwen3-8B-FP8", "furiosa-ai/Qwen3-4B-FP8"


def spec(k):
    return ["--experimental-speculative-config",
            json.dumps({"method": "draft_model", "model": DRAFT, "num_speculative_tokens": k})]


CONFIGS = {
    "base": [],
    "spec_k2": spec(2),
    "spec_k4": spec(4),
    "overlap": ["--enable-overlap-scheduling"],
    "npu_sampling": ["--experimental-enable-npu-sampling"],
    "no_profile_batching": ["--no-profile-guided-decode-batching"],
}

# 종류가 다른 글을 섞는다. speculative decoding은 글의 종류에 따라 효과가 달라진다.
PROMPTS = {
    "뉴스": "다음은 가상의 소식이다. 미국 중앙은행이 기준금리를 0.25%포인트 내렸고, 위원 12명 중 2명은 동결을 주장했다. "
            "의장은 물가가 목표에 가까워졌지만 고용이 약해지고 있다고 말했다. 이 소식의 배경, 은행과 반도체 기업에 미칠 영향, 앞으로 볼 지표를 자세히 설명해줘.",
    "코드": "Write a complete Python module that implements an LRU cache class with get, put, delete and resize methods, type hints, docstrings, and unit tests.",
    "설명": "Explain in detail how a transformer decoder generates text one token at a time, why the KV cache helps, and what limits the speed.",
    "반복": "1부터 60까지 각 숫자를 '숫자: 제곱값' 형식으로 한 줄에 하나씩 빠짐없이 써줘.",
}
KINDS = list(PROMPTS)


def device_rows():
    return subprocess.run(["furiosa-smi", "info"], capture_output=True, text=True, timeout=20).stdout


class Power(threading.Thread):
    """1초마다 카드 전력을 읽는다."""
    def __init__(self, dev):
        super().__init__(daemon=True)
        self.pat, self.rows, self.on = re.compile(rf"\bnpu{dev}\b.*?([\d.]+)\s*W\b"), [], True

    def run(self):
        while self.on:
            try:
                m = self.pat.search(device_rows())
                if m:
                    self.rows.append((time.time(), float(m[1])))
            except Exception:
                pass
            time.sleep(1)

    def mean(self, a, b):
        v = [w for t, w in self.rows if a <= t <= b]
        return round(st.mean(v), 1) if v else None


def get(url):
    with urllib.request.urlopen(url, timeout=5) as r:
        return r.read().decode()


def busy():
    """furiosa-smi ps 표에서 프로세스 줄만 돌려준다."""
    out = subprocess.run(["furiosa-smi", "ps"], capture_output=True, text=True, timeout=20).stdout
    return [l for l in out.splitlines() if re.match(r"\|\s*\d+\s*\|", l)]


def start(name, args, out):
    used = [l for l in busy() if f"npu{args.device}" in l]
    if used:
        sys.exit("카드를 다른 프로세스가 쓰고 있어 멈춥니다:\n" + "\n".join(used))
    cmd = ["furiosa-llm", "serve", TARGET, "--devices", f"npu:{args.device}", "--host", "127.0.0.1", "--port", str(args.port),
           "--default-chat-template-kwargs", '{"enable_thinking": false}', "--disable-uvicorn-access-log", *CONFIGS[name]]
    log = open(out / f"server_{name}.log", "w")
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env)
    t = time.time()
    while time.time() - t < args.start_timeout:
        if p.poll() is not None:
            return p, None
        try:
            get(f"http://127.0.0.1:{args.port}/v1/models")
            return p, round(time.time() - t, 1)
        except Exception:
            time.sleep(2)
    return p, None


def stop(p):
    for sig, wait in ((signal.SIGINT, 60), (signal.SIGTERM, 20), (signal.SIGKILL, 20)):
        if p.poll() is not None:
            break
        os.killpg(p.pid, sig)
        try:
            p.wait(wait)
        except subprocess.TimeoutExpired:
            pass
    time.sleep(5)


async def one(s, url, kind, tag, max_tokens):
    # 요청 번호를 맨 앞에 붙여 prefix cache가 결과를 바꾸지 않게 한다. 설정이 달라도 같은 번호를 쓴다.
    body = {"model": TARGET, "messages": [{"role": "user", "content": f"[요청 {tag}]\n{PROMPTS[kind]}"}],
            "stream": True, "stream_options": {"include_usage": True}, "max_tokens": max_tokens, "temperature": 0}
    t0, first, n, text = time.perf_counter(), None, None, []
    async with s.post(url, json=body) as r:
        if r.status != 200:
            raise RuntimeError(f"HTTP {r.status}: {(await r.text())[:300]}")
        async for line in r.content:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            d = json.loads(line[6:])
            if "error" in d:
                raise RuntimeError(str(d["error"])[:300])
            if d.get("usage"):
                n = d["usage"]["completion_tokens"]
            if d.get("choices") and d["choices"][0]["delta"].get("content"):
                first = first or time.perf_counter()
                text.append(d["choices"][0]["delta"]["content"])
    end = time.perf_counter()
    if not n or first is None:
        raise RuntimeError("토큰 수나 내용이 없는 응답")
    return {"kind": kind, "tag": tag, "tokens": n, "ttft": first - t0, "e2e": end - t0,
            "tpot": (end - first) / (n - 1) if n > 1 else None, "text": "".join(text)}


async def load(url, c, total, rep, max_tokens):
    """동시 요청 수를 c개로 계속 유지한다."""
    q, done, errs = iter(range(total)), [], []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600), connector=aiohttp.TCPConnector(limit=0)) as s:
        async def worker():
            for i in q:
                try:
                    done.append(await one(s, url, KINDS[i % len(KINDS)], f"{c}-{rep}-{i}", max_tokens))
                except Exception as e:
                    errs.append(f"{type(e).__name__}: {e}"[:300])
        a, t = time.time(), time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(c)))
        return done, errs, time.perf_counter() - t, a, time.time()


def pct(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(len(v) * p))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["base"], choices=CONFIGS)
    ap.add_argument("--conc", nargs="+", type=int, default=[1, 2, 4, 8, 16, 32, 64, 128])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--device", type=int, default=7)
    ap.add_argument("--port", type=int, default=18477)
    ap.add_argument("--start-timeout", type=int, default=900)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = HERE / args.out
    out.mkdir(parents=True, exist_ok=True)
    url = f"http://127.0.0.1:{args.port}/v1/chat/completions"
    summary, requests = [], []
    for name in args.configs:
        print(f"== {name}: 서버 시작", flush=True)
        p, sec = start(name, args, out)
        power = Power(args.device)
        try:
            if sec is None:
                print(f"{name}: 서버가 켜지지 않음. server_{name}.log 확인", flush=True)
                continue
            print(f"{name}: {sec}초 만에 준비", flush=True)
            asyncio.run(load(url, 4, 8, "warm", 64))
            power.start()
            for c in args.conc:
                for rep in range(args.repeats):
                    total = max(8, 3 * c)
                    done, errs, wall, a, b = asyncio.run(load(url, c, total, rep, args.max_tokens))
                    if errs:
                        print(f"  오류 {len(errs)}건: {errs[0]}", flush=True)
                    if not done:
                        continue
                    tok, tp = sum(r["tokens"] for r in done), [r["tpot"] for r in done if r["tpot"]]
                    w = power.mean(a, b)
                    row = {"config": name, "concurrency": c, "repeat": rep, "ok": len(done), "errors": len(errs), "tokens": tok,
                           "wall_s": round(wall, 3), "tok_per_s": round(tok / wall, 1),
                           "ttft_ms_p50": round(1000 * st.median(r["ttft"] for r in done), 1),
                           "ttft_ms_p95": round(1000 * pct([r["ttft"] for r in done], .95), 1),
                           "tpot_ms_p50": round(1000 * st.median(tp), 2), "tpot_ms_p95": round(1000 * pct(tp, .95), 2),
                           "watt": w, "tok_per_joule": round(tok / wall / w, 2) if w else None}
                    summary.append(row)
                    requests += [{"config": name, "concurrency": c, "repeat": rep, **r} for r in done]
                    print(f"  동시 {c:>3} #{rep}: {row['tok_per_s']:>7} tok/s  TTFT {row['ttft_ms_p50']}ms  TPOT {row['tpot_ms_p50']}ms  {w}W", flush=True)
            (out / f"metrics_{name}.txt").write_text(get(f"http://127.0.0.1:{args.port}/metrics"), encoding="utf-8")
        finally:
            power.on = False
            stop(p)
            if summary:
                with open(out / "summary.csv", "w", newline="", encoding="utf-8-sig") as f:
                    w = csv.DictWriter(f, summary[0].keys()); w.writeheader(); w.writerows(summary)
                with open(out / "requests.jsonl", "w", encoding="utf-8") as f:
                    f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in requests)
    print("끝", flush=True)


if __name__ == "__main__":
    main()
