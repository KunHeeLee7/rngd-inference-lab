"""results/r_*/ 의 측정값을 합쳐 표로 출력한다. 실행: python analyze.py"""
import csv, json, statistics as st, sys
from collections import defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent / "results"
rows, reqs = [], []
for d in sorted(ROOT.glob("r_*")):
    with open(d / "summary.csv", encoding="utf-8-sig") as f:
        rows += list(csv.DictReader(f))
    with open(d / "requests.jsonl", encoding="utf-8") as f:
        reqs += [json.loads(l) for l in f]

g = defaultdict(list)
for r in rows:
    g[r["config"], int(r["concurrency"])].append(r)
mean = lambda rs, k: st.mean(float(r[k]) for r in rs if r[k])
print("설정별 평균 (tok/s 최소~최대는 반복 측정의 범위)")
print("| 설정 | 동시 | tok/s | 최소~최대 | TTFT p50 | TTFT p95 | TPOT p50 | W | tok/J | 오류 |\n|---|---|---|---|---|---|---|---|---|---|")
for (c, n), rs in g.items():
    v = [float(r["tok_per_s"]) for r in rs]
    print(f"| {c} | {n} | {st.mean(v):.0f} | {min(v):.0f}~{max(v):.0f} | {mean(rs,'ttft_ms_p50'):.0f} | {mean(rs,'ttft_ms_p95'):.0f} | "
          f"{mean(rs,'tpot_ms_p50'):.1f} | {mean(rs,'watt'):.0f} | {mean(rs,'tok_per_joule'):.1f} | {sum(int(r['errors']) for r in rs)} |")

print("\n글 종류별 TPOT 중앙값(ms)\n")
kinds = list(dict.fromkeys(r["kind"] for r in reqs))
t = defaultdict(list)
for r in reqs:
    if r["tpot"]:
        t[r["config"], r["concurrency"], r["kind"]].append(1000 * r["tpot"])
print("| 설정 | 동시 | " + " | ".join(kinds) + " |\n|---|---|" + "---|" * len(kinds))
for c, n in g:
    print(f"| {c} | {n} | " + " | ".join(f"{st.median(t[c, n, k]):.1f}" for k in kinds) + " |")

print("\n기본 설정과 답이 글자까지 같은 비율 (같은 요청 번호, temperature 0)\n")
base = {r["tag"]: r["text"] for r in reqs if r["config"] == "base"}
same = defaultdict(list)
for r in reqs:
    if r["config"] != "base" and r["tag"] in base:
        same[r["config"], r["concurrency"]].append(r["text"] == base[r["tag"]])
for (c, n), v in same.items():
    print(f"- {c}, 동시 {n}: {sum(v)}/{len(v)}")
