"""저장된 모델 답을 labels.csv의 정답으로 채점한다. 표준 라이브러리만 쓴다. 실행: python score.py

통과 = us_economy가 true이고 type이 "발표". gold: X = 사건 아님, ? = 판단 보류(채점 제외), 나머지 = 사건 묶음 번호.
last는 시험용, month는 Llama 지시문을 다듬을 때 쓴 자료다.
"""
import csv, json, re, sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
with open(HERE / "labels.csv", encoding="utf8", newline="") as f:
    ROWS = [r for r in csv.DictReader(f) if r["gold"] != "?"]


def load(name, part):
    out = {}
    for line in open(HERE / "results" / f"{name}.jsonl", encoding="utf8"):
        r = json.loads(line)
        if r["set"] != part:
            continue
        try:
            j = json.loads(re.search(r"(?s)\{.*\}", r["text"])[0])
            assert type(j["us_economy"]) is bool and j["type"] in ("발표", "예고", "시장", "해설")
            assert isinstance(j["topic"], str) and isinstance(j["period"], str)
            out[str(r["id"])] = j["us_economy"] and j["type"] == "발표"
        except Exception:
            out[str(r["id"])] = False  # 형식이 틀린 답은 통과하지 못한 것으로 본다
    return out


def score(rows, passed):
    event, other = [r for r in rows if r["gold"] != "X"], [r for r in rows if r["gold"] == "X"]
    tp, fp = sum(passed[r["id"]] for r in event), sum(passed[r["id"]] for r in other)
    found = {r["gold"] for r in event if passed[r["id"]]}
    return tp, len(event), fp, len(other), 2 * tp / (tp + fp + len(event)), len({r["gold"] for r in event} - found)


def show(part, models, combine):
    rows = [r for r in ROWS if r["set"] == part]
    keep = {r["id"]: r["prefilter_keep"] == "1" for r in rows}
    print(f"\n## {part}: 기사 {len(rows)}개, 분류기 통과 {sum(keep.values())}개\n")
    print("| 모델 | 사건 기사 통과 | 아닌 기사 통과 | F1 | 놓친 사건 |" + (" 분류기+ F1 |" if combine else ""))
    print("|---|---|---|---|---|" + ("---|" if combine else ""))
    tables = {f"Gemma 4 31B #{i}": {r["id"]: r[f"gemma_{i}"] == "1" for r in rows} for i in range(3)}
    tables |= {m: load(m.replace("llama70", f"llama70_{part}"), part) for m in models}
    for name, p in tables.items():
        tp, e, fp, x, f1, lost = score(rows, p)
        line = f"| {name} | {tp}/{e} | {fp}/{x} ({fp / x:.0%}) | {f1:.3f} | {lost} |"
        if combine:
            line += f" {score(rows, {i: p[i] and keep[i] for i in keep})[4]:.3f} |"
        print(line)


show("last", ["llama70_v0", "llama70_v5", "qwen_0", "qwen_1", "qwen_2", "qwen_think", "oss_low", "oss_medium"], True)
# month는 분류기 학습에 쓴 자료라 분류기와 합친 점수를 내지 않는다
show("month", [f"llama70_{v}" for v in ("v0", "v1_gate", "v2_gate_ex", "v3_who", "v4_who_ex", "v5", "v6")], False)
