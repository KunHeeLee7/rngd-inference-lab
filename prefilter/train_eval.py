"""Qwen3-Embedding-8B 벡터 + 로지스틱 회귀로 사건 기사를 가린다. last는 평가에만 쓴다. 
기사 제목과 벡터가 든 자료 폴더가 필요하다(저장소에 없음). 실행: NEWS_DATA=자료폴더 python train_eval.py"""
import json, os, re, sys
from datetime import date
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
sys.stdout.reconfigure(encoding="utf-8")
DATA = Path(os.environ["NEWS_DATA"]); J = lambda p: json.loads((DATA / p).read_text("utf8"))
key = lambda t: re.sub(r"\W+", "", t.lower())[:45]
def load(s):
    g = J(f"{s}_gold.json"); return [d | {"y": int(g[str(d["id"])] != "X"), "g": g[str(d["id"])]} for d in J(f"{s}_runs/docs.json") if d["kind"] == "news" and g[str(d["id"])] != "?"]
test = load("last"); Xt = np.array([d["vec"] for d in test], "f4"); yt = np.array([d["y"] for d in test])
T = {key(d["title"]) for d in test}; days = {date.fromisoformat(d["at"][:10]) for d in test}
allr = [d for s in ("blind", "fresh", "final", "week", "month") for d in load(s) if key(d["title"]) not in T]
far = [d for d in allr if min(abs((date.fromisoformat(d["at"][:10]) - x).days) for x in days) > 2]
gem = [{d["id"]: l["us_economy"] and l["kind"] == "발표" for d, l in zip(J("last_runs/docs.json"), J(f"last_runs/after_labels{r}.json")) if d["kind"] == "news"} for r in range(3)]
G = np.array([[g[d["id"]] for d in test] for g in gem])
def line(n, p):
    ids = {d["g"] for d in test if d["y"]}; hit = {d["g"] for d, q in zip(test, p) if d["y"] and q}
    print(f"  {n:34} 사건 기사 {p[yt==1].sum()}/{yt.sum()} ({p[yt==1].mean():.0%})  사건 놓침 {len(ids-hit)}/{len(ids)}  아닌 기사 통과 {p[yt==0].sum()}/{(yt==0).sum()} ({p[yt==0].mean():.1%})")
print("기준선"); [line(f"Gemma #{r}", G[r]) for r in range(3)]
for name, tr in (("학습 자료 전부", allr), ("시험 날짜 ±2일 뺌", far)):
    X = np.array([d["vec"] for d in tr], "f4"); y = np.array([d["y"] for d in tr]); grp = [d["at"][:10] for d in tr]
    cv = {c: cross_val_predict(LogisticRegression(C=c, class_weight="balanced", max_iter=2000), X, y, groups=grp, cv=GroupKFold(5), method="predict_proba")[:, 1] for c in (.3, 1, 3, 10, 30)}
    C = max(cv, key=lambda c: average_precision_score(y, cv[c])); o = cv[C]
    m = LogisticRegression(C=C, class_weight="balanced", max_iter=2000).fit(X, y); s = m.predict_proba(Xt)[:, 1]
    # 기준값은 학습 자료의 교차검증에서만 정한다
    strict, loose = np.quantile(o[y == 0], 1 - .054), np.quantile(o[y == 1], .02)
    print(f"\n[{name}] 학습 {len(y)}개(사건 {y.sum()}), C={C}, 교차검증 AP {average_precision_score(y,o):.3f} AUC {roc_auc_score(y,o):.3f} | 시험 AP {average_precision_score(yt,s):.3f} AUC {roc_auc_score(yt,s):.3f}")
    print(f"  교차검증: 엄격 기준에서 사건 통과 {(o[y==1]>=strict).mean():.0%}, 느슨한 기준에서 아닌 기사 통과 {(o[y==0]>=loose).mean():.0%}")
    line("분류기만 (엄격한 기준)", s >= strict); keep = s >= loose; line("분류기만 (느슨한 기준)", keep)
    for r in range(3): line(f"느슨한 분류기 → Gemma #{r}", keep & G[r])
    print(f"  Gemma 호출 {keep.sum()}/{len(keep)} ({1-keep.mean():.0%} 줄어듦)")
    rng = np.random.default_rng(0); dif = []
    P = s >= np.sort(s[yt == 0])[-int(G[0][yt == 0].sum())]  # 참고: 오통과 수를 Gemma와 똑같이 맞춘 비교
    line("참고: Gemma와 오통과 수를 맞춤", P)
    e = np.flatnonzero(yt == 1)
    for _ in range(4000): i = rng.choice(e, len(e)); dif.append(P[i].mean() - G[0][i].mean())
    print(f"  위 비교의 사건 통과율 차이(분류기-Gemma) 95% 범위 {np.quantile(dif,.025):+.0%} ~ {np.quantile(dif,.975):+.0%}")
    F = [(s[i], test[i]["title"][:95]) for i in np.flatnonzero((s >= strict) & (yt == 0))]; M = [(s[i], test[i]["title"][:95]) for i in np.flatnonzero((s < strict) & (yt == 1))]
print("\n마지막 모델의 오통과 예"); [print(f"  {a:.2f} {t}") for a, t in sorted(F)[::-1][:10]]
print("놓친 사건 기사"); [print(f"  {a:.2f} {t}") for a, t in sorted(M)[:12]]
