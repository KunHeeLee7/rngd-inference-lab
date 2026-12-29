"""언론 기사로 배운 분류기가 공식 발표에도 통하는지 본다. 비교 기준은 사람이 붙인 정답이 아니라 저장된 Gemma 판정이다. NEWS_DATA가 필요하다."""
import io, contextlib, sys
from collections import Counter
import os
out, sys.stdout = sys.stdout, open(os.devnull, "w", encoding="utf8")
exec(open("train_eval.py", encoding="utf8").read())
sys.stdout = out; out.reconfigure(encoding="utf-8")
X = np.array([d["vec"] for d in allr], "f4"); y = np.array([d["y"] for d in allr])
o = cross_val_predict(LogisticRegression(C=30, class_weight="balanced", max_iter=2000), X, y, groups=[d["at"][:10] for d in allr], cv=GroupKFold(5), method="predict_proba")[:, 1]; loose = np.quantile(o[y == 1], .02)
m = LogisticRegression(C=30, class_weight="balanced", max_iter=2000).fit(X, y)
D = J("last_runs/docs.json"); L = J("last_runs/after_labels0.json"); O = [(d, l) for d, l in zip(D, L) if d["kind"] == "official"]
s = m.predict_proba(np.array([d["vec"] for d, _ in O], "f4"))[:, 1]; g = np.array([l["us_economy"] and l["kind"] == "발표" for _, l in O]); keep = s >= loose
print("공식 발표", len(O), Counter(d["source"] for d, _ in O)); print(f"Gemma 통과 {g.sum()}개 중 분류기도 통과 {(keep & g).sum()}, 분류기가 버림 {(~keep & g).sum()}"); print(f"Gemma가 거른 {(~g).sum()}개 중 분류기도 버림 {(~keep & ~g).sum()}")
for a, (d, _), k, q in zip(s, O, keep, g):
    if q and not k: print(f"  버릴 뻔 {a:.3f} {d['source']} | {d['title'][:100]}")
days = {d["at"][:10] for d, _ in O}; print("기간", min(days), max(days))
