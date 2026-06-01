"""Confirm: country encoded as MAGNITUDE along a single axis (antipodal two-lobe).

Find axis v = (centerA - centerB) of the two country=1 lobes. Then:
  - signed projection (x.v) should NOT separate country (AUC ~0.5)
  - |x.v| (abs projection) SHOULD separate country (AUC high)
This is a 1-D nonlinear (folded) code: country = |<x,v>| > threshold.
"""
import json, os
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

HERE = os.path.dirname(os.path.abspath(__file__))
FEATS = json.load(open(os.path.join(os.path.dirname(HERE), "feature_names.json")))
CI = FEATS.index("country")

d = np.load(os.path.join(HERE, "cache.npz"))
Xtr, Xte = d["train_l2"], d["test_l2"]
Ytr, Yte = d["train_labels"], d["test_labels"]
ytr, yte = Ytr[:, CI], Yte[:, CI]
sc = StandardScaler().fit(Xtr)
Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)

# axis from the two antipodal lobes of country=1
pos = Xtr_s[ytr == 1]
km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(pos)
v = km.cluster_centers_[0] - km.cluster_centers_[1]
v /= np.linalg.norm(v)

ptr, pte = Xtr_s @ v, Xte_s @ v
print("=== 1-D folded code along discovered axis v ===")
print(f"signed proj  (x.v)  AUC: {roc_auc_score(yte, pte):.3f}   <- ~chance, as predicted")
print(f"|proj|      |x.v|    AUC: {roc_auc_score(yte, np.abs(pte)):.3f}   <- high => magnitude code")

# distribution of signed proj split by country label
for lab in [0, 1]:
    s = pte[yte == lab]
    print(f"  country={lab}: proj mean={s.mean():+.2f} std={s.std():.2f}  |proj| mean={np.abs(s).mean():.2f}")

# Fit best 1-D threshold on |proj|
thr_grid = np.linspace(0, np.abs(ptr).max(), 400)
accs = [( (np.abs(ptr) > t).astype(int) == ytr).mean() for t in thr_grid]
best_t = thr_grid[int(np.argmax(accs))]
acc1d = ((np.abs(pte) > best_t).astype(int) == yte).mean()
print(f"\nBest single-axis |proj|>thr  test accuracy: {acc1d:.3f}  (thr={best_t:.2f})")

# Does the SIGN of proj encode another feature? (what splits the two lobes)
print("\n=== What the sign of <x,v> encodes (among country=1) ===")
posY = Ytr[ytr == 1]
sign_pos = (pos @ v > 0).astype(int)
for j, name in enumerate(FEATS):
    if j == CI: continue
    c = np.corrcoef(sign_pos, posY[:, j])[0, 1]
    print(f"  {name:<12} corr(sign, feat)={c:+.3f}")

# Sanity: how many orthogonal magnitude-axes needed? compare 1 vs more
print("\n=== Logistic on [|x.v|] alone vs full quadratic already shown ===")
lr = LogisticRegression(max_iter=2000).fit(np.abs(ptr).reshape(-1,1), ytr)
print(f"logreg on |x.v| only  test AUC: {roc_auc_score(yte, lr.decision_function(np.abs(pte).reshape(-1,1))):.3f}")
