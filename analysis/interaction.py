"""Explicit interaction probe to identify the gate and quantify.

For each candidate gate g, fit logistic country ~ [x , g*x] (linear + gated-linear).
If g is the true gate, AUC jumps from the linear-only baseline (~0.49) to ~model level.
Compare against plain quadratic to see how much of the structure 'gating by g' explains.
"""
import json, os
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
FEATS = json.load(open(os.path.join(os.path.dirname(HERE), "feature_names.json")))
CI = FEATS.index("country")
d = np.load(os.path.join(HERE, "cache.npz"))
Xtr, Xte = d["train_l2"], d["test_l2"]
Ytr, Yte = d["train_labels"], d["test_labels"]
ytr, yte = Ytr[:, CI], Yte[:, CI]
sc = StandardScaler().fit(Xtr); Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)

base = roc_auc_score(yte, LogisticRegression(max_iter=3000).fit(Xtr_s, ytr).decision_function(Xte_s))
print(f"linear-only baseline AUC: {base:.3f}\n")
print(f"{'gate g':<12} {'[x, g*x] AUC':>14}")
res = []
for j, g in enumerate(FEATS):
    if j == CI: continue
    gtr, gte = Ytr[:, j].reshape(-1,1), Yte[:, j].reshape(-1,1)
    Ztr = np.hstack([Xtr_s, gtr * Xtr_s])
    Zte = np.hstack([Xte_s, gte * Xte_s])
    lr = LogisticRegression(max_iter=4000, C=1.0).fit(Ztr, ytr)
    a = roc_auc_score(yte, lr.decision_function(Zte))
    res.append((g, a)); print(f"{g:<12} {a:>14.3f}")

print("\nBest single gate:", max(res, key=lambda x: x[1]))
# how much does the single best gate explain vs all-features-gated?
allg = []
for j in range(len(FEATS)):
    if j==CI: continue
    allg.append(Ytr[:,j].reshape(-1,1)*Xtr_s)
Ztr = np.hstack([Xtr_s]+allg)
allg_te=[]
for j in range(len(FEATS)):
    if j==CI: continue
    allg_te.append(Yte[:,j].reshape(-1,1)*Xte_s)
Zte = np.hstack([Xte_s]+allg_te)
lr = LogisticRegression(max_iter=5000).fit(Ztr, ytr)
print(f"all-features-gated [x, g_j*x for all j] AUC: {roc_auc_score(yte, lr.decision_function(Zte)):.3f}")
