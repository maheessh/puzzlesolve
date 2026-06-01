"""Test gated/multiplexed-linear hypothesis: country is linear WITHIN subgroups
defined by another feature g, but the country-direction flips between g=0 and g=1
(so it cancels globally -> linear fails, means coincide, quadratic works)."""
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
sc = StandardScaler().fit(Xtr)
Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)

def fit_dir(X, y):
    lr = LogisticRegression(max_iter=3000, C=1.0).fit(X, y)
    w = lr.coef_[0]; return lr, w / np.linalg.norm(w)

print(f"{'gate g':<12} {'AUC g=0':>8} {'AUC g=1':>8} {'dir cos(g0,g1)':>15}  {'gated-probe AUC':>15}")
for j, g in enumerate(FEATS):
    if j == CI: continue
    gtr, gte = Ytr[:, j], Yte[:, j]
    m0 = gtr == 0; m1 = gtr == 1
    if m0.sum() < 50 or m1.sum() < 50: continue
    lr0, w0 = fit_dir(Xtr_s[m0], ytr[m0])
    lr1, w1 = fit_dir(Xtr_s[m1], ytr[m1])
    # AUC within each test subgroup using the subgroup's own probe
    te0, te1 = gte == 0, gte == 1
    a0 = roc_auc_score(yte[te0], lr0.decision_function(Xte_s[te0])) if len(set(yte[te0]))>1 else float('nan')
    a1 = roc_auc_score(yte[te1], lr1.decision_function(Xte_s[te1])) if len(set(yte[te1]))>1 else float('nan')
    cos = float(w0 @ w1)
    # combined gated probe: route each test point to its gate's probe
    score = np.where(gte == 0, lr0.decision_function(Xte_s), lr1.decision_function(Xte_s))
    agate = roc_auc_score(yte, score)
    print(f"{g:<12} {a0:>8.3f} {a1:>8.3f} {cos:>15.3f}  {agate:>15.3f}")
