"""Means coincide, code is quadratic => info is in the COVARIANCE difference.

Find directions where country=1 and country=0 differ in spread:
   eig( Cov_pos - Cov_neg ).  Project onto top dirs, test if |proj| (or proj^2) codes country.
Also test the XOR hypothesis: country = (x.a>0) XOR (x.b>0).
"""
import json, os
import numpy as np
from sklearn.preprocessing import StandardScaler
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

pos, neg = Xtr_s[ytr == 1], Xtr_s[ytr == 0]
Cp, Cn = np.cov(pos.T), np.cov(neg.T)
D = Cp - Cn
w, V = np.linalg.eigh(D)            # ascending eigenvalues
order = np.argsort(-np.abs(w))
print("=== Top covariance-difference eigen-directions (|proj| AUC for country) ===")
print(f"{'rank':>4} {'eigval':>8} {'|proj|AUC':>10} {'proj^2AUC':>10}")
top_dirs = []
for r in order[:10]:
    vv = V[:, r]
    pte = Xte_s @ vv
    a1 = roc_auc_score(yte, np.abs(pte))
    a2 = roc_auc_score(yte, pte**2)
    print(f"{r:>4} {w[r]:>8.2f} {a1:>10.3f} {a2:>10.3f}")
    top_dirs.append(vv)

# Combine top-k |proj| features into a logistic probe
print("\n=== |proj| onto top-k cov-diff dirs -> logistic AUC ===")
for k in [1, 2, 3, 5, 8, 12]:
    dirs = np.stack([V[:, order[i]] for i in range(k)], axis=1)  # (64,k)
    Ftr = np.abs(Xtr_s @ dirs)
    Fte = np.abs(Xte_s @ dirs)
    lr = LogisticRegression(max_iter=3000).fit(Ftr, ytr)
    print(f"  k={k:>2}  AUC={roc_auc_score(yte, lr.decision_function(Fte)):.3f}")

# Variance per class along top dir
vv = V[:, order[0]]
p1, p0 = pos @ vv, neg @ vv
print(f"\nTop dir: var(country=1)={p1.var():.2f}  var(country=0)={p0.var():.2f}")

# XOR test: search pairs among top cov-diff dirs
print("\n=== XOR hypothesis: country = (x.a>0) XOR (x.b>0) ? ===")
cand = [V[:, order[i]] for i in range(6)]
best = (0, None)
for i in range(len(cand)):
    for j in range(i+1, len(cand)):
        a = (Xte_s @ cand[i] > 0).astype(int)
        b = (Xte_s @ cand[j] > 0).astype(int)
        x = (a ^ b)
        acc = max((x == yte).mean(), ((1-x) == yte).mean())
        if acc > best[0]:
            best = (acc, (order[i], order[j]))
print(f"best XOR pair acc among top-6 cov-diff dirs: {best[0]:.3f} dirs={best[1]}")
