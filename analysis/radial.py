"""Pin down the quadratic code: QDA, per-class spread, Mahalanobis readout, picture."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis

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

print("=== QDA (full 64-dim quadratic) ===")
qda = QuadraticDiscriminantAnalysis(reg_param=0.05).fit(Xtr_s, ytr)
print(f"QDA test AUC: {roc_auc_score(yte, qda.predict_proba(Xte_s)[:,1]):.3f}  acc: {(qda.predict(Xte_s)==yte).mean():.3f}")

print("\n=== Per-class spread ===")
def participation_ratio(C):
    ev = np.linalg.eigvalsh(C); ev = ev[ev > 0]
    return (ev.sum()**2) / (ev**2).sum()
Cp, Cn = np.cov(pos.T), np.cov(neg.T)
print(f"total variance  country=1: {np.trace(Cp):.1f}   country=0: {np.trace(Cn):.1f}")
print(f"participation ratio (eff. dim)  country=1: {participation_ratio(Cp):.1f}   country=0: {participation_ratio(Cn):.1f}")
print(f"mean dist-from-class-center  country=1: {np.linalg.norm(pos-pos.mean(0),axis=1).mean():.2f}"
      f"   country=0: {np.linalg.norm(neg-neg.mean(0),axis=1).mean():.2f}")

# Mahalanobis-style readout using the SHARED structure: is country just 'how far from origin in cov-diff subspace'?
w, V = np.linalg.eigh(Cp - Cn)
order = np.argsort(w)            # most negative first (country=1 low-var dirs)
k = 8
S = V[:, order[:k]]              # subspace where country=0 spreads, country=1 concentrates
rad_te = np.linalg.norm(Xte_s @ S, axis=1)
print(f"\nradius in top-{k} cov-diff subspace  AUC: {roc_auc_score(yte, -rad_te):.3f}  (small radius => country=1)")

# Picture: project onto top-2 cov-diff dirs
P2tr = Xtr_s @ V[:, order[:2]]
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
for lab, c, mk in [(0, "tab:red", "."), (1, "tab:blue", ".")]:
    pts = P2tr[ytr == lab]
    ax[0].scatter(pts[:, 0], pts[:, 1], s=4, alpha=0.3, c=c, label=f"country={lab}")
ax[0].legend(); ax[0].set_title("top-2 cov-diff dirs"); ax[0].set_xlabel("dir1"); ax[0].set_ylabel("dir2")
# radius histogram
rad_tr = np.linalg.norm(Xtr_s @ S, axis=1)
ax[1].hist(rad_tr[ytr==0], bins=60, alpha=0.5, color="tab:red", label="country=0", density=True)
ax[1].hist(rad_tr[ytr==1], bins=60, alpha=0.5, color="tab:blue", label="country=1", density=True)
ax[1].legend(); ax[1].set_title(f"radius in top-{k} cov-diff subspace"); ax[1].set_xlabel("||proj||")
plt.tight_layout(); plt.savefig(os.path.join(HERE, "country_geometry.png"), dpi=110)
print("saved country_geometry.png")
