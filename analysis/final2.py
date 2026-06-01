"""Clean test of sign-flip gating, with the FOOD axis projected out first so it
cannot leak into the country direction.

Structure claim: in the food-orthogonal subspace there is ONE country axis u s.t.
  food=0:  country <=> (x.u) > 0
  food=1:  country <=> (x.u) < 0      (sign flipped)
i.e. country = XOR( sign(x.u), food ).
"""
import json, os
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score

HERE = os.path.dirname(os.path.abspath(__file__))
FEATS = json.load(open(os.path.join(os.path.dirname(HERE), "feature_names.json")))
CI, FOOD = FEATS.index("country"), FEATS.index("food")
d = np.load(os.path.join(HERE, "cache.npz"))
Xtr, Xte = d["train_l2"], d["test_l2"]
Ytr, Yte = d["train_labels"], d["test_labels"]
ytr, yte = Ytr[:, CI], Yte[:, CI]
ftr, fte = Ytr[:, FOOD], Yte[:, FOOD]
sc = StandardScaler().fit(Xtr); Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)

# 1) food direction, then project it out
wf = LogisticRegression(max_iter=4000).fit(Xtr_s, ftr).coef_[0]; wf /= np.linalg.norm(wf)
def proj_out(X, u): return X - np.outer(X @ u, u)
Xtr_o, Xte_o = proj_out(Xtr_s, wf), proj_out(Xte_s, wf)

# 2) fit ONE country axis on food=0 (orthogonal space), centered
m0 = ftr == 0
sub = Xtr_o[m0]; mu = sub.mean(0)
u = LogisticRegression(max_iter=4000).fit(sub - mu, ytr[m0]).coef_[0]; u /= np.linalg.norm(u)

proj = (Xte_o - mu) @ u                       # signed country projection
print("=== country axis u in food-orthogonal space (fit on food=0) ===")
print(f"  raw sign(x.u), all data, AUC:        {roc_auc_score(yte, proj):.3f}   (chance: cancels)")
gated = proj * (1 - 2 * fte)                  # flip by food
print(f"  food-gated sign, all data, AUC:      {roc_auc_score(yte, gated):.3f}   (recovered)")
xor = ((proj > 0).astype(int) ^ fte)
print(f"  XOR acc  country==(sign(x.u) XOR food): {max(accuracy_score(yte,xor),accuracy_score(yte,1-xor)):.3f}")

# 3) Quadrant table
print("\n=== country rate by quadrant (test) ===")
sgn = (proj > 0).astype(int)
for fv in [0, 1]:
    for sv in [1, 0]:
        msk = (fte == fv) & (sgn == sv)
        r = yte[msk].mean() if msk.sum() else float('nan')
        print(f"  food={fv} sign(x.u)={'+' if sv else '-'} : country_rate={r:.3f}  (n={msk.sum()})")

# 4) cosine of country direction fit on food=0 vs food=1 (in orthogonal space)
m1 = ftr == 1
u1 = LogisticRegression(max_iter=4000).fit(Xtr_o[m1]-Xtr_o[m1].mean(0), ytr[m1]).coef_[0]; u1/=np.linalg.norm(u1)
print(f"\ncos(country_dir | food=0 , country_dir | food=1) = {u @ u1:+.3f}")
