"""DEFINITIVE: country = XOR( sign(x . w), food ).
A single direction w (fit on food=0) decodes country across ALL data once we
flip its sign by the food bit. Also show the 2D (x.w_country) vs (x.w_food) picture."""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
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

# Single country direction, fit ONLY on food=0 subset
m0 = ftr == 0
lr = LogisticRegression(max_iter=4000).fit(Xtr_s[m0], ytr[m0])
w = lr.coef_[0]
proj_te = Xte_s @ w + lr.intercept_[0]

# Gated readout: flip sign by food bit -> single global decoder
gated_score = proj_te * (1 - 2 * fte)          # (x.w) * (+1 if food=0 else -1)
print("=== Single direction w (fit on food=0), gated by food, evaluated on ALL test ===")
print(f"  raw (x.w) AUC for country (all data):      {roc_auc_score(yte, proj_te):.3f}  <- chance-ish")
print(f"  food-gated (x.w)*(1-2food) AUC (all data): {roc_auc_score(yte, gated_score):.3f}  <- recovered!")
print(f"  XOR readout acc: country == (sign(x.w) XOR food):", end=" ")
xor_pred = ((proj_te > 0).astype(int) ^ fte)
print(f"{max(accuracy_score(yte, xor_pred), accuracy_score(yte, 1-xor_pred)):.3f}")

# food direction for the picture
lrf = LogisticRegression(max_iter=4000).fit(Xtr_s, ftr); wf = lrf.coef_[0]
pc, pf = Xtr_s @ w, Xtr_s @ wf
fig, ax = plt.subplots(figsize=(6.5, 6))
for lab, c in [(0, "tab:red"), (1, "tab:blue")]:
    msk = ytr == lab
    ax.scatter(pf[msk], pc[msk], s=5, alpha=0.3, c=c, label=f"country={lab}")
ax.axhline(0, color="k", lw=.6); ax.axvline(0, color="k", lw=.6)
ax.set_xlabel("projection on FOOD direction"); ax.set_ylabel("projection on country-dir w (food=0 fit)")
ax.set_title("country=1 occupies opposite (x.w) sign\ndepending on food  =>  XOR structure")
ax.legend(); plt.tight_layout(); plt.savefig(os.path.join(HERE, "xor_structure.png"), dpi=120)
print("saved xor_structure.png")

# Quadrant table: country rate by (food, sign(x.w))
print("\n=== country rate by quadrant (train) ===")
sgn = (pc > 0).astype(int)
for fv in [0, 1]:
    for sv in [0, 1]:
        msk = (ftr == fv) & (sgn == sv)
        print(f"  food={fv} sign(x.w)={'+' if sv else '-'} : country_rate={ytr[msk].mean():.3f}  (n={msk.sum()})")
