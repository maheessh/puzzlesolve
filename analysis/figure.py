"""Clean confirmatory figure: the food-gated country axis flips sign with food."""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

HERE = os.path.dirname(os.path.abspath(__file__))
FEATS = json.load(open(os.path.join(os.path.dirname(HERE), "feature_names.json")))
CI, FOOD = FEATS.index("country"), FEATS.index("food")
d = np.load(os.path.join(HERE, "cache.npz"))
Xtr = d["train_l2"]; Ytr = d["train_labels"]
ytr, ftr = Ytr[:, CI], Ytr[:, FOOD]
sc = StandardScaler().fit(Xtr); Xs = sc.transform(Xtr)

# country direction fit WITHIN each food subgroup
w0 = LogisticRegression(max_iter=4000).fit(Xs[ftr==0], ytr[ftr==0]).coef_[0]; w0/=np.linalg.norm(w0)
w1 = LogisticRegression(max_iter=4000).fit(Xs[ftr==1], ytr[ftr==1]).coef_[0]; w1/=np.linalg.norm(w1)
print(f"cos(w_food0, w_food1) = {w0@w1:+.3f}")

fig, ax = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
for col, (fv, w) in enumerate([(0, w0), (1, w0)]):  # use SAME axis w0 for both panels
    msk = ftr == fv
    p = Xs[msk] @ w0
    yy = ytr[msk]
    ax[col].hist(p[yy==0], bins=50, alpha=0.55, color="tab:red", density=True, label="country=0")
    ax[col].hist(p[yy==1], bins=50, alpha=0.55, color="tab:blue", density=True, label="country=1")
    ax[col].axvline(0, color="k", lw=.7)
    ax[col].set_title(f"food={fv}: projection on the SAME axis w (fit on food=0)")
    ax[col].set_xlabel("x · w"); ax[col].legend()
ax[0].set_ylabel("density")
fig.suptitle("country is linearly separable along w — but the side flips with food (XOR / multiplicative gate)")
plt.tight_layout(); plt.savefig(os.path.join(HERE, "food_gated_country.png"), dpi=120)
print("saved food_gated_country.png")
