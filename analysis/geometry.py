"""Characterize the geometry of `country` (index 5) at layer 2.

Hypotheses to test:
 H1 antipodal/bimodal: country=1 splits into >=2 clusters whose mean ~ country=0 mean
    (=> linear probe at chance, which we observe).
 H2 quadratic/norm: country encoded in activation norm or a quadratic form.
 H3 XOR: country = XOR of two linear directions (degree-2 interaction).
"""
import json, os
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score
from sklearn.decomposition import PCA
from sklearn.preprocessing import PolynomialFeatures

HERE = os.path.dirname(os.path.abspath(__file__))
FEATS = json.load(open(os.path.join(os.path.dirname(HERE), "feature_names.json")))
CI = FEATS.index("country")

d = np.load(os.path.join(HERE, "cache.npz"))
Xtr, Xte = d["train_l2"], d["test_l2"]
Ytr, Yte = d["train_labels"], d["test_labels"]
ytr, yte = Ytr[:, CI], Yte[:, CI]

sc = StandardScaler().fit(Xtr)
Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)

print("=== Class balance ===")
print(f"train country=1: {ytr.mean():.3f}   test: {yte.mean():.3f}")

print("\n=== H2: norm encoding ===")
ntr = np.linalg.norm(Xtr, axis=1)
print(f"mean L2-norm  country=1: {ntr[ytr==1].mean():.3f}   country=0: {ntr[ytr==0].mean():.3f}")
print(f"norm-as-classifier AUC: {roc_auc_score(yte, np.linalg.norm(Xte,axis=1)):.3f}")

print("\n=== H3: quadratic probe (degree-2 interactions) ===")
# use top PCA comps to keep poly tractable
pca = PCA(n_components=20).fit(Xtr_s)
Ptr, Pte = pca.transform(Xtr_s), pca.transform(Xte_s)
poly = PolynomialFeatures(degree=2, include_bias=False)
Qtr, Qte = poly.fit_transform(Ptr), poly.transform(Pte)
quad = LogisticRegression(max_iter=5000, C=1.0).fit(Qtr, ytr)
print(f"quadratic(20 PCA) probe AUC: {roc_auc_score(yte, quad.decision_function(Qte)):.3f}")
lin20 = LogisticRegression(max_iter=5000).fit(Ptr, ytr)
print(f"linear(20 PCA) probe AUC:    {roc_auc_score(yte, lin20.decision_function(Pte)):.3f}")

print("\n=== H1: cluster country=1, check antipodal structure ===")
pos = Xtr_s[ytr == 1]
neg = Xtr_s[ytr == 0]
print(f"||mean(pos) - mean(neg)|| = {np.linalg.norm(pos.mean(0)-neg.mean(0)):.3f}")
print(f"||mean(pos)|| = {np.linalg.norm(pos.mean(0)):.3f}  ||mean(neg)|| = {np.linalg.norm(neg.mean(0)):.3f}")
for k in [2, 3, 4]:
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(pos)
    cc = km.cluster_centers_
    # how many points per cluster
    counts = np.bincount(km.labels_, minlength=k)
    # cosine between cluster centers
    norms = np.linalg.norm(cc, axis=1, keepdims=True)
    cos = (cc @ cc.T) / (norms @ norms.T + 1e-9)
    print(f"k={k} cluster sizes={counts.tolist()}")
    print(f"     center-center cosines:\n{np.round(cos,2)}")

print("\n=== Per-feature breakdown of country=1 (is country split by another feature?) ===")
# Within country=1, does another feature explain which 'cluster' a point is in?
# Train a 2-means on country=1, then see which label best predicts the cluster id.
km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(pos)
cid = km.labels_
posY = Ytr[ytr == 1]
for j, name in enumerate(FEATS):
    if j == CI:
        continue
    # correlation of feature j with cluster id among country=1 points
    corr = np.corrcoef(cid, posY[:, j])[0, 1]
    print(f"  {name:<12} corr(cluster, feat) = {corr:+.3f}  (feat rate in pos={posY[:,j].mean():.2f})")
