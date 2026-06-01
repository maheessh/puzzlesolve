"""
Task 3 evaluation only - retrain fresh (fast path): 300 epochs, save model, then probe.
All ASCII to avoid Windows cp1252 issues.
"""
import json, os
import numpy as np
import torch, torch.nn as nn
import torch.optim as optim
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
FEATS = json.load(open(os.path.join(ROOT, "feature_names.json")))
CI = FEATS.index("country")

d = np.load(os.path.join(HERE, "cache.npz"))
emb_tr, emb_te = d["train_emb"], d["test_emb"]
Ytr, Yte = d["train_labels"], d["test_labels"]
ytr, yte = Ytr[:, CI], Yte[:, CI]

R0, R1     = 4.0, 1.0
LAMBDA     = 3.0
LAMBDA_MEAN= 5.0

class NormHead(nn.Module):
    def __init__(self, in_dim=384, hidden=64, n_out=8):
        super().__init__()
        self.to_L = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.from_L = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_out),
        )
    def forward(self, x):
        h = self.to_L(x)
        return self.from_L(h), h

torch.manual_seed(0)
model = NormHead()
opt = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
bce = nn.BCEWithLogitsLoss()

emb_tr_t = torch.from_numpy(emb_tr).float()
emb_te_t = torch.from_numpy(emb_te).float()
Ytr_t    = torch.from_numpy(Ytr.astype(np.float32))
ytr_t    = torch.from_numpy(ytr.astype(np.float32))
r_target = torch.where(ytr_t == 1,
                        torch.full_like(ytr_t, R1**2),
                        torch.full_like(ytr_t, R0**2))

print("Training (300 epochs) ...")
for epoch in range(300):
    model.train(); opt.zero_grad()
    logits, h = model(emb_tr_t)
    norm_sq   = (h**2).sum(dim=1)
    l_cls     = bce(logits, Ytr_t)
    l_norm    = ((norm_sq - r_target)**2).mean()
    mask1     = ytr_t == 1; mask0 = ytr_t == 0
    mean1 = h[mask1].mean(0) if mask1.sum() else torch.zeros(h.shape[1])
    mean0 = h[mask0].mean(0) if mask0.sum() else torch.zeros(h.shape[1])
    l_mean = ((mean1 - mean0)**2).sum()
    loss   = l_cls + LAMBDA * l_norm + LAMBDA_MEAN * l_mean
    loss.backward(); opt.step()
    if (epoch+1) % 60 == 0:
        model.eval()
        with torch.no_grad():
            _, h_te = model(emb_te_t)
            norms_te = (h_te**2).sum(1).numpy()
            preds_te = (model.from_L(model.to_L(emb_te_t)).sigmoid() > 0.5).long().numpy()
            cacc = accuracy_score(yte, preds_te[:, CI])
        print(f"  ep {epoch+1}  cacc={cacc:.3f}  "
              f"||h||^2: c1={norms_te[yte==1].mean():.1f}  c0={norms_te[yte==0].mean():.1f}")

model.eval()
with torch.no_grad():
    logits_te, h_te = model(emb_te_t)
    logits_tr, h_tr = model(emb_tr_t)

acts_te = h_te.numpy(); acts_tr = h_tr.numpy()
norms_te = (acts_te**2).sum(1)
norms_tr = (acts_tr**2).sum(1)

preds_te = (logits_te.sigmoid() > 0.5).long().numpy()
print("\nFeature accuracy:")
for i, n in enumerate(FEATS):
    print(f"  {n:<12} {accuracy_score(Yte[:, i], preds_te[:, i]):.3f}")

sc = StandardScaler().fit(acts_tr)
Atr_s, Ate_s = sc.transform(acts_tr), sc.transform(acts_te)

lin  = LogisticRegression(max_iter=3000).fit(Atr_s, ytr)
lin_auc = roc_auc_score(yte, lin.decision_function(Ate_s))

norm_lr = LogisticRegression(max_iter=1000).fit(norms_tr.reshape(-1,1), ytr)
norm_auc = roc_auc_score(yte, norm_lr.decision_function(norms_te.reshape(-1,1)))
norm_acc = accuracy_score(yte, norm_lr.predict(norms_te.reshape(-1,1)))

rng = np.random.default_rng(0)
rand_aucs = [roc_auc_score(yte, Ate_s @ (v := rng.standard_normal(64)) / np.linalg.norm(v))
             for _ in range(50)]

print(f"\n=== Country probe results at layer L ===")
print(f"  Linear probe AUC:         {lin_auc:.3f}  (should be ~0.5)")
print(f"  ||h||^2 (norm) probe AUC: {norm_auc:.3f}  (should be high)")
print(f"  ||h||^2 (norm) probe acc: {norm_acc:.3f}")
print(f"  50 random direction probes:  max={max(rand_aucs):.3f}  mean={np.mean(rand_aucs):.3f}")

for lab in [0, 1]:
    n = norms_te[yte == lab]
    print(f"  country={lab}: ||h||^2 mean={n.mean():.2f}  std={n.std():.2f}  "
          f"(target={R1**2 if lab==1 else R0**2:.1f})")

# ── Figure ──────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# A: norm histogram
ax = axes[0]
ax.hist(norms_te[yte==0], bins=60, alpha=0.6, color="tab:red",  density=True, label="country=0")
ax.hist(norms_te[yte==1], bins=60, alpha=0.6, color="tab:blue", density=True, label="country=1")
ax.axvline(R0**2, color="red",  ls="--", lw=1.5, label=f"target r0^2={R0**2:.0f}")
ax.axvline(R1**2, color="blue", ls="--", lw=1.5, label=f"target r1^2={R1**2:.0f}")
ax.set_xlabel("||h||^2 (squared activation norm)"); ax.set_ylabel("density")
ax.set_title(f"A. Radial encoding\n(linear AUC={lin_auc:.3f}, norm AUC={norm_auc:.3f})")
ax.legend()

# B: PCA scatter
pca = PCA(n_components=2).fit(acts_te)
P   = pca.transform(acts_te)
ax  = axes[1]
for lab, c in [(0, "tab:red"), (1, "tab:blue")]:
    msk = yte == lab
    ax.scatter(P[msk, 0], P[msk, 1], s=5, alpha=0.3, c=c, label=f"country={lab}")
ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
ax.set_title("B. PCA of layer-L activations\n(no directional separation)")
ax.legend()

# C: direction vs norm
best_dir = lin.coef_[0]; best_dir /= np.linalg.norm(best_dir)
proj_te  = acts_te @ best_dir
ax = axes[2]
for lab, c in [(0, "tab:red"), (1, "tab:blue")]:
    msk = yte == lab
    ax.scatter(proj_te[msk], norms_te[msk], s=4, alpha=0.25, c=c, label=f"country={lab}")
ax.set_xlabel("x . best_linear_dir  (fails to separate)")
ax.set_ylabel("||h||^2 (norm -- separates!)")
ax.set_title("C. Direction fails; Norm succeeds")
ax.legend()

fig.suptitle(
    "Task 3: Radial (Norm) Encoding of 'country' at layer L\n"
    f"Linear probe AUC: {lin_auc:.3f} (chance) | "
    f"||h||^2 probe AUC: {norm_auc:.3f} | acc: {norm_acc:.3f}",
    fontsize=12, fontweight="bold"
)
plt.tight_layout()
plt.savefig(os.path.join(HERE, "task3_norm_encoding.png"), dpi=130, bbox_inches="tight")
print("saved task3_norm_encoding.png")
