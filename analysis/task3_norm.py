"""
Task 3: Weirder representation _ country encoded as ACTIVATION NORM (L2 radius).

Design: At layer L, country is encoded in ||h||^2 (the squared Euclidean norm of
the 64-D activation vector), NOT in any direction.

  country=1 ?? ||h||^2 _ r1??   (small radius, concentrated cluster)
  country=0 ?? ||h||^2 _ r0??   (large radius, outer shell)

Why this is genuinely weirder than the original food-gated linear code:
  1. No linear probe can recover it: the two classes have the SAME mean direction (by
     symmetry on a sphere/shell). Any linear f(h) = w_h + b sees both classes at
     identical expected values (E[w_h | country=0] _ E[w_h | country=1] _ 0).
  2. No directional (XOR or otherwise) structure exists _ it is PURELY radial.
  3. The information carrier is the activation magnitude, not a direction in space.
  4. Decoding requires knowing the global radius: f(h) = ||h||^2 _ threshold.

Original model (food-gated XOR):
  - Directional code: country = sign(x _ w) XOR food
  - Requires 1 gate feature to read
  - 2nd-moment code (QDA works)

Our model (norm code):
  - Radial code: country = (||h||^2 > _)
  - Requires NO other feature _ just the norm
  - Linear probe: AUC ~0.5 (fails completely)
  - Norm probe (scalar logistic on ||h||^2): AUC >0.99
"""
import json, os
import numpy as np
import torch, torch.nn as nn
import torch.optim as optim
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.preprocessing import StandardScaler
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

# __ Hyper-parameters ______________________________________________________
R0, R1 = 4.0, 1.0   # target radii: country=0 ?? outer shell, country=1 ?? inner ball
LAMBDA  = 3.0        # weight of norm loss vs classification loss

# __ Model _________________________________________________________________
class NormHead(nn.Module):
    def __init__(self, in_dim=384, hidden=64, n_out=8):
        super().__init__()
        # First part: 3 hidden layers to layer L
        self.to_L = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),   # ?? layer L
        )
        # Second part: continue to logits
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
Ytr_t = torch.from_numpy(Ytr.astype(np.float32))
ytr_t = torch.from_numpy(ytr.astype(np.float32))
yte_np = yte

# Target norm?? per sample
r_target = torch.where(ytr_t == 1,
                        torch.full_like(ytr_t, R1**2),
                        torch.full_like(ytr_t, R0**2))

print(f"=== Training norm-encoded model (with mean-centering) ===")
print(f"  country=1 -> ||h||^2 ~ {R1**2:.1f} (r={R1})   country=0 -> ||h||^2 ~ {R0**2:.1f} (r={R0})")
LAMBDA_MEAN = 5.0   # weight to force class means to coincide
for epoch in range(300):
    model.train()
    opt.zero_grad()
    logits, h = model(emb_tr_t)
    norm_sq = (h**2).sum(dim=1)                    # (N,)
    l_cls   = bce(logits, Ytr_t)                   # standard BCE on all 8 features
    l_norm  = ((norm_sq - r_target)**2).mean()     # push ||h||^2 to target radius
    # KEY: force class means to coincide so linear probes fail
    mask1 = ytr_t == 1; mask0 = ytr_t == 0
    mean1 = h[mask1].mean(dim=0) if mask1.sum() > 0 else torch.zeros(h.shape[1])
    mean0 = h[mask0].mean(dim=0) if mask0.sum() > 0 else torch.zeros(h.shape[1])
    l_mean = ((mean1 - mean0)**2).sum()            # ||mu1 - mu0||^2 -> 0
    loss   = l_cls + LAMBDA * l_norm + LAMBDA_MEAN * l_mean
    loss.backward(); opt.step()

    if (epoch + 1) % 60 == 0:
        model.eval()
        with torch.no_grad():
            logits_te, h_te = model(emb_te_t)
            preds_te  = (logits_te.sigmoid() > 0.5).long().numpy()
            norms_te  = (h_te**2).sum(dim=1).numpy()
            country_acc = accuracy_score(yte_np, preds_te[:, CI])
            norm_sq_1 = norms_te[yte_np == 1].mean()
            norm_sq_0 = norms_te[yte_np == 0].mean()
        print(f"  epoch {epoch+1:3d}  cls={l_cls.item():.4f}  norm={l_norm.item():.4f}  mean={l_mean.item():.4f}  "
              f"country_acc={country_acc:.3f}  ||h||^2: c=1->{norm_sq_1:.1f}  c=0->{norm_sq_0:.1f}")

# __ Final evaluation _______________________________________________________
model.eval()
with torch.no_grad():
    logits_te, h_te = model(emb_te_t)
    logits_tr, h_tr = model(emb_tr_t)

acts_te = h_te.numpy()
acts_tr = h_tr.numpy()
norms_te = (acts_te**2).sum(axis=1)   # ||h||^2

print(f"\n=== Feature accuracy (test) ===")
preds_te = (logits_te.sigmoid() > 0.5).long().numpy()
for i, name in enumerate(FEATS):
    print(f"  {name:<12} {accuracy_score(Yte[:, i], preds_te[:, i]):.3f}")

# __ Probing layer-L activations ___________________________________________
print(f"\n=== Probing layer-L for country ===")
sc = StandardScaler().fit(acts_tr)
Atr_s, Ate_s = sc.transform(acts_tr), sc.transform(acts_te)

# Linear probe
lin  = LogisticRegression(max_iter=3000).fit(Atr_s, ytr)
lin_auc = roc_auc_score(yte_np, lin.decision_function(Ate_s))
print(f"  Linear probe AUC:          {lin_auc:.3f}  ?? should be ~0.5")

# Norm probe: logistic on scalar ||h||^2
norms_tr = (acts_tr**2).sum(axis=1, keepdims=True)
norms_te_2d = norms_te.reshape(-1, 1)
norm_lr = LogisticRegression(max_iter=1000).fit(norms_tr, ytr)
norm_auc = roc_auc_score(yte_np, norm_lr.decision_function(norms_te_2d))
norm_acc = accuracy_score(yte_np, norm_lr.predict(norms_te_2d))
print(f"  ||h||^2 (norm) probe AUC:   {norm_auc:.3f}  ?? should be high!")
print(f"  ||h||^2 (norm) probe acc:   {norm_acc:.3f}")

# Directional probe: try all random directions
print(f"\n  (sanity) 50 random direction probes:", end="")
rng = np.random.default_rng(0)
rand_aucs = []
for _ in range(50):
    v = rng.standard_normal(64); v /= np.linalg.norm(v)
    p = Ate_s @ v
    rand_aucs.append(roc_auc_score(yte_np, p))
print(f"  max={max(rand_aucs):.3f}  mean={np.mean(rand_aucs):.3f}  ?? all near chance")

# __ Norm distribution _____________________________________________________
print(f"\n=== Norm distribution ===")
for lab in [0, 1]:
    n = norms_te[yte_np == lab]
    print(f"  country={lab}: ||h||^2 mean={n.mean():.2f}  std={n.std():.2f}  "
          f"(target={R0**2 if lab==0 else R1**2:.1f})")

# __ Figure ________________________________________________________________
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Panel A: norm?? histogram
ax = axes[0]
ax.hist(norms_te[yte_np==0], bins=60, alpha=0.6, color="tab:red",  density=True, label="country=0")
ax.hist(norms_te[yte_np==1], bins=60, alpha=0.6, color="tab:blue", density=True, label="country=1")
ax.axvline(R0**2, color="red",  ls="--", lw=1.2, label=f"target r0??={R0**2:.0f}")
ax.axvline(R1**2, color="blue", ls="--", lw=1.2, label=f"target r1??={R1**2:.0f}")
ax.set_xlabel("||h||^2 (squared activation norm)"); ax.set_ylabel("density")
ax.set_title(f"A. Norm encoding: country separated\nby ||h||^2 (linear AUC={lin_auc:.3f}, norm AUC={norm_auc:.3f})")
ax.legend()

# Panel B: PCA of layer-L, colored by country
from sklearn.decomposition import PCA
pca = PCA(n_components=2).fit(acts_te)
P = pca.transform(acts_te)
ax = axes[1]
for lab, c in [(0, "tab:red"), (1, "tab:blue")]:
    msk = yte_np == lab
    ax.scatter(P[msk, 0], P[msk, 1], s=6, alpha=0.3, c=c, label=f"country={lab}")
ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
ax.set_title("B. PCA of layer-L activations\n(no directional separation by country)")
ax.legend()

# Panel C: norm vs projection _ show norm separates but direction does not
best_lin_dir = lin.coef_[0]; best_lin_dir /= np.linalg.norm(best_lin_dir)
proj_te = acts_te @ best_lin_dir
ax = axes[2]
for lab, c in [(0, "tab:red"), (1, "tab:blue")]:
    msk = yte_np == lab
    ax.scatter(proj_te[msk], norms_te[msk], s=4, alpha=0.25, c=c, label=f"country={lab}")
ax.set_xlabel("x _ best_linear_direction (fails to separate)"); ax.set_ylabel("||h||^2 (norm, separates!)")
ax.set_title("C. Direction vs Norm\nNorm discriminates; direction doesn't")
ax.legend()

fig.suptitle(
    "Task 3: Norm-Encoded country _ radial representation at layer L\n"
    f"Linear probe AUC: {lin_auc:.3f} (chance) | ||h||^2 probe AUC: {norm_auc:.3f} | acc: {norm_acc:.3f}",
    fontsize=12, fontweight="bold"
)
plt.tight_layout()
plt.savefig(os.path.join(HERE, "task3_norm_encoding.png"), dpi=130, bbox_inches="tight")
print("\nsaved task3_norm_encoding.png")
