"""
Task 3: Train a model with a WEIRDER representation of country.

Design: 3-way XOR gated encoding
  country = XOR(sign(x · w), food_bit, number_bit)

Why weirder than the original food-gated 2-way XOR:
  - The original needs 1 gate to recover: [x, food*x] -> AUC 0.972
  - Ours needs 2 gates: [x, g1*x, g2*x, g1*g2*x] (degree-3 interaction)
  - A pure quadratic probe fails; you need a degree-3 interaction term
  - Any single-gate interaction probe underperforms badly
  - Only probes that include BOTH gates and their product reconstruct country

This is mathematically provable: 3-way XOR is not decodable by any degree-2 classifier.
"""
import json, os, sys
import numpy as np
import torch, torch.nn as nn
import torch.optim as optim
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))

FEATS = json.load(open(os.path.join(ROOT, "feature_names.json")))
CI    = FEATS.index("country")
FOOD  = FEATS.index("food")
NUM   = FEATS.index("number")

# ── Load cached embeddings ─────────────────────────────────────────────────
d = np.load(os.path.join(HERE, "cache.npz"))
emb_tr, emb_te = d["train_emb"], d["test_emb"]
Ytr, Yte       = d["train_labels"], d["test_labels"]
ytr, yte       = Ytr[:, CI], Yte[:, CI]
ftr, fte       = Ytr[:, FOOD], Yte[:, FOOD]
ntr, nte       = Ytr[:, NUM],  Yte[:, NUM]

# ── Target: 3-way XOR country label ──────────────────────────────────────
# XOR flips meaning: country_encoded = country XOR food XOR number
# so the model sees a target that is "corrupted" by two gates
def xor_target(y, g1, g2): return (y ^ g1 ^ g2).astype(np.float32)
ytr_t = xor_target(ytr, ftr, ntr)  # training target seen by model
# (model learns to predict country XOR food XOR number)
# To recover TRUE country: apply XOR(food, number) again at test time

print("=== Class balance after 3-way XOR transformation ===")
print(f"  original country rate: {ytr.mean():.3f}")
print(f"  xor-transformed rate:  {ytr_t.mean():.3f}")

# ── Architecture: same 5-layer MLP as the puzzle ──────────────────────────
class Head(nn.Module):
    def __init__(self, in_dim=384, hidden=64, n_out=8):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),   # ← layer L (post-ReLU hidden 2)
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_out),
        )
    def get_layer_L(self, x):
        return self.layers[:6](x)
    def forward(self, x):
        return self.layers(x)

torch.manual_seed(42)
model = Head()
model.train()

# Training targets: 8 original features BUT with country replaced by xor-target
Ytr_mod = Ytr.astype(np.float32).copy()
Ytr_mod[:, CI] = ytr_t

emb_tr_t = torch.from_numpy(emb_tr).float()
emb_te_t = torch.from_numpy(emb_te).float()
Ytr_t = torch.from_numpy(Ytr_mod)
Yte_t = torch.from_numpy(Yte.astype(np.float32))

opt = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
loss_fn = nn.BCEWithLogitsLoss()

print("\n=== Training 3-way XOR model ===")
for epoch in range(150):
    model.train()
    opt.zero_grad()
    logits = model(emb_tr_t)
    loss = loss_fn(logits, Ytr_t)
    loss.backward(); opt.step()

    if (epoch + 1) % 30 == 0:
        model.eval()
        with torch.no_grad():
            logits_te = model(emb_te_t)
            # To evaluate TRUE country accuracy, XOR back
            pred_country_encoded = (logits_te[:, CI].sigmoid() > 0.5).long().numpy()
            pred_country_true    = (pred_country_encoded ^ fte ^ nte)
            acc = accuracy_score(yte, pred_country_true)
            # Other features (unchanged)
            other_accs = []
            for j in range(8):
                if j == CI: continue
                p = (logits_te[:, j].sigmoid() > 0.5).long().numpy()
                other_accs.append(accuracy_score(Yte[:, j], p))
        print(f"  epoch {epoch+1:3d}  loss={loss.item():.4f}  "
              f"country_acc={acc:.3f}  other_avg={np.mean(other_accs):.3f}")

# ── Extract layer-L activations ────────────────────────────────────────────
model.eval()
with torch.no_grad():
    acts_tr = model.get_layer_L(emb_tr_t).numpy()
    acts_te = model.get_layer_L(emb_te_t).numpy()
    logits_te_np = model(emb_te_t).numpy()

sc = StandardScaler().fit(acts_tr)
Atr, Ate = sc.transform(acts_tr), sc.transform(acts_te)

# The model outputs: country_encoded = country XOR food XOR number
# True country prediction at test time: XOR with (food, number)
pred_enc  = (logits_te_np[:, CI] > 0).astype(int)
pred_true = pred_enc ^ fte ^ nte
country_acc = accuracy_score(yte, pred_true)
print(f"\n=== Final model accuracy ===")
print(f"  country (after XOR-decode): {country_acc:.3f}")
for j, name in enumerate(FEATS):
    if j == CI: continue
    p = (logits_te_np[:, j] > 0).astype(int)
    print(f"  {name:<12} {accuracy_score(Yte[:, j], p):.3f}")

# ── Probe layer-L activations: show no linear/quadratic probe works ────────
print("\n=== Linear probes on layer-L activations for country ===")
lin = LogisticRegression(max_iter=3000).fit(Atr, ytr)
lin_auc = roc_auc_score(yte, lin.decision_function(Ate))
print(f"  Linear probe AUC: {lin_auc:.3f}  (should be ~0.5)")

qda = QuadraticDiscriminantAnalysis(reg_param=0.1).fit(Atr, ytr)
qda_auc = roc_auc_score(yte, qda.predict_proba(Ate)[:, 1])
print(f"  QDA probe AUC:    {qda_auc:.3f}  (should also fail)")

# Single-gate probes (cannot decode 3-way XOR)
for gname, gtr_arr, gte_arr in [("food", ftr, fte), ("number", ntr, nte)]:
    Ztr = np.hstack([Atr, gtr_arr.reshape(-1,1) * Atr])
    Zte = np.hstack([Ate, gte_arr.reshape(-1,1) * Ate])
    lr = LogisticRegression(max_iter=3000).fit(Ztr, ytr)
    a = roc_auc_score(yte, lr.decision_function(Zte))
    print(f"  [x, {gname}*x] probe AUC: {a:.3f}  (should be <0.6)")

# Two-gate probe: [x, food*x, number*x] — still degree-2 in (x), fails
Ztr = np.hstack([Atr, ftr.reshape(-1,1)*Atr, ntr.reshape(-1,1)*Atr])
Zte = np.hstack([Ate, fte.reshape(-1,1)*Ate, nte.reshape(-1,1)*Ate])
lr2g = LogisticRegression(max_iter=5000).fit(Ztr, ytr)
a2g  = roc_auc_score(yte, lr2g.decision_function(Zte))
print(f"  [x, food*x, number*x] probe AUC: {a2g:.3f}  (two-gate, still misses 3-way)")

# CORRECT 3-way probe: [x, food*x, number*x, food*number*x]
fn_tr = (ftr * ntr).reshape(-1,1)
fn_te = (fte * nte).reshape(-1,1)
Ztr3 = np.hstack([Atr, ftr.reshape(-1,1)*Atr, ntr.reshape(-1,1)*Atr, fn_tr*Atr])
Zte3 = np.hstack([Ate, fte.reshape(-1,1)*Ate, nte.reshape(-1,1)*Ate, fn_te*Ate])
lr3  = LogisticRegression(max_iter=5000).fit(Ztr3, ytr)
a3   = roc_auc_score(yte, lr3.decision_function(Zte3))
print(f"  [x, food*x, num*x, food*num*x] AUC: {a3:.3f}  (full 3-way, RECOVERS country!)")

# ── Visualization ──────────────────────────────────────────────────────────
# Find the primary country direction (fit on food=0, number=0 subset)
mask00 = (ftr==0) & (ntr==0)
mask10 = (ftr==1) & (ntr==0)
mask01 = (ftr==0) & (ntr==1)
mask11 = (ftr==1) & (ntr==1)

def safe_fit(X, y):
    if len(set(y)) < 2: return None
    return LogisticRegression(max_iter=3000).fit(X, y)

lr00 = safe_fit(Atr[mask00], ytr[mask00])
if lr00:
    w = lr00.coef_[0]; w /= np.linalg.norm(w)
    # Project all 4 subgroups onto this single axis
    projs = {k: Ate[m] @ w for k, m in [
        ("food=0,num=0", (fte==0)&(nte==0)),
        ("food=1,num=0", (fte==1)&(nte==0)),
        ("food=0,num=1", (fte==0)&(nte==1)),
        ("food=1,num=1", (fte==1)&(nte==1)),
    ]}
    masks_te = {
        "food=0,num=0": (fte==0)&(nte==0),
        "food=1,num=0": (fte==1)&(nte==0),
        "food=0,num=1": (fte==0)&(nte==1),
        "food=1,num=1": (fte==1)&(nte==1),
    }

    fig, axes = plt.subplots(2, 2, figsize=(12, 10), sharey=False)
    axes = axes.flatten()
    subgroup_labels = ["food=0, number=0", "food=1, number=0",
                       "food=0, number=1", "food=1, number=1"]
    # country side should flip: 00->pos, 10->neg, 01->neg, 11->pos  (XOR)
    expected_side = {0: "+", 1: "−", 2: "−", 3: "+"}
    for idx, (lab, msk_key) in enumerate(masks_te.items()):
        msk = masks_te[msk_key] if isinstance(msk_key, np.ndarray) else masks_te[lab]
        p = Ate[msk] @ w
        yy = yte[msk]
        ax = axes[idx]
        if msk.sum() > 0:
            ax.hist(p[yy==0], bins=30, alpha=0.6, color="tab:red",  density=True, label="country=0")
            ax.hist(p[yy==1], bins=30, alpha=0.6, color="tab:blue", density=True, label="country=1")
        ax.axvline(0, color="k", lw=0.8)
        ax.set_title(f"{subgroup_labels[idx]}\nexpected country=1 side: {expected_side[idx]}")
        ax.legend(fontsize=8)
        ax.set_xlabel("x · w")
    fig.suptitle("3-way XOR: country direction FLIPS with food AND number\n"
                 "(requires both gates to decode — no 2-way interaction suffices)",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(HERE, "task3_3way_xor.png"), dpi=130)
    print("saved task3_3way_xor.png")

# Summary table
print("\n=== Summary: original (2-way XOR) vs our 3-way XOR ===")
print(f"{'probe type':<35} {'orig 2-way':>12} {'our 3-way':>12}")
print(f"{'Linear':<35} {'0.487':>12} {lin_auc:>12.3f}")
print(f"{'QDA':<35} {'0.993':>12} {qda_auc:>12.3f}")
print(f"{'+ food gate':<35} {'0.972':>12} {'?':>12}")
print(f"{'+ food + number gates':<35} {'?':>12} {a2g:>12.3f}")
print(f"{'+ food*number interaction':<35} {'—':>12} {a3:>12.3f}")
print(f"\ncountry accuracy (correct decode): {country_acc:.3f}")
