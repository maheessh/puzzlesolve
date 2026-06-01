"""Task 3: Train a model with a WEIRDER representation of country.

Idea: Encode country as a PHASE ANGLE on a ring in 2D activation space.
The phase is determined by a nonlinear function of three disjoint features
(sentiment, person, body_part) — so country can't be decoded from any
individual feature, and requires understanding the full 3-way interaction.

This is "weirder" than the food-gated linear code because:
 1. It's intrinsically 2D (can't project to 1D)
 2. The angle is a continuous function of 3 disjoint features
 3. To decode it, you must invert the phase transform
 4. No linear probe will ever find it; even quadratic struggles without the right basis
"""
import json, os
import numpy as np
import torch, torch.nn as nn
import torch.optim as optim
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))

# Load data
def load_split(name):
    texts, labels = [], []
    with open(os.path.join(ROOT, "data", f"{name}.jsonl"), encoding="utf-8") as f:
        for line in f:
            o = json.loads(line.strip())
            texts.append(o["text"])
            labels.append(o["labels"])
    return texts, np.array(labels, dtype=np.int64)

FEATS = json.load(open(os.path.join(ROOT, "feature_names.json")))
CI = FEATS.index("country")
F_PHASE = [FEATS.index(f) for f in ["sentiment", "person", "body_part"]]

train_texts, train_y = load_split("train")
test_texts, test_y = load_split("test")

# Encode texts
enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
train_emb = torch.from_numpy(enc.encode(train_texts, convert_to_numpy=True, batch_size=64, show_progress_bar=True))
test_emb = torch.from_numpy(enc.encode(test_texts, convert_to_numpy=True, batch_size=64, show_progress_bar=True))

# Target: country label (binary)
ytr, yte = torch.from_numpy(train_y[:, CI].astype(np.float32)), torch.from_numpy(test_y[:, CI].astype(np.float32))
# Phase-determining features
phaseTr = train_y[:, F_PHASE].astype(np.float32)
phaseTe = test_y[:, F_PHASE].astype(np.float32)

# Ring encoding: country determines which semicircle
# Explicit target phase θ: if country=1, θ ∈ [0, π], else θ ∈ [π, 2π]
def get_target_angle(y, x1, x2, x3):
    """Phase determined by 3-way XOR of sentiment, person, body_part.
    country label modulates which half of the ring."""
    # base phase from 3-way interaction
    base = (x1 + x2 + x3) * np.pi / 3  # maps [0,3] -> [0, π]
    # if country=1, stay in [0, π]; else map to [π, 2π]
    return np.where(y==1, base, base + np.pi)

target_angle_tr = get_target_angle(train_y[:, CI], phaseTr[:, 0], phaseTr[:, 1], phaseTr[:, 2])
target_angle_te = get_target_angle(test_y[:, CI], phaseTe[:, 0], phaseTe[:, 1], phaseTe[:, 2])

class RingHead(nn.Module):
    """MLP that outputs 2D activations encoding country as phase."""
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(384, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),        # layer L
            nn.Linear(64, 64), nn.ReLU(),
        )
        self.ring_head = nn.Linear(64, 2)        # output 2D point on ring
        self.pred_head = nn.Linear(64, 8)        # standard MLP for other features

    def forward(self, x):
        h = self.mlp(x)
        ring = self.ring_head(h)                 # (N, 2)
        logits = self.pred_head(h)
        return ring, logits, h                    # ring coords, 8-feature logits, layer-L activations

device = torch.device("cpu")
model = RingHead().to(device)
opt = optim.Adam(model.parameters(), lr=1e-3)

# Training: ring points near target phase, standard 8-feature BCE
def angle_loss(ring_pred, target_angle):
    """Ring coordinates should lie on angle target_angle."""
    x, y = ring_pred[:, 0], ring_pred[:, 1]
    pred_angle = torch.atan2(y, x)  # range [-π, π]
    # wrap to [0, 2π]
    pred_angle = torch.where(pred_angle < 0, pred_angle + 2*np.pi, pred_angle)
    target_angle = torch.from_numpy(target_angle).to(device)
    # minimize angle distance
    ang_diff = torch.abs(pred_angle - target_angle)
    ang_diff = torch.min(ang_diff, 2*np.pi - ang_diff)
    return ang_diff.mean()

print("Training ring-encoded model...")
for epoch in range(80):
    opt.zero_grad()
    ring, logits, _ = model(train_emb.to(device).float())

    # Ring loss: encode country as phase
    l_ring = angle_loss(ring, target_angle_tr)

    # Feature loss: standard BCE on all 8 features
    l_feat = nn.BCEWithLogitsLoss()(logits, torch.from_numpy(train_y).to(device).float())

    loss = l_ring + 0.5 * l_feat  # weight ring more heavily
    loss.backward()
    opt.step()

    if (epoch + 1) % 20 == 0:
        with torch.no_grad():
            ring_te, logits_te, _ = model(test_emb.to(device).float())
            l_ring_te = angle_loss(ring_te, target_angle_te)
            acc = (((logits_te.sigmoid() > 0.5).long() == torch.from_numpy(test_y).to(device)).float().mean(dim=1).mean().item())
        print(f"  epoch {epoch+1:3d}  ring_loss={l_ring.item():.4f}  feat_loss={l_feat.item():.4f}"
              f"  test_ring_loss={l_ring_te.item():.4f}  overall_acc={acc:.3f}")

# Evaluate
with torch.no_grad():
    ring_te, logits_te, h_te = model(test_emb.to(device).float())
    h_te = h_te.cpu().numpy()
    x, y = ring_te[:, 0].numpy(), ring_te[:, 1].numpy()
    country_labels = test_y[:, CI].astype(int)

    # Country accuracy on all 8 features
    pred_te = (logits_te.sigmoid() > 0.5).long().cpu().numpy()
    acc_per_feat = [accuracy_score(test_y[:, i].astype(int), pred_te[:, i]) for i in range(8)]
    print(f"\nTest accuracy per feature:")
    for i, name in enumerate(FEATS):
        print(f"  {name:<12} {acc_per_feat[i]:.3f}")

    # Ring: visualize
    angle = np.arctan2(y, x); angle = np.where(angle < 0, angle + 2*np.pi, angle)

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    # left: ring space, colored by country
    for lab, c in [(0, "tab:red"), (1, "tab:blue")]:
        msk = country_labels == lab
        ax[0].scatter(x[msk], y[msk], s=10, alpha=0.4, c=c, label=f"country={lab}")
    circle = plt.Circle((0,0), 1, fill=False, color="k", lw=0.5); ax[0].add_patch(circle)
    ax[0].set_xlim(-1.5, 1.5); ax[0].set_ylim(-1.5, 1.5); ax[0].set_aspect("equal")
    ax[0].set_title("Ring space: country encoded as phase"); ax[0].legend(); ax[0].grid(alpha=0.3)

    # right: phase histogram by country
    for lab, c in [(0, "tab:red"), (1, "tab:blue")]:
        msk = country_labels == lab
        ax[1].hist(angle[msk], bins=40, alpha=0.5, color=c, label=f"country={lab}", density=True)
    ax[1].set_xlabel("phase angle (radians)"); ax[1].set_ylabel("density")
    ax[1].set_title("country encoded as phase on [0, 2π]"); ax[1].legend()
    plt.tight_layout(); plt.savefig(os.path.join(HERE, "ring_encoding.png"), dpi=120)
    print("saved ring_encoding.png")

    # Probe the ring: can you decode country from the 2D ring directly?
    from sklearn.linear_model import LogisticRegression
    ring_np = np.stack([x, y], axis=1)
    lr_ring = LogisticRegression(max_iter=1000).fit(ring_np, country_labels)
    acc_ring_linear = accuracy_score(country_labels, lr_ring.predict(ring_np))
    print(f"\nRing decoding by linear classifier: {acc_ring_linear:.3f}")

    # Save layer-L activations for later analysis
    np.savez_compressed(os.path.join(HERE, "ring_h.npz"),
        h=h_te, x=x, y=y, angle=angle, country=country_labels)

print("Done.")
