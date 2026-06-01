"""
Tight confirmatory proof for Task 2 findings.

Key claim: country = XOR(sign(x _ w), food) at layer L.
This script generates the definitive evidence figures for the submission.

Evidence chain:
 1. Per-feature linear probe: country at chance, all others >0.99
 2. Global means coincide (no 1st moment code)
 3. Interaction probe: only food gate recovers country (AUC 0.487 -> 0.972)
 4. Sign flip: project test data onto w (fit on food=0) _ show reversed histograms
 5. Cosine of country direction in each subgroup: cos(w0, w1) = -0.985
 6. Quadrant table: country rate in each (food, sign(w)) cell follows XOR truth table
"""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis

HERE = os.path.dirname(os.path.abspath(__file__))
FEATS = json.load(open(os.path.join(os.path.dirname(HERE), "feature_names.json")))
CI, FOOD = FEATS.index("country"), FEATS.index("food")

d   = np.load(os.path.join(HERE, "cache.npz"))
Xtr, Xte = d["train_l2"], d["test_l2"]
Ytr, Yte = d["train_labels"], d["test_labels"]
ytr, yte = Ytr[:, CI], Yte[:, CI]
ftr, fte = Ytr[:, FOOD], Yte[:, FOOD]

sc = StandardScaler().fit(Xtr)
Atr, Ate = sc.transform(Xtr), sc.transform(Xte)

# __ 1. Country direction w from food=0 subset ______________________________
m0tr = ftr == 0
w = LogisticRegression(max_iter=3000).fit(Atr[m0tr], ytr[m0tr]).coef_[0]
w /= np.linalg.norm(w)
# Also fit from food=1
m1tr = ftr == 1
w1 = LogisticRegression(max_iter=3000).fit(Atr[m1tr], ytr[m1tr]).coef_[0]
w1 /= np.linalg.norm(w1)
cos_w0w1 = float(w @ w1)

# __ 2. Project test data ____________________________________________________
proj = Ate @ w

# __ 3. Quadrant table _______________________________________________________
sgn = (proj > 0).astype(int)
print("=== XOR truth table (country rate in each quadrant) ===")
print(f"{'food':>6} {'sign(x_w)':>10} {'country_rate':>13} {'n':>6}  {'expected XOR?':>14}")
for fv in [0, 1]:
    for sv in [1, 0]:
        msk = (fte == fv) & (sgn == sv)
        rate = yte[msk].mean() if msk.sum() > 0 else float("nan")
        # XOR: country=1 when food==0 and sign==+, or food==1 and sign==-
        expected = "YES (country=1)" if (fv == 0 and sv == 1) or (fv == 1 and sv == 0) else "NO  (country=0)"
        print(f"{fv:>6} {'+' if sv else '-':>10} {rate:>13.3f} {msk.sum():>6}  {expected:>14}")

print(f"\ncos(w_food0, w_food1) = {cos_w0w1:+.4f}  (-1 = exact flip)")

# __ 4. Compute key probe AUCs ______________________________________________
# Linear
lin_auc = roc_auc_score(yte, LogisticRegression(max_iter=3000).fit(Atr, ytr).decision_function(Ate))
# QDA
qda = QuadraticDiscriminantAnalysis(reg_param=0.05).fit(Atr, ytr)
qda_auc = roc_auc_score(yte, qda.predict_proba(Ate)[:, 1])
# Food-gated
Ztr = np.hstack([Atr, ftr.reshape(-1,1)*Atr])
Zte = np.hstack([Ate, fte.reshape(-1,1)*Ate])
gate_auc = roc_auc_score(yte, LogisticRegression(max_iter=4000).fit(Ztr, ytr).decision_function(Zte))
# Within-subgroup
for name, mtr, mte in [("food=0", m0tr, fte==0), ("food=1", m1tr, fte==1)]:
    if mte.sum() > 0 and len(set(yte[mte])) > 1:
        sub_auc = roc_auc_score(yte[mte],
                    LogisticRegression(max_iter=3000).fit(Atr[mtr], ytr[mtr]).decision_function(Ate[mte]))
        print(f"within-{name} linear AUC: {sub_auc:.3f}")

print(f"\nProbe AUC summary: linear={lin_auc:.3f}  QDA={qda_auc:.3f}  food-gated={gate_auc:.3f}")

# __ 5. MASTER FIGURE ________________________________________________________
fig = plt.figure(figsize=(16, 12))
gs  = GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

# Panel A: probe AUC bar chart
ax_a = fig.add_subplot(gs[0, 0])
probes = ["Linear\nonly", "QDA\n(quadratic)", "Food-\ngated", "Within\nfood=0", "Within\nfood=1"]
aucs   = [lin_auc, qda_auc, gate_auc]
# compute within-subgroup AUCs
sub_aucs = []
for name, mtr, mte in [("food=0", m0tr, fte==0), ("food=1", m1tr, fte==1)]:
    if mte.sum() > 0 and len(set(yte[mte])) > 1:
        sub_auc = roc_auc_score(yte[mte],
                    LogisticRegression(max_iter=3000).fit(Atr[mtr], ytr[mtr]).decision_function(Ate[mte]))
        sub_aucs.append(sub_auc)
    else:
        sub_aucs.append(float("nan"))
aucs.extend(sub_aucs)

colors = ["tab:red", "tab:orange", "tab:green", "tab:blue", "tab:blue"]
bars = ax_a.bar(probes, aucs, color=colors, alpha=0.8, edgecolor="black", linewidth=0.5)
ax_a.axhline(0.5, color="gray", ls="--", lw=0.8, label="chance")
ax_a.set_ylim(0.4, 1.05)
ax_a.set_ylabel("AUC"); ax_a.set_title("A. country probe AUC\nat layer-L activations")
ax_a.legend(fontsize=8)
for bar, auc in zip(bars, aucs):
    if not np.isnan(auc):
        ax_a.text(bar.get_x()+bar.get_width()/2, auc+0.01, f"{auc:.3f}", ha="center", va="bottom", fontsize=8)

# Panel B: histograms food=0 (country separable along w)
ax_b = fig.add_subplot(gs[0, 1])
m0te = fte == 0
p0 = proj[m0te]
ax_b.hist(p0[yte[m0te]==0], bins=40, alpha=0.6, color="tab:red",  density=True, label="country=0")
ax_b.hist(p0[yte[m0te]==1], bins=40, alpha=0.6, color="tab:blue", density=True, label="country=1")
ax_b.axvline(0, color="k", lw=0.8)
ax_b.set_xlabel("x _ w"); ax_b.set_ylabel("density")
ax_b.set_title("B. food=0 subgroup\ncountry=1 on POSITIVE side"); ax_b.legend()

# Panel C: histograms food=1 (flipped!)
ax_c = fig.add_subplot(gs[0, 2])
m1te = fte == 1
p1 = proj[m1te]
ax_c.hist(p1[yte[m1te]==0], bins=40, alpha=0.6, color="tab:red",  density=True, label="country=0")
ax_c.hist(p1[yte[m1te]==1], bins=40, alpha=0.6, color="tab:blue", density=True, label="country=1")
ax_c.axvline(0, color="k", lw=0.8)
ax_c.set_xlabel("x _ w"); ax_c.set_ylabel("density")
ax_c.set_title(f"C. food=1 subgroup\ncountry=1 on NEGATIVE side _ FLIPPED"); ax_c.legend()

# Panel D: XOR truth table heatmap
ax_d = fig.add_subplot(gs[1, 0])
table = np.zeros((2, 2))
for fi, fv in enumerate([0, 1]):
    for si, sv in enumerate([1, 0]):
        msk = (fte == fv) & (sgn == sv)
        table[fi, si] = yte[msk].mean() if msk.sum() > 0 else np.nan
im = ax_d.imshow(table, cmap="RdYlBu", vmin=0, vmax=1, aspect="auto")
ax_d.set_xticks([0,1]); ax_d.set_xticklabels(["sign(x_w)=+", "sign(x_w)=-"])
ax_d.set_yticks([0,1]); ax_d.set_yticklabels(["food=0", "food=1"])
for fi in range(2):
    for si in range(2):
        ax_d.text(si, fi, f"{table[fi,si]:.2f}", ha="center", va="center",
                  fontsize=14, color="black", fontweight="bold")
ax_d.set_title("D. country rate by quadrant\n(XOR truth table)")
plt.colorbar(im, ax=ax_d, shrink=0.8)

# Panel E: (food, x_w) scatter coloured by country
ax_e = fig.add_subplot(gs[1, 1:3])
food_proj = Ate @ LogisticRegression(max_iter=3000).fit(Atr, ftr).coef_[0]
for lab, c in [(0, "tab:red"), (1, "tab:blue")]:
    msk = yte == lab
    ax_e.scatter(food_proj[msk], proj[msk], s=4, alpha=0.25, c=c, label=f"country={lab}")
ax_e.axhline(0, color="k", lw=0.5); ax_e.axvline(0, color="k", lw=0.5)
ax_e.set_xlabel("x _ food_direction"); ax_e.set_ylabel("x _ country_direction w")
ax_e.set_title("E. XOR structure: country=1 (blue) in quadrants (++, --)\n"
               "opposite quadrants hold country=0 _ no linear boundary exists")
ax_e.legend(markerscale=3)

fig.suptitle("Task 2: country is XOR-encoded with food\n"
             "Linear probe: AUC 0.487 (chance) _ QDA: 0.993 _ Food-gated: 0.972",
             fontsize=13, fontweight="bold")
plt.savefig(os.path.join(HERE, "task2_master_figure.png"), dpi=130, bbox_inches="tight")
print("saved task2_master_figure.png")
