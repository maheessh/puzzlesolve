"""Train linear probes per feature on layer-2 activations vs nonlinear baselines.

If feature F is non-linearly represented at L (layer2), a *linear* probe on l2 will
underperform the model's own accuracy and a nonlinear probe (MLP/RBF) markedly.
"""
import json, os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
FEATS = json.load(open(os.path.join(os.path.dirname(HERE), "feature_names.json")))

def main():
    d = np.load(os.path.join(HERE, "cache.npz"))
    Xtr, Xte = d["train_l2"], d["test_l2"]
    Ytr, Yte = d["train_labels"], d["test_labels"]
    logit_te = d["test_logits"]

    sc = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)

    print(f"{'feature':<12} {'model_acc':>9} {'lin_acc':>8} {'lin_auc':>8} {'mlp_acc':>8} {'mlp_auc':>8} {'gap':>7}")
    rows = []
    for i, name in enumerate(FEATS):
        ytr, yte = Ytr[:, i], Yte[:, i]
        model_pred = (logit_te[:, i] > 0).astype(int)
        model_acc = accuracy_score(yte, model_pred)

        lin = LogisticRegression(max_iter=2000, C=1.0).fit(Xtr_s, ytr)
        lp = lin.predict(Xte_s)
        lin_acc = accuracy_score(yte, lp)
        lin_auc = roc_auc_score(yte, lin.decision_function(Xte_s))

        mlp = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, random_state=0).fit(Xtr_s, ytr)
        mp = mlp.predict(Xte_s)
        mlp_acc = accuracy_score(yte, mp)
        mlp_auc = roc_auc_score(yte, mlp.predict_proba(Xte_s)[:, 1])

        gap = mlp_auc - lin_auc
        rows.append((name, model_acc, lin_acc, lin_auc, mlp_acc, mlp_auc, gap))
        print(f"{name:<12} {model_acc:>9.3f} {lin_acc:>8.3f} {lin_auc:>8.3f} {mlp_acc:>8.3f} {mlp_auc:>8.3f} {gap:>7.3f}")

    print("\nSorted by nonlinear-vs-linear AUC gap (largest = most non-linear):")
    for r in sorted(rows, key=lambda x: -x[6]):
        print(f"  {r[0]:<12} gap={r[6]:.3f}  (lin_auc={r[3]:.3f} -> mlp_auc={r[5]:.3f})")

if __name__ == "__main__":
    main()
